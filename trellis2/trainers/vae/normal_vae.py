"""Scoped V1 normal VAE: original residual codec, source-normal supervision."""
import functools
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .pbr_vae import PbrVaeTrainer
from ..basic import BasicTrainer
from ...renderers import MeshRenderer
from ...renderers.mesh_renderer import intrinsics_to_projection
from ...utils.data_utils import BalancedResumableSampler, cycle
from ...utils.loss_utils import ssim, lpips
from data_toolkit.mesh_voxel_bake import sample_perturbation_field
from data_toolkit.ws_perturbation import compose_normal
from data_toolkit.method_d_perturbation import decoder_residual


def objective(x,y,mean,logvar,source,predicted):
    terms=dict(voxel_l1=F.l1_loss(y,x),
               kl=.5*(mean.float().square()+logvar.float().exp()-logvar.float()-1).mean(),
               render_l1=F.l1_loss(predicted,source),
               render_ssim=1-ssim(predicted,source),render_lpips=lpips(predicted,source))
    # LPIPS is an instrument, not part of the normal VAE optimizer.
    from ...utils import loss_utils
    loss_utils.loss_fn_vgg.requires_grad_(False)
    terms['loss']=terms['voxel_l1']+1e-6*terms['kl']+terms['render_l1']+.2*terms['render_ssim']+.2*terms['render_lpips']
    if any(not torch.isfinite(v).all() for v in terms.values()):
        raise FloatingPointError('nonfinite normal VAE loss')
    return terms


class NormalAttributeRenderer(MeshRenderer):
    """Reuse rasterizer/cameras, evaluate normal texture and residual in WS.

    No geometry gradients are required. Sparse feature adjoint uses the existing
    validated zero-initialized residual sampler; no quantization in loss path.
    """
    def render_pair(self,mesh,coords,features,extrinsics,intrinsics,near):
        import nvdiffrast.torch as dr
        p=mesh['vertices'].float();f=mesh['faces'].int()
        projection=intrinsics_to_projection(intrinsics,near,near+2)
        clip=torch.cat([p,torch.ones_like(p[:,:1])],dim=-1)@(projection@extrinsics).T
        resolution=self.rendering_options['resolution']
        rast,db=dr.rasterize(self.glctx,clip[None],f,(resolution,resolution))
        mask=rast[0,...,3]>0
        if not mask.any():
            raise ValueError('empty source render; camera/geometry mismatch')
        interp=lambda v:dr.interpolate(v.float().contiguous()[None],rast,f)[0][0]
        pos=interp(p);n=F.normalize(interp(mesh['normals']),dim=-1)
        t=interp(mesh['tangents'][:,:3])
        t=F.normalize(t-(t*n).sum(-1,keepdim=True)*n,dim=-1)
        fi=(rast[0,...,3].long()-1).clamp_min(0)
        w=mesh['tangents'][f[fi,0].long(),3:4]
        b=w*torch.cross(n,t,dim=-1)
        uv,duv=dr.interpolate(mesh['uvs'].float().contiguous()[None],rast,f,rast_db=db,diff_attrs='all')
        ts=dr.texture(mesh['texture'][None],uv,duv,filter_mode='linear-mipmap-linear',boundary_mode='wrap')[0]*2-1
        ts=F.normalize(ts,dim=-1)
        source=F.normalize(ts[...,:1]*t+ts[...,1:2]*b+ts[...,2:3]*n,dim=-1)
        residual,support=sample_perturbation_field(decoder_residual(features).float(),coords,pos[mask],
            origin=[-.5,-.5,-.5],voxel_size=1/1024,resolution=1024,sampling_offset=0)
        composed,flags=compose_normal(n[mask],residual,support)
        predicted=torch.zeros_like(pos);predicted[mask]=composed
        # Cycles NormalMap flips the mapped normal on geometric back faces
        # (Blender 4.5.1 kernel/svm/tex_coord.h, svm_node_normal_map).
        # Apply only to rendered images, identically for source and prediction;
        # canonical WS fields, exact N, residual codec and angular metrics stay
        # camera-independent. Geometric winding, never pixel statistics, decides.
        tri=p[f.long()]
        ng=torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)[fi]
        back=(ng*(torch.linalg.inv(extrinsics)[:3,3]-pos)).sum(-1)<0
        face_sign=torch.where(back,-1.,1.)[...,None]
        # Both targets use identical visibility/AA. Normals remain linear data.
        def image(v):
            value=(v*face_sign*.5+.5)*mask[...,None]
            return dr.antialias(value[None],rast,clip[None],f).permute(0,3,1,2)
        return dict(source=image(source),predicted=image(predicted),mask=mask,
                    source_ws=source[mask],predicted_ws=composed,
                    source_ts=ts[mask],base=n[mask],tangent=t[mask],bitangent=b[mask],
                    residual=residual,support=support,flags=flags,face_sign=face_sign[mask])


class NormalVaeTrainer(PbrVaeTrainer):
    """Keep BasicTrainer optimization; isolate data/checkpoint fixes to V1."""
    def __init__(self,*args,experiment_identity=None,log_every=1,memory_profile=False,require_wandb=False,**kwargs):
        self.experiment_identity=experiment_identity
        self.log_every=log_every
        self.memory_profile=memory_profile
        self.memory_phase='initialization'
        self.memory_attempt=0
        self.memory_microbatch=0
        self.last_latent=None
        # Avoid the inherited random validation split and legacy PBR rendering.
        BasicTrainer.__init__(self,*args,**kwargs)
        self.camera_randomization_config={'radius_range':[2,100]}
        self.renderer=NormalAttributeRenderer({'resolution':512,'near':1,'far':3},device=self.device)
        if set(self.models)!={'encoder','decoder'} or any(not p.requires_grad for p in self.model_params):
            raise ValueError('only complete encoder and decoder may train')
        # Fail on W&B initialization errors; BasicTrainer otherwise swallows them.
        ok=torch.tensor(int(not require_wandb or not self.is_master or self.use_wandb),device=self.device)
        if self.world_size>1:dist.all_reduce(ok,op=dist.ReduceOp.MIN)
        if not ok.item():raise RuntimeError('W&B online logging unavailable; no unmonitored training')
        if self.memory_profile:
            self.optimizer.register_step_pre_hook(lambda *a:self.record_memory('optimizer_begin'))
            self.optimizer.register_step_post_hook(lambda *a:self.record_memory('optimizer_end'))
            self.record_memory('trainer_ready',cpu_ids=sorted(os.sched_getaffinity(0)),
                torch_threads=torch.get_num_threads(),device=str(self.device),pid=os.getpid())

    def record_memory(self,phase,**extra):
        """Observation-only; returns None so optimizer/autograd hooks are safe."""
        if not self.memory_profile:return
        self.memory_phase=phase
        free,total=torch.cuda.mem_get_info()
        row=dict(epoch=time.time(),phase=phase,rank=self.rank,step=self.step,
            attempt=self.memory_attempt,microbatch=self.memory_microbatch,
            allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),device_free=free,device_total=total,**extra)
        with (Path(self.output_dir)/f'memory_rank{self.rank}.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')

    def load_data(self):
        self.record_memory('load_data_begin')
        data=super().load_data()
        self.record_memory('load_data_end',uids=[u for b in data for u in b.get('uid',[])],
                           voxel_counts=[len(b['x'].coords) for b in data])
        return data

    def prepare_dataloader(self,**kwargs):
        self.data_sampler=BalancedResumableSampler(self.dataset,shuffle=True,seed=20261017,batch_size=self.batch_size_per_gpu)
        self.dataloader=DataLoader(self.dataset,batch_size=self.batch_size_per_gpu,num_workers=0,
            pin_memory=False,drop_last=False,
            collate_fn=functools.partial(self.dataset.collate_fn,split_size=self.batch_split),sampler=self.data_sampler)
        self.data_iterator=cycle(self.dataloader)

    def finetune_from(self,checkpoints):
        from safetensors.torch import load_file
        if set(checkpoints)!=set(self.models):raise ValueError('both source checkpoints required')
        states={}
        for name,model in self.models.items():
            state=load_file(checkpoints[name],device=str(self.device))
            model.load_state_dict(state,strict=True)
            states[name]=state
        self._state_dicts_to_master_params(self.master_params,states)
        if self.is_master:
            for ema in self.ema_params:self._state_dicts_to_master_params(ema,states)

    def training_losses(self,x,mesh,uid=None,**kwargs):
        self.memory_microbatch+=1
        self.record_memory('encoder_begin',uids=uid,active_voxels=len(x.coords))
        z,mean,logvar=self.training_models['encoder'](x,sample_posterior=True,return_raw=True)
        self.record_memory('encoder_end',latent_tokens=len(z.coords))
        if z.feats.shape[1]!=32 or torch.any(z.coords[:,1:]<0) or torch.any(z.coords[:,1:]>=64):
            raise ValueError('incorrect 64-grid/32-channel latent')
        self.record_memory('decoder_begin')
        y=self.training_models['decoder'](z)
        self.record_memory('decoder_end')
        if not torch.equal(x.coords,y.coords) or y.feats.shape!=x.feats.shape:
            raise ValueError('decoder changed fixed sparse support/order')
        cameras=self._randomize_camera(len(mesh))
        source=[];predicted=[]
        for i,(m,v) in enumerate(zip(mesh,y)):
            r=self.renderer.render_pair(m,v.coords,v.feats,cameras['extrinsics'][i],cameras['intrinsics'][i],cameras['near'][i])
            source.append(r['source']);predicted.append(r['predicted'])
        terms=objective(x.feats.float(),y.feats.float(),mean,logvar,torch.cat(source),torch.cat(predicted))
        self.record_memory('loss_ready')
        if self.memory_profile:
            terms['loss'].register_hook(lambda grad:self.record_memory('backward_begin'))
        self.last_latent=dict(active_voxel_count=len(x.coords),latent_token_count=len(z.coords),
                              forward_peak_memory=torch.cuda.max_memory_allocated())
        return terms,self.last_latent

    def save_checkpoint(self):
        """All ranks participate: durable EMA/optimizer/sampler/RNG, atomic bundle."""
        self.record_memory('checkpoint_begin')
        state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(),sampler=self.data_sampler.state_dict())
        ranks=[None]*self.world_size
        if self.world_size>1:dist.all_gather_object(ranks,state)
        else:ranks=[state]
        if self.is_master:
            def cpu(v):
                if isinstance(v,torch.Tensor):return v.detach().cpu()
                if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
                if isinstance(v,list):return [cpu(x) for x in v]
                if isinstance(v,tuple):return tuple(cpu(x) for x in v)
                return v
            bundle=cpu(dict(schema='normal-vae-v1-checkpoint-v1',identity=self.experiment_identity,
                models=self._master_params_to_state_dicts(self.master_params),
                ema=[self._master_params_to_state_dicts(v) for v in self.ema_params],
                optimizer=self.optimizer.state_dict(),step=self.step,log_scale=self.log_scale,
                grad_clip=self.grad_clip.state_dict(),ranks=ranks))
            folder=Path(self.output_dir)/'checkpoints';folder.mkdir(exist_ok=True,parents=True)
            target=folder/f'step{self.step:07d}.pt';temp=target.with_suffix('.tmp')
            with temp.open('wb') as stream:
                torch.save(bundle,stream);stream.flush();os.fsync(stream.fileno())
            os.replace(temp,target)
            from tools.train.normal_vae_v1_data import sha,save
            save(target.with_suffix('.json'),dict(step=self.step,sha256=sha(target),identity=self.experiment_identity,
                                                rank_count=self.world_size))
        if self.world_size>1:dist.barrier()
        self.record_memory('checkpoint_end')

    def restore_checkpoint(self,path):
        self.record_memory('restore_begin')
        from tools.train.normal_vae_v1_data import sha,read
        receipt=read(Path(path).with_suffix('.json'))
        if receipt['sha256']!=sha(path) or receipt['identity']!=self.experiment_identity:
            raise ValueError('checkpoint hash/contract mismatch')
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['identity']!=self.experiment_identity or len(state['ranks'])!=self.world_size:
            raise ValueError('checkpoint identity/world size mismatch')
        for name,model in self.models.items():model.load_state_dict(state['models'][name],strict=True)
        self._state_dicts_to_master_params(self.master_params,state['models'])
        if self.is_master:
            for dst,src in zip(self.ema_params,state['ema']):self._state_dicts_to_master_params(dst,src)
        self.optimizer.load_state_dict(state['optimizer']);self.step=state['step'];self.log_scale=state['log_scale']
        self.grad_clip.load_state_dict(state['grad_clip'])
        rng=state['ranks'][self.rank];self.data_sampler.load_state_dict(rng['sampler'])
        random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state(rng['cuda']);self.data_iterator=cycle(self.dataloader)
        self.record_memory('restore_end')

    def optimize(self,data):
        before=self.log_scale;t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        self.memory_attempt+=1;self.memory_microbatch=0
        self.record_memory('train_step_begin')
        result=super().run_step(data)
        torch.cuda.synchronize()
        updated=self.log_scale>=before
        stats=dict(step_time=time.perf_counter()-t,gpu_peak_memory=torch.cuda.max_memory_allocated(),
                   fp16_scale=2**self.log_scale,learning_rate=self.optimizer.param_groups[0]['lr'],updated=updated)
        if updated:self.step+=1
        self.record_memory('train_step_end',updated=updated)
        if self.is_master:
            values={f'train/{k if k!="loss" else "total_loss"}':v for k,v in result['loss'].items()}
            values.update({f'train/{k}':v for k,v in stats.items()})
            values.update({f'train/{k}':v for k,v in result['status'].items()})
            values['train/gradient_norm']=result['status'].get('grad_norm',float('nan'))
            values['train/gradient_clip']=result.get('grad_clip',{})
            if self.use_wandb and updated and self.step%self.log_every==0:
                import wandb
                wandb.log(values,step=self.step)
            with (Path(self.output_dir)/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=self.step,loss=result['loss'],status=result['status'],**stats))+'\n')
        if self.log_scale<0:raise FloatingPointError('FP16 scale exhausted')
        return dict(result,**stats)
