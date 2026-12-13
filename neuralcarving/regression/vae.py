"""One original eligible microbatch; direct original loss, no optimizer/controller.

Input-only mode is executable without a GPU. Forward/backward modes are a
prepared harness, not a passed training reference until their result says PASS.
"""
import argparse,pathlib,json,sys,hashlib,random,time,traceback,os
ap=argparse.ArgumentParser(description='Fixed-input VAE diagnostic; no optimizer or checkpoint writes');ap.add_argument('--contract',type=pathlib.Path,required=True);ap.add_argument('--mode',choices=['inputs','forward','backward'],default='inputs');ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args()
ROOT=pathlib.Path(__file__).resolve().parents[2];contract=json.loads(a.contract.read_text());sys.path.insert(0,str(ROOT))
import numpy as np
import torch
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def probe(t):
 t=t.detach().cpu().contiguous();arr=t.view(torch.uint8).numpy();v=t.float().flatten()
 return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(arr.tobytes()).hexdigest(),finite=bool(torch.isfinite(v).all()),min=float(v.min()) if v.numel() else None,max=float(v.max()) if v.numel() else None,mean=float(v.mean()) if v.numel() else None,values=v[:64].tolist())
a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();rec=dict(case='TV01',mode=a.mode,uid=contract['uid'],seed=20261017,torch=torch.__version__,python=sys.version,controller=False,optimizer_created=False,optimizer_updates=0,checkpoint_writes=0,source_root=str(ROOT))
try:
 from neuralcarving.regression.runner import CandidateOnly
 sys.meta_path.insert(0, CandidateOnly())
 for v in contract['inputs'].values():assert sha(v['path'])==v['sha256']
 assert sha(contract['config']['path'])==contract['config']['sha256']
 # Source files authenticated before launch; execute only the candidate tree.
 from trellis2.datasets.normal_vae import NormalVaeDataset
 ds=NormalVaeDataset(contract['dataset'],uids=[contract['uid']]);sample=ds[0]
 rec['input_tensors']={'coords':probe(sample['x'].coords),'features':probe(sample['x'].feats),**{k:probe(v) for k,v in sample['mesh'][0].items()}}
 assert sample['x'].feats.shape[1]==6 and len(sample['x'].coords)==248280
 if a.mode!='inputs':
  if not torch.cuda.is_available():raise RuntimeError('GPU unavailable; no CPU substitution for sparse/render training objective')
  from safetensors.torch import load_file
  from trellis2 import models
  from trellis2.trainers.vae.normal_vae_v2 import NormalVaeV2Trainer
  from trellis2.trainers.vae.normal_vae import NormalAttributeRenderer
  from trellis2.utils.data_utils import recursive_to_device
  from tools.train.normal_vae_v2_camera import CameraStream
  cfg=json.loads(pathlib.Path(contract['config']['path']).read_text());args=cfg['trainer']['args']
  random.seed(rec['seed']);np.random.seed(rec['seed']);torch.manual_seed(rec['seed']);torch.cuda.manual_seed_all(rec['seed']);torch.set_num_threads(4)
  nets={}
  for role in ['encoder','decoder']:
   w=next(w for w in contract['weights'] if w['role']==role+'.safetensors');assert sha(w['path'])==w['sha256']
   mc=cfg['models'][role];m=getattr(models,mc['name'])(**mc['args']);m.load_state_dict(load_file(w['path']),strict=True);nets[role]=m.cuda().train()
  trainer=NormalVaeV2Trainer.__new__(NormalVaeV2Trainer)
  trainer.models=nets;trainer.training_models=nets;trainer.rank=0;trainer.world_size=1;trainer.step=3000;trainer.output_dir=str(a.output)
  trainer.memory_profile=False;trainer.memory_attempt=0;trainer.memory_microbatch=0;trainer.observed_terms=[];trainer.phase_events=[]
  trainer.camera_randomization_config=args['camera_randomization_config'];trainer.camera_stream=CameraStream(0,args['closeup_camera']);trainer.camera_counts=dict(requested=0,realized=0,exposures=0)
  trainer.renderer=NormalAttributeRenderer(dict(resolution=args['render_resolution'],near=1,far=3),device=trainer.device)
  rec['initial_camera_rng']=trainer.camera_stream.state_dict();rec['weights']=contract['weights'];rec['config']=contract['config'];rec['precision']='original V2 config use_fp16/inflat_all model forward; no added autocast'
  rec['observation_hooks']='encoder/decoder forward hooks and renderer method wrapper record detached outputs/arguments; return original outputs; consume no RNG'
  outputs={}
  def enc_hook(module,inputs,result):
   z,mean,logvar=result;np.savez_compressed(a.output/'encoder_arrays.npz',coords=z.coords.detach().cpu().numpy(),latent=z.feats.detach().cpu().numpy(),mean=mean.detach().cpu().numpy(),logvar=logvar.detach().cpu().numpy());outputs['latent']=probe(z.feats);outputs['latent_coords']=probe(z.coords);outputs['posterior_mean']=probe(mean);outputs['posterior_logvar']=probe(logvar)
  def dec_hook(module,inputs,result):
   np.savez_compressed(a.output/'decoder_arrays.npz',coords=result.coords.detach().cpu().numpy(),features=result.feats.detach().cpu().numpy());outputs['decoded']=probe(result.feats);outputs['decoded_coords']=probe(result.coords)
  handles=[nets['encoder'].register_forward_hook(enc_hook),nets['decoder'].register_forward_hook(dec_hook)]
  original=trainer.renderer.render_pair;render_calls=[]
  def render_pair(*args,**kwargs):
   result=original(*args,**kwargs);render_calls.append(dict(extrinsics=args[3].detach().cpu().tolist(),intrinsics=args[4].detach().cpu().tolist(),near=float(args[5]),source=probe(result['source']),predicted=probe(result['predicted']),mask=probe(result['mask'])))
   return result
  trainer.renderer.render_pair=render_pair
  sample=recursive_to_device(sample,trainer.device);torch.cuda.reset_peak_memory_stats()
  np.savez_compressed(a.output/'rng_before.npz',cpu=torch.get_rng_state().numpy(),cuda=torch.cuda.get_rng_state().cpu().numpy())
  with torch.set_grad_enabled(a.mode=='backward'):terms,extra=trainer.training_losses(**sample)
  rec['terms']={k:float(v.detach()) for k,v in terms.items()};assert all(np.isfinite(v) for v in rec['terms'].values())
  rec['outputs']=outputs;rec['render_calls']=render_calls;rec['final_camera_rng']=trainer.camera_stream.state_dict();rec['extra']=extra
  if a.mode=='backward':
   # Unscaled diagnostic backward, no clipping/optimizer/master-param update.
   terms['loss'].backward();stats={}
   for role,m in nets.items():
    grads=[p.grad.detach().float() for p in m.parameters() if p.grad is not None];stats[role]=dict(tensors=len(grads),finite=all(bool(torch.isfinite(g).all()) for g in grads),max_abs=max(float(g.abs().max()) for g in grads),l2=float(torch.sqrt(sum(g.square().sum().double() for g in grads))))
   rec['gradients']=stats;assert all(v['finite'] for v in stats.values())
  rec['peak_cuda_allocated']=torch.cuda.max_memory_allocated();rec['peak_cuda_reserved']=torch.cuda.max_memory_reserved()
  for h in handles:h.remove()
 rec['status']='PASS'
except Exception as e:rec.update(status='FAIL',error=repr(e),traceback=traceback.format_exc())
rec['seconds']=time.monotonic()-start
rec['imports']={n:dict(path=m.__file__,sha256=sha(m.__file__)) for n,m in list(sys.modules.items()) if getattr(m,'__file__',None) and pathlib.Path(m.__file__).is_file() and any(x in m.__file__ for x in ['trellis2','data_toolkit','normal_vae','flex_gemm','o_voxel'])}
(a.output/'result.json').write_text(json.dumps(rec,indent=2));print(json.dumps({k:v for k,v in rec.items() if k not in ['imports','input_tensors','render_calls','outputs']},indent=2),flush=True)
sys.exit(0 if rec['status']=='PASS' else 1)
