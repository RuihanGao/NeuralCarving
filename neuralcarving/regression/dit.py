"""Prepared original DiT one-microbatch loss harness; requires restored inputs.
No network, optimizer, controller, checkpoint writes or data regeneration.
"""
import argparse,pathlib,json,sys,hashlib,random,time,traceback,os
ap=argparse.ArgumentParser(description='Fixed-input DiT diagnostic; no optimizer or checkpoint writes');ap.add_argument('--contract',type=pathlib.Path,required=True);ap.add_argument('--weights',type=pathlib.Path,required=True);ap.add_argument('--dino',type=pathlib.Path,required=True);ap.add_argument('--dino-manifest',type=pathlib.Path,required=True);ap.add_argument('--data-root',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--backward',action='store_true');a=ap.parse_args()
ROOT=pathlib.Path(__file__).resolve().parents[2];c=json.loads(a.contract.read_text());weights=json.loads(a.weights.read_text())['weights']
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
a.output.mkdir(parents=True,exist_ok=False);rec=dict(case='TD01',uid=c['uid'],seed=42,optimizer_created=False,optimizer_updates=0,checkpoint_writes=0,controller=False);start=time.monotonic()
try:
 from neuralcarving.regression.runner import CandidateOnly
 sys.meta_path.insert(0, CandidateOnly())
 for r in c['records']:
  p=a.data_root/r['path'].split('run/data/',1)[1]
  if not p.is_file():raise FileNotFoundError('Restore authenticated existing payload: '+str(p))
  assert sha(p)==r['expected_sha256'],str(p)
 # Candidate source manifest is recorded separately from the immutable original.
 assert sha(c['config']['path'])==c['config']['sha256']
 sys.path.insert(0,str(ROOT))
 import numpy as np
 import torch
 if not torch.cuda.is_available():raise RuntimeError('No GPU available')
 from trellis2 import models
 from trellis2.datasets.structured_latent_perturbation import PerturbationDiffusionDataset
 from trellis2.trainers.flow_matching.normal_dit_v2 import NormalDitV2Trainer
 from trellis2.utils.data_utils import recursive_to_device
 cfg=json.loads(pathlib.Path(c['config']['path']).read_text());dsargs=cfg['dataset']['args'];args=cfg['trainer']['args']
 # Explicit fixed view via the original loader; skip population-wide indexing only.
 ds=PerturbationDiffusionDataset.__new__(PerturbationDiffusionDataset);ds.image_size=dsargs['image_size'];ds.normal_root_key='render_normal_world_cond'
 for role in ['pbr','shape','tex']:
  norm=dsargs[role+'_slat_normalization'];setattr(ds,role+'_slat_normalization',norm);setattr(ds,role+'_slat_mean',torch.tensor(norm['mean']).reshape(1,-1));setattr(ds,role+'_slat_std',torch.tensor(norm['std']).reshape(1,-1))
 roots={k:str(a.data_root/v) for k,v in [('normal_latent','normal_latents'),('shape_latent','shape_latents'),('tex_latent','tex_latents'),('render_cond','renders_cond'),('render_normal_world_cond','renders_normal_world_cond')]}
 batch=ds.get_fixed_instance(roots,c['uid'],0);batch['cond']=batch['cond'].unsqueeze(0)
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.set_num_threads(4)
 mc=cfg['models']['denoiser'];w=next(x for x in weights if x['role']=='denoiser_step0016000.pt');assert sha(w['path'])==w['sha256']
 model=getattr(models,mc['name'])(**mc['args']);model.load_state_dict(torch.load(w['path'],map_location='cpu',weights_only=True,mmap=True),strict=True);model=model.cuda().train()
 trainer=NormalDitV2Trainer.__new__(NormalDitV2Trainer);trainer.models={'denoiser':model};trainer.training_models=trainer.models
 trainer.t_schedule=args['t_schedule'];trainer.sigma_min=args['sigma_min'];trainer.p_uncond=args['p_uncond'];trainer.image_cond_model=None
 trainer.image_cond_model_config=json.loads(json.dumps(args['image_cond_model']))
 local=a.dino
 dino=json.loads(a.dino_manifest.read_text())
 assert dino
 for r in dino:assert sha(r['path'])==r['sha256']
 trainer.image_cond_model_config['args']['model_name']=str(local)
 batch=recursive_to_device(batch,'cuda');captures={}
 def capture(name,t):
  t=t.detach().cpu().contiguous();v=t.float();np.savez_compressed(a.output/(name+'.npz'),values=v.numpy());captures[name]=dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest(),values=v.flatten()[:64].tolist(),mean=float(v.mean()),max_abs=float(v.abs().max()))
 capture('normal_target',batch['x_0'].feats);capture('shape_pbr',batch['concat_cond'].feats);capture('conditioning_image',batch['cond'])
 noise_time=trainer.diffuse
 def diffuse(x,t,noise=None):
  capture('noise',noise.feats);capture('timestep',t)
  np.savez_compressed(a.output/'noise_time.npz',coords=x.coords.cpu().numpy(),noise=noise.feats.float().cpu().numpy(),t=t.cpu().numpy())
  result=noise_time(x,t,noise);capture('noisy_normal',result.feats);return result
 trainer.diffuse=diffuse
 original_cond=trainer.get_cond
 def get_cond(*args,**kwargs):
  result=original_cond(*args,**kwargs);capture('dino_condition',result);return result
 trainer.get_cond=get_cond
 original_v=trainer.get_v
 def get_v(*args,**kwargs):
  result=original_v(*args,**kwargs);capture('flow_target',result.feats);return result
 trainer.get_v=get_v
 handle=model.register_forward_hook(lambda m,i,o:capture('prediction',o.feats))
 np.savez_compressed(a.output/'rng_before.npz',cpu=torch.get_rng_state().numpy(),cuda=torch.cuda.get_rng_state().cpu().numpy())
 torch.cuda.reset_peak_memory_stats()
 with torch.set_grad_enabled(a.backward),torch.autocast('cuda',dtype=torch.bfloat16):terms,_=trainer.training_losses(**batch)
 def numbers(x):return {k:numbers(v) for k,v in x.items()} if isinstance(x,dict) else float(x)
 rec['terms']=numbers(terms);assert np.isfinite(rec['terms']['loss'])
 if a.backward:
  terms['loss'].backward();g=[p.grad.detach().float() for p in model.parameters() if p.grad is not None];rec['gradient_statistics']=dict(tensors=len(g),finite=all(bool(torch.isfinite(t).all()) for t in g),max_abs=max(float(t.abs().max()) for t in g));assert rec['gradient_statistics']['finite']
 handle.remove();rec.update(status='PASS',probes=captures,peak_cuda_allocated=torch.cuda.max_memory_allocated(),peak_cuda_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__,source_root=str(ROOT),model=w,config=c['config'],view_index=0)
except FileNotFoundError as e:rec.update(status='BLOCKED',error=str(e))
except Exception as e:rec.update(status='FAIL',error=repr(e),traceback=traceback.format_exc())
rec['imports']={n:dict(path=m.__file__,sha256=sha(m.__file__)) for n,m in list(sys.modules.items()) if getattr(m,'__file__',None) and pathlib.Path(m.__file__).is_file() and n.startswith(('trellis2','data_toolkit','tools.train'))}
rec['seconds']=time.monotonic()-start;(a.output/'result.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec,indent=2),flush=True)
sys.exit(0 if rec['status']=='PASS' else 1)
