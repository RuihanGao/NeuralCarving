import hashlib,json,sys
from pathlib import Path

records=[]
out=None
def summarize(z):
 import torch,numpy as np
 f=z.feats.detach().cpu() if hasattr(z,'feats') else z.detach().cpu();a=f.float().numpy();result={'shape':list(f.shape),'dtype':str(f.dtype),'units':'model latent units','sha256_original_dtype_bytes':hashlib.sha256(f.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),'min':float(a.min()),'max':float(a.max()),'mean':float(a.mean()),'std':float(a.std()),'probe':a.reshape(-1)[:256].tolist()}
 if hasattr(z,'coords'):
  c=z.coords.detach().cpu().numpy();order=np.lexsort(tuple(c[:,i] for i in reversed(range(c.shape[1]))));result.update(coords_sha256=hashlib.sha256(c.tobytes()).hexdigest(),canonical_coords_sha256=hashlib.sha256(c[order].tobytes()).hexdigest(),canonical_features_f32_sha256=hashlib.sha256(a[order].tobytes()).hexdigest(),coords_probe=c[:8].tolist())
 return result

def trace(frame,event,arg):
 path=frame.f_code.co_filename
 if path.endswith('/samplers/flow_euler.py') and frame.f_code.co_name=='sample':
  if event=='return' and arg is not None and 't_pairs' in frame.f_locals:
   row={'sampler':type(frame.f_locals['self']).__name__,'steps':frame.f_locals.get('steps'),'rescale_t':frame.f_locals.get('rescale_t'),'noise':summarize(frame.f_locals['noise']),'final':summarize(arg.samples),'selected_states':{str(i):summarize(arg.pred_x_t[i]) for i in [0,5,11] if i<len(arg.pred_x_t)}}
   cond=frame.f_locals.get('cond')
   if hasattr(cond,'detach'):row['dino_cond']=summarize(cond)
   records.append(row);(out/'sampler_probes.json').write_text(json.dumps(records,indent=2))
  return trace
 return None

def start(folder):
 global out,records
 out=Path(folder);records=[]
 sys.settrace(trace)
def stop():
 sys.settrace(None)
 return records
