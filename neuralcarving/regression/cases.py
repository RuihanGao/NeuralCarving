import json
from pathlib import Path
from types import SimpleNamespace
from .runner import ROOT, sha, compare_sparse

CONTRACTS = [
 'data_toolkit/test_method_d_perturbation.py',
 *['data_toolkit/test_ws_perturbation.py::'+n for n in [
 'test_codec_endpoints_zero_rounding_and_bound','test_codec_rejects_invalid_without_clamp',
 'test_codec_rejects_zero_sentinel_and_wrong_type','test_persistence_and_coordinate_alignment',
 'test_composition_invalid_missing_nearzero_and_partial_support','test_composition_feature_gradient']],
 'eval/lib/test_review_normal_frames_mikktspace.py',
 'apps/part_based_editing/tests/test_contracts.py','apps/part_based_editing/tests/test_single_pass_ab.py']

def execute(case, config, output):
 if case in ('contracts','runner-tests'):
  import pytest
  code=pytest.main(['-q','-p','no:cacheprovider','--basetemp',str(output/'tmp'),'--junitxml',str(output/'junit.xml'),*[str(ROOT/p) for p in (CONTRACTS if case=='contracts' else ['neuralcarving/_tests' if (ROOT/'neuralcarving/_tests').is_dir() else 'tests'])]])
  if code: raise RuntimeError(f'Contract tests failed: {code}')
  import xml.etree.ElementTree as ET
  suite=ET.parse(output/'junit.xml').getroot().find('testsuite')
  if int(suite.attrib.get('skipped',0)): raise RuntimeError('Scientific tests skipped')
  return dict(tests=int(suite.attrib['tests']),skipped=0)
 cfg=json.loads(config.read_text())
 for item in cfg['authenticated_inputs']:
  if sha(item['path']) != item['sha256']: raise ValueError('Input identity mismatch: '+item['path'])
 if case == 'strict-load':
  import torch,gc
  from safetensors.torch import load_file
  from trellis2 import models
  torch.set_num_threads(4);results=[]
  for role in cfg['models']:
   spec=role['architecture']; model=getattr(models,spec['name'])(**spec['args']).eval()
   state=load_file(role['path']) if role['path'].endswith('.safetensors') else torch.load(role['path'],map_location='cpu',weights_only=True,mmap=True)
   match=model.load_state_dict(state,strict=True)
   results.append(dict(role=role['role'],keys=len(state),missing=match.missing_keys,unexpected=match.unexpected_keys));del state,model;gc.collect()
  return results
 if case in ('exact-replay','fresh-generation','generated-reference'):
  import shutil,subprocess,os
  from neuralcarving import infer,prepare_pbr
  from neuralcarving.cli import generate
  uid=cfg['uid'];work=output/'work';asset=work/'assets'/uid;asset.mkdir(parents=True)
  inputs=output/'inputs';(inputs/'inputs').mkdir(parents=True);(inputs/'inputs'/uid).symlink_to(cfg['input_dir'])
  (inputs/'selection.json').write_text(json.dumps({'assets':[{'uid':uid}]}))
  for name in ['training_config.json','selected_normal_vae.json','weights.json']:
   shutil.copyfile(Path(cfg['config_dir'])/name,work/name)
  args=SimpleNamespace(workdir=str(work),inputs=str(inputs),uid=uid,method='D16_MS',limit=None,shard=0,**cfg['runtime'])
  if case=='fresh-generation':
   subprocess.run([os.environ.get('BLENDER_PATH','blender'),'-t','4','-b','--python-exit-code','1','-P',str(ROOT/'scripts/prepare_geometry.py'),'--','--input',cfg['input_dir'],'--out',str(asset)],check=True)
   prepare_pbr.main(args)
  else:
   for name in ['mesh.npz','rgb_latents.npz','rgb_cache.json','conditioning.json']:
    shutil.copyfile(Path(cfg['prepared_dir'])/name,asset/name)
   shutil.copyfile(cfg['normal_reference'],asset/'view_conditioning_tex_normal_world.png')
  from . import probes
  probes.start(output)
  try:
   if case=='generated-reference':
    from neuralcarving import generated_reference
    shutil.copyfile(cfg['normal_reference'],asset/'generated_normal_reference.png')
    shutil.copyfile(cfg['conversion'],asset/'frontend_conversion.json')
    generate(args, reference="generated", alpha_mode="OPAQUE")
   else: generate(args, alpha_mode="OPAQUE")
  finally: probes.stop()
  if cfg.get('expected_probes'):
   expected=json.loads(Path(cfg['expected_probes']).read_text())
   actual=json.loads((output/'sampler_probes.json').read_text())
   if actual!=expected: raise AssertionError('Sampler intermediate probes differ')
  comparison=compare_sparse(asset/'latents.npz',cfg['expected_latents'])
  (output/'comparison.json').write_text(json.dumps(comparison,indent=2))
  if not all(row['exact'] for row in comparison.values()): raise AssertionError('Latent discrepancy; inspect earliest stage')
  if sha(asset/'textured_sep_normal_diffusion.glb') != cfg['expected_glb_sha256']: raise AssertionError('GLB bytes differ')
  if sha(asset/'public.glb') != cfg['expected_glb_sha256']: raise AssertionError('Captured-policy public export bytes differ')
  return comparison
 if case in ('editing','refinement'):
  import shutil
  from neuralcarving import editing,refinement
  work=output/'work';work.mkdir()
  if case=='editing':
   for name in cfg['prepared_files']: shutil.copyfile(Path(cfg['prepared_dir'])/name,work/name)
   args=SimpleNamespace(out=work,**cfg['arguments'])
   editing.run(args)
   from .source_restore import check
   check(work,args.pipeline,args.config_dir)
   actual=work/'masked_latents.npz';glb=work/'masked.glb'
  else:
   args=SimpleNamespace(out=str(work),**cfg['arguments'])
   refinement.run(args)
   actual=work/'normal_latents.npz';glb=work/'generated.glb'
  comparison=compare_sparse(actual,cfg['expected_latents'])
  (output/'comparison.json').write_text(json.dumps(comparison,indent=2))
  if not all(row['exact'] for row in comparison.values()): raise AssertionError('Application latent mismatch')
  if sha(glb)!=cfg['expected_glb_sha256']: raise AssertionError('Application GLB differs')
  return comparison
 if case=='alpha-render':
  import os,subprocess
  import numpy as np
  from PIL import Image
  from neuralcarving import alpha
  from neuralcarving.export import export_glb
  from .rendering import compare_image, policy_accepts
  policy=cfg.get('render_repeatability')
  result={};differences=[]
  for mode in ['BLEND','OPAQUE']:
   glb=output/(mode+'.glb');export_glb(Path(cfg['source_glb']),glb,alpha_mode=mode)
   folder=output/mode
   subprocess.run([os.environ.get('BLENDER_PATH','blender'),'-b','-t','4','--python-exit-code','1','-P',str(ROOT/'scripts/render.py'),'--','--glb',str(glb),'--out',str(folder),'--normal'],check=True)
   actual_meta=json.loads((folder/'render_meta.json').read_text())
   expected_meta=json.loads((Path(cfg['expected_metadata_dir'])/(mode+'.json')).read_text())
   for key in ('frames','view_transform','normal_frame','lighting_seed','cycles_samples_shaded','cycles_samples_normal'):
    if actual_meta[key]!=expected_meta[key]:raise AssertionError('Render metadata differs: '+key)
   doc=alpha.unpack(glb)[0]
   if any(m.get('alphaMode','OPAQUE')!=mode for m in doc['materials']):raise AssertionError('Alpha policy differs')
   result[mode]={}
   paths=[folder/f'view{i}_{mod}.png' for i in range(4) for mod in ['shaded','tex_normal_world']]
   for path in paths:
    expected=Path(cfg['expected_dir'])/mode/path.name
    x=np.asarray(Image.open(path));y=np.asarray(Image.open(expected))
    if x.shape!=(512,512,4) or not (x[...,3]>12).any(): raise AssertionError('Invalid render: '+str(path))
    if 'normal' in path.name and not (x[...,:3][x[...,3]>12]>12).any(): raise AssertionError('Black normal pass')
    exact=bool(np.array_equal(x,y))
    delta=np.abs(x.astype(np.float64)-y.astype(np.float64))
    mask=(x[...,3]>12)&(y[...,3]>12)
    row=dict(sha256=sha(path),exact=exact,max_abs=float(delta.max()),mean_abs=float(delta.mean()),rms=float(np.sqrt(np.mean(delta**2))),different_values=int(np.count_nonzero(delta)),alpha_exact=bool(np.array_equal(x[...,3],y[...,3])),foreground_intersection=int(mask.sum()))
    if 'normal' in path.name:
     nx=x[...,:3].astype(np.float64)/127.5-1;ny=y[...,:3].astype(np.float64)/127.5-1
     nx/=np.maximum(np.linalg.norm(nx,axis=-1,keepdims=True),1e-12);ny/=np.maximum(np.linalg.norm(ny,axis=-1,keepdims=True),1e-12)
     angle=np.degrees(np.arccos(np.clip((nx*ny).sum(-1),-1,1)))[mask]
     row.update(angular_mean_degrees=float(angle.mean()),angular_p95_degrees=float(np.percentile(angle,95)))
    row.update(compare_image(x,y,policy))
    result[mode][path.name]=row
   if not policy_accepts(result[mode],policy):differences.append(mode)
  (output/'render-comparison.json').write_text(json.dumps(result,indent=2))
  if differences:raise AssertionError('Matched renders differ: '+', '.join(differences))
  return dict(kind='metadata conversion and matched renders; NOT two-baker replay',modes=result)
 raise ValueError(case)
