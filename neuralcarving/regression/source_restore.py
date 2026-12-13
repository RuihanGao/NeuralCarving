import json
from pathlib import Path
import numpy as np
import torch
from neuralcarving.artifacts import sha,write_json

def check(out,pipeline,config_dir):
    PRETRAINED=Path(pipeline);REFERENCE=Path(config_dir)
    src=np.load(out/'source_latents.npz');edit=np.load(out/'masked_latents.npz');keep=np.load(out/'latent_mask.npz')['mask']==0
    a=json.loads((PRETRAINED/'texturing_pipeline.json').read_text())['args']['tex_slat_normalization']
    b=json.loads((REFERENCE/'training_config.json').read_text())['dataset']['args']['pbr_slat_normalization']
    result={}
    for role,stats,dtype,seed in [('texture',a,torch.bfloat16,1042),('normal',b,torch.float32,2042)]:
        clean=torch.tensor(src[role],device='cuda');mean=torch.tensor(stats['mean'],device='cuda')[None];std=torch.tensor(stats['std'],device='cuda')[None]
        known=((clean-mean)/std).to(dtype)
        generator=torch.Generator(device='cuda').manual_seed(seed)
        for _ in range(12):noise=torch.randn(known.shape,device='cuda',dtype=dtype,generator=generator)
        restored=(1.0*known+1e-5*noise)*std+mean
        actual=torch.tensor(edit[role],device='cuda');k=torch.tensor(keep,device='cuda')
        error=float((actual[k]-restored[k]).abs().max())
        result[role]=dict(state_dtype=str(dtype),source_seed=seed,draws=12,
                          expected_splice_max_error=error,
                          raw_source_max_error=float((actual[k]-clean[k]).abs().max()),
                          pure_cast_roundtrip_max_error=float(((known*std+mean)[k]-clean[k]).abs().max()))
        if error!=0:raise ValueError('Final restored source differs from exact dtype/noise contract: '+str(result))
    write_json(out/'source_restore_validation.json',dict(status='complete',checks=result,code=sha(__file__),
        source=sha(out/'source_latents.npz'),edited=sha(out/'masked_latents.npz'),mask=sha(out/'latent_mask.npz'),
        note='Exact replay of twelve independent restoration draws only; zero denoiser calls. Raw source difference includes BF16 PBR cast and sigma-min noise.'))
    print(json.dumps(result))
