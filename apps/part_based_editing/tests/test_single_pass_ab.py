"""Mixed-mask CFG count and restoration contract, without learned models."""
import sys
import unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'trellis2/tests/review_tier1')]
import _d_common as C
from apps.part_based_editing.pass_a_trace import Trace
from apps.part_based_editing.sampling_policy import sample_single, opaque_bake_kwargs
from apps.part_based_editing.run import parse_args
S=C.load_samplers()

class SinglePass(unittest.TestCase):
    def test_cli_defaults_to_masked(self):
        self.assertEqual(parse_args(['--out','new/8e69_sword']).control,'masked')

    def test_policy_rejects_repeat_or_schedule_override(self):
        for settings in [dict(jump_n_sample=5),dict(steps=60)]:
            with self.assertRaises(ValueError):
                sample_single(None,None,None,counts={},**settings)

    def test_opaque_baker_compatibility(self):
        def legacy(mesh):pass
        def current(mesh,alpha_mode=None):return alpha_mode
        self.assertEqual(opaque_bake_kwargs(legacy),{})
        self.assertEqual(current(None,**opaque_bake_kwargs(current)),'OPAQUE')

    def test_material_policy_matches_existing_single_traversal(self):
        Tanh,_=C.make_models(torch)
        model=Tanh(torch.float32)
        noise=C.Feats(torch.linspace(-2,2,256).reshape(8,32))
        sampler=S.RepaintFlowEulerGuidanceIntervalSampler(1e-5)
        kw=dict(known=noise,mask=torch.arange(8)%2,cond=None,neg_cond=None,
                steps=12,rescale_t=3.,guidance_strength=1.,guidance_interval=[.6,.9],
                guidance_rescale=0.,verbose=False,jump_n_sample=1,jump_length=10)
        expected=sampler.sample(model,noise,repaint_generator=torch.Generator().manual_seed(1042),**kw)
        counts={}
        actual=sample_single(sampler,model,noise,counts=counts,
                            repaint_generator=torch.Generator().manual_seed(1042),**kw)
        torch.testing.assert_close(actual.samples.feats,expected.samples.feats,rtol=0,atol=0)
        self.assertEqual(counts,dict(euler_count=12,jump_count=0,forward_count=12))

    def test_cfg_traversal_and_each_restore(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.p=torch.nn.Parameter(torch.ones(1));self.branches=[]
            def forward(self,x,t,cond=None,**kwargs):
                self.branches.append(float(cond.item()))
                return x.replace(x.feats.tanh()+cond)
        model=Model();noise=C.Feats(torch.ones(8,32));known=C.Feats(torch.zeros(8,32));mask=torch.arange(8)%2
        sampler=S.RepaintFlowEulerCfgSampler(1e-5);trace=Trace();counts={}
        with trace.observe(sampler,model):
            result=sample_single(sampler,model,noise,counts=counts,known=known,mask=mask,cond=torch.ones(1),neg_cond=torch.zeros(1),guidance_strength=3.,guidance_rescale=0.,steps=12,rescale_t=1.,jump_n_sample=1,jump_length=10,verbose=False,repaint_generator=torch.Generator().manual_seed(2042))
        self.assertEqual((len(trace.steps),len(trace.jumps),len(trace.forwards)),(12,0,24))
        self.assertEqual(counts,dict(euler_count=12,jump_count=0,forward_count=24))
        self.assertEqual(model.branches,[1.,0.]*12)
        for i,state in enumerate(result.pred_x_t):
            t=trace.steps[i]['t_prev'];expected=(1e-5+(1-1e-5)*t)*trace.tensors[f'draw_{i:03d}']
            torch.testing.assert_close(state.feats[mask==0],expected[mask==0],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
