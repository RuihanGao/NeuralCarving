"""CPU regression tests for sparse correspondence and real mixed-mask splice paths."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'trellis2/tests/review_tier1'))
import _d_common as C
from apps.part_based_editing.masks import align_rows,latent_mask,face_regions
from apps.part_based_editing.run import norm
S=C.load_samplers();Tanh,_=C.make_models(torch)

class Contracts(unittest.TestCase):
    def test_role_unnormalization_promotes_before_decoder(self):
        z=C.Feats(torch.tensor([[1.25,-.75]],dtype=torch.bfloat16))
        stats=dict(mean=[.123456,.234567],std=[1.23456,2.34567])
        actual=norm(z,stats,inverse=True).feats
        self.assertEqual(actual.dtype,torch.float32)
        expected=z.feats.float()*torch.tensor(stats['std'])+torch.tensor(stats['mean'])
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    def test_reindex_includes_batch(self):
        coords=np.array([[0,1,2,3],[1,1,2,3]])
        np.testing.assert_array_equal(align_rows(coords,coords[::-1],np.array([[9],[4]])),[[4],[9]])
        with self.assertRaises(ValueError):align_rows(coords,np.array([[0,1,2,3],[0,1,2,3]]),np.ones((2,1)))
        with self.assertRaises(ValueError):align_rows(coords,coords+1,np.ones((2,1)))
    def test_majority_does_not_pick_first_voxel(self):
        c=np.array([[0,0,0],[1,0,0]])
        target=np.array([[0,0,0],[1,0,0],[16,0,0]])
        keep=np.array([[2,0,0],[17,0,0],[18,0,0]])
        m,f,n=latent_mask(c,target,keep)
        np.testing.assert_array_equal(m,[1,0]);np.testing.assert_allclose(f,[2/3,1/3])
        np.testing.assert_array_equal(latent_mask(c,target[::-1],keep[::-1])[0],m)
    def test_missing_mask_support_fails(self):
        with self.assertRaises(ValueError):latent_mask([[0,0,0],[4,0,0]],[[0,0,0]],[[16,0,0]])
    def test_surface_band_on_both_sides(self):
        p=np.array([[[0,0,0],[1,0,0],[0,1,0]],[[0,0,.01],[1,0,.01],[0,1,.01]],[[0,0,2],[1,0,2],[0,1,2]]])
        r,d=face_regions(p,[True,False,False]);np.testing.assert_array_equal(r,[1,1,0]);self.assertGreater(d[-1],1)
    def test_mixed_mask_jumps_keep_dtype_and_region(self):
        torch.manual_seed(12);noise=C.Feats(torch.randn(8,4).bfloat16());known=C.Feats(torch.randn(8,4));m=torch.tensor([0,1]*4)
        den=Tanh(torch.bfloat16);rep=S.RepaintFlowEulerSampler(sigma_min=0.)
        out=rep.sample(den,noise,known=known,mask=m,cond=None,steps=4,jump_length=2,jump_n_sample=3,verbose=False,repaint_generator=torch.Generator().manual_seed(99)).samples
        self.assertEqual(den.seen,[torch.bfloat16]*12)
        torch.testing.assert_close(out.feats[m==0],known.feats[m==0].bfloat16(),rtol=0,atol=0)
    def test_splice_rng_is_independent(self):
        noise=C.Feats(torch.ones(4,2));known=C.Feats(torch.zeros(4,2));m=torch.tensor([0,1,0,1])
        def run():return S.RepaintFlowEulerSampler(sigma_min=1e-5).sample(Tanh(torch.float32),noise,known=known,mask=m,cond=None,steps=4,jump_length=2,jump_n_sample=2,verbose=False,repaint_generator=torch.Generator().manual_seed(8)).samples.feats
        a=run();torch.randn(100);torch.testing.assert_close(a,run(),rtol=0,atol=0)
    def test_all_edit_parent_rng_parity(self):
        class Random(torch.nn.Module):
            def __init__(self):
                super().__init__();self.p=torch.nn.Parameter(torch.ones(1))
            def forward(self,x,t,cond=None,**kw):return x.replace(torch.randn_like(x.feats))
        n=C.Feats(torch.ones(4,2));kw=dict(cond=None,steps=4,verbose=False)
        torch.manual_seed(8);a=S.FlowEulerSampler(sigma_min=1e-5).sample(Random(),n,**kw).samples.feats;next_a=torch.randn(3)
        torch.manual_seed(8);b=S.RepaintFlowEulerSampler(sigma_min=1e-5).sample(Random(),n,known=n,mask=torch.ones(4),jump_n_sample=1,**kw).samples.feats;next_b=torch.randn(3)
        torch.testing.assert_close(a,b,rtol=0,atol=0);torch.testing.assert_close(next_a,next_b,rtol=0,atol=0)
    def test_mismatched_sparse_support_fails(self):
        n=C.Feats(torch.ones(4,2));k=C.Feats(torch.ones(4,2));n.coords=torch.arange(16).reshape(4,4);k.coords=n.coords.flip(0)
        with self.assertRaises(ValueError):S.RepaintFlowEulerSampler(sigma_min=1e-5).sample(Tanh(torch.float32),n,known=k,mask=torch.ones(4),steps=2,verbose=False)
    def test_invalid_mask_and_schedule_fail(self):
        n=C.Feats(torch.ones(4,2))
        for kw in [dict(mask=torch.ones(4)*2),dict(mask=torch.full((4,),float('nan'))),dict(mask=torch.ones(4,2)),dict(mask=torch.ones(4),jump_length=0)]:
            with self.assertRaises(ValueError):S.RepaintFlowEulerSampler(sigma_min=1e-5).sample(Tanh(torch.float32),n,known=n,steps=2,verbose=False,**kw)

if __name__=='__main__':unittest.main()
