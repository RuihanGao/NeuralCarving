import numpy as np
import pytest
from neuralcarving.evaluation.vae import paired_voxels,angular

def fixture():
 return np.array([[0,0,0],[1,2,3]]),np.zeros((2,6),np.float32)
def test_normal_only_and_coordinate_alignment():
 c,x=fixture();y=x.copy();y[:,3:]=100;y[:,:3]=.25
 r=paired_voxels(c,x,c[::-1],y[::-1],'absolute-ws-v1');assert r['normal_feature_l1']==.25
 assert paired_voxels(c,x,c,y,'ws-perturbation-v1')['normal_field_l1']==.5
 assert paired_voxels(c,x,c,x,'absolute-ws-v1')['normal_field_l1']==0
@pytest.mark.parametrize('bad',['missing','duplicate','nonfinite','encoding'])
def test_invalid_sparse_rejected(bad):
 c,x=fixture();b=c.copy();y=x.copy();encoding='absolute-ws-v1'
 if bad=='missing':b[1]=[2,3,4]
 if bad=='duplicate':c[1]=c[0];b=c.copy()
 if bad=='nonfinite':y[0,0]=np.nan
 if bad=='encoding':encoding='rgb'
 with pytest.raises(ValueError):paired_voxels(c,x,b,y,encoding)
def test_angular_zero_does_not_disappear():
 r=angular([[1,0,0]]*3,[[1,0,0],[0,1,0],[0,0,0]])
 assert r['angle_mean_deg']==60 and r['invalid_prediction']==1 and r['valid_angle_mean_deg']==45
