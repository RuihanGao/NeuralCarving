import numpy as np
from neuralcarving.evaluation.ohvr import decode,summarize,at_uv
from eval.lib.normal_frames import tangent_to_world


def test_exact_counts():
    n=np.tile([0.,0.,1.],(100,1)); n[:5,2]=-1
    r=summarize(n)
    assert r['ohvr']==5 and r['violating_count']==5 and r['valid_count']==100
    assert summarize(n,np.arange(1,101))['ohvr']==100*15/5050


def test_relief_tangent_invalid():
    a=np.radians([0,30,60,75,89]); n=np.stack([np.sin(a),a*0,np.cos(a)],1)
    assert summarize(n)['ohvr']==0
    r=summarize(np.vstack([n,[1,0,0],[np.nan,0,1],[0,0,0]]))
    assert r['invalid_count']==2 and r['tangent_percent']==100/6
    assert decode([[.5,.5,.5]])[1][0]==False
    assert decode([[1,.5,0]],0)[0][0,2]==-1


def test_mirror_rotation():
    from scipy.spatial.transform import Rotation
    n=np.tile([0.,0.,1.],(4,1)); t=np.tile([1.,0.,0.],(4,1))
    m=np.array([[0,0,1],[.8,0,.6],[1,0,0],[.8,0,-.6]])
    for w in [np.ones(4),-np.ones(4)]:
        d=tangent_to_world(m,n,t,w)
        assert np.allclose(np.sum(d*n,1),m[:,2])
        r=Rotation.from_rotvec([.3,.7,1.2]).as_matrix()
        assert np.allclose(np.sum((d@r.T)*(n@r.T),1),m[:,2])


def test_interior_missed():
    im=np.tile([.5,.5,1.],(16,16,1)); im[4:8,4:8,2]=0
    p=dict(normal_present=True,texture=im,normal_sampler={},normal_scale=1)
    assert summarize(at_uv(p,np.array([[0,0],[1,0],[0,1]])))['ohvr']==0
    assert summarize(at_uv(p,np.array([[.35,.35]])))['ohvr']==100


def test_100_vertex_texture_fixture_and_seams():
    from neuralcarving.evaluation.ohvr import vertex
    image=np.tile([.5,.5,1.],(1,100,1));image[0,:5,2]=0
    p=dict(P=np.zeros((100,3)),F=np.arange(102).reshape(-1,3)%100,UV=np.column_stack([(np.arange(100)+.5)/100,np.full(100,.5)]),texture=image,normal_present=True,normal_sampler={},normal_scale=1)
    v,count=vertex({'primitives':[p]});assert count==100 and summarize(v)['ohvr']==5
    q=dict(p,UV=p['UV'][::-1].copy())
    v,count=vertex({'primitives':[p,q]});assert count==200 and len(v)==200 and summarize(v)['violating_count']==10


def test_wrap_and_linear_decode():
    from tools.eval.normal_geometry_real.mesh import sample_texture
    im=np.array([[[1.,.5,0],[.5,.5,1]]])
    assert np.allclose(sample_texture(im,np.array([[1.25,.5]])),im[0,:1])
    assert np.allclose(sample_texture(im,np.array([[1.25,.5]]),{'wrapS':33071}),im[0,1:])
    assert np.allclose(sample_texture(im,np.array([[1.25,.5]]),{'wrapS':33648}),im[0,1:])
    assert decode([[.5,.5,1]])[0][0,2]==1
    r=summarize(np.array([[1.,0.,0.],[1.,0.,-1e-8],[1.,0.,1e-8]]))
    assert r['violating_count']==1 and r['tangent_percent']==100/3 and r['near_zero_percent']==200/3


def test_actual_mirrored_uv_frame():
    from eval.lib.normal_frames import uv_tangent_frame
    p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);f=np.array([[0,1,2]]);n=np.tile([0.,0,1],(3,1));uv=p[:,:2].copy()
    for sign in [1,-1]:
        t,w=uv_tangent_frame(p,f,uv*np.array([sign,1]),n,flip_v=True)
        m=np.tile([.8,0.,-.6],(3,1));d=tangent_to_world(m,n,t[0],w[0]);assert np.allclose(np.sum(d*n,1),-.6)


def test_glb_transform_and_missing_texture(tmp_path):
    from pathlib import Path
    from pygltflib import GLTF2
    from neuralcarving.evaluation.ohvr import load
    import os, pytest
    value = os.environ.get('NC_OHVR_GLB_FIXTURE')
    if not value:
        pytest.skip('set NC_OHVR_GLB_FIXTURE to the authenticated gradient fixture')
    source=Path(value)
    base=load(source);g=GLTF2().load(str(source))
    for material in g.materials:
        if material.normalTexture:
            material.normalTexture.extensions={'KHR_texture_transform':{'offset':[.1,.2],'scale':[2,3],'rotation':np.pi/2}}
    path=tmp_path/'transform.glb';g.save_binary(str(path));changed=load(path)
    for p,q in zip(base['primitives'],changed['primitives']):
        if p['normal_present']:assert np.allclose(q['UV'],(p['UV']*[2,3])@np.array([[0,1],[-1,0]])+[.1,.2])
    g.images[0].bufferView=None;g.images[0].uri='absent.png';g.save_binary(str(tmp_path/'missing.glb'))
    import pytest
    with pytest.raises(ValueError,match='external texture unsupported'):load(tmp_path/'missing.glb')


def test_geometry_only_is_base():
    p={'normal_present':False}
    assert summarize(at_uv(p,np.zeros((5,2))))['ohvr']==0
