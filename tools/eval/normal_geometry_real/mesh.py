"""Scene-aware glTF reader, normalized as the frozen renderer. No metric formulas."""
import io
import numpy as np
from PIL import Image
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation
from eval.lib.tangent_spec import _accessor_array
from eval.metrics.normal_geometry.common import normalize, angle
from eval.lib.normal_frames import uv_tangent_frame, tangent_to_world


def load_mesh(path, textures=False):
    g=GLTF2().load(str(path));blob=g.binary_blob()
    primitives=[];unsupported=[]
    def visit(index,parent):
        node=g.nodes[index]
        if node.matrix:
            local=np.array(node.matrix).reshape(4,4).T
        else:
            local=np.eye(4);local[:3,:3]=Rotation.from_quat(node.rotation or [0,0,0,1]).as_matrix()@np.diag(node.scale or [1,1,1]);local[:3,3]=node.translation or [0,0,0]
        M=parent@local
        if node.skin is not None:unsupported.append('skin')
        if node.mesh is not None:
            for pi,prim in enumerate(g.meshes[node.mesh].primitives):
                if prim.mode not in (None,4):raise ValueError('non-triangle primitive')
                attrs=prim.attributes
                P=_accessor_array(g,blob,attrs.POSITION)
                P=P@M[:3,:3].T+M[:3,3]
                if attrs.NORMAL is None:raise ValueError('missing authored normals')
                N=_accessor_array(g,blob,attrs.NORMAL)@np.linalg.inv(M[:3,:3])
                N,_=normalize(N)
                F=_accessor_array(g,blob,prim.indices).astype(int).ravel().reshape(-1,3) if prim.indices is not None else np.arange(len(P)).reshape(-1,3)
                UV=_accessor_array(g,blob,attrs.TEXCOORD_0) if attrs.TEXCOORD_0 is not None else None
                mat=g.materials[prim.material] if prim.material is not None else None
                nt=mat.normalTexture if mat else None
                texture=None
                if nt:
                    if nt.texCoord not in (None,0):unsupported.append('nonzero_normal_texcoord')
                    if nt.extensions:unsupported.append('normal_texture_extensions')
                    im=g.images[g.textures[nt.index].source]
                    if textures:
                        if im.bufferView is None:raise ValueError('external texture unsupported')
                        bv=g.bufferViews[im.bufferView];texture=np.array(Image.open(io.BytesIO(blob[(bv.byteOffset or 0):(bv.byteOffset or 0)+bv.byteLength])).convert('RGB'),np.float64)/255
                primitives.append(dict(P=P,N=N,F=F,UV=UV,texture=texture,normal_scale=(nt.scale if nt and nt.scale is not None else 1.),normal_present=bool(nt),material_id=prim.material,node=index,mesh=node.mesh,primitive=pi,matrix=M,tangent_present=attrs.TANGENT is not None,double_sided=bool(mat.doubleSided) if mat else False,alpha_mode=mat.alphaMode if mat else None,normal_sampler=(g.samplers[g.textures[nt.index].sampler].to_dict() if nt and g.textures[nt.index].sampler is not None else None)))
        for child in node.children or []:visit(child,M)
    roots=g.scenes[g.scene or 0].nodes
    for root in roots:visit(root,np.eye(4))
    if not primitives:raise ValueError('no scene mesh')
    p=np.concatenate([x['P'] for x in primitives]);lo=p.min(0);hi=p.max(0);scale=1/(hi-lo).max()
    # glTF Y-up to Blender Z-up: (x,-z,y).
    Q=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
    for x in primitives:
        x['P']=((x['P']-(lo+hi)/2)*scale)@Q.T;x['N']=x['N']@Q.T
        if np.linalg.det(x['matrix'][:3,:3])<0:x['F']=x['F'][:,[0,2,1]]
        x['corners']=x['P'][x['F']];x['normal_corners']=x['N'][x['F']]
    corners=np.concatenate([x['corners'] for x in primitives]);normal_corners=np.concatenate([x['normal_corners'] for x in primitives])
    cross=np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0]);area=np.linalg.norm(cross,axis=1)/2
    ng,_=normalize(cross)
    return dict(primitives=primitives,corners=corners,normal_corners=normal_corners,area=area,ng=ng,
                material=np.concatenate([np.full(len(x['F']),i) for i,x in enumerate(primitives)]),
                L=float(np.linalg.norm(corners.max((0,1))-corners.min((0,1)))),unsupported=unsupported,
                source_bounds=[lo.tolist(),hi.tolist()],source_scale=scale)


def correspondence(reference, other, tolerance=2e-6):
    """Match triangle corners geometrically with unique rounded keys; never proximity NN."""
    A=reference['corners'];B=other['corners']
    if A.shape==B.shape and np.max(abs(A-B))<tolerance:
        mapping=np.arange(len(A));permutation=np.tile([0,1,2],(len(A),1))
    else:
        # Quantization is solely an exact-key candidate index; verify full coordinates afterward.
        def key(t):return tuple(sorted(map(tuple,np.round(t,5))))
        index={}
        for j,t in enumerate(B):index.setdefault(key(t),[]).append(j)
        mapping=[];permutation=[]
        for t in A:
            candidates=index.get(key(t),[])
            if len(candidates)!=1:raise ValueError('missing/ambiguous exact triangle correspondence')
            j=candidates[0];dist=np.linalg.norm(t[:,None]-B[j][None],axis=2);order=dist.argmin(1)
            if len(set(order))!=3 or dist[np.arange(3),order].max()>tolerance:raise ValueError('triangle coordinate mismatch')
            mapping.append(j);permutation.append(order)
        mapping=np.array(mapping);permutation=np.array(permutation)
        if len(set(mapping))!=len(B) or len(A)!=len(B):raise ValueError('nonbijective triangle correspondence')
    positions=B[mapping[:,None],permutation]
    normals=other['normal_corners'][mapping[:,None],permutation]
    return dict(face_map=mapping,corner_map=permutation,max_position_error=float(abs(A-positions).max()),base_angle_deg=angle(reference['normal_corners'],normals))


def prepare_tangents(mesh):
    for p in mesh['primitives']:
        if p['normal_present'] and 'T' not in p:
            if p['UV'] is None:raise ValueError('normal texture without UV')
            p['T'],p['w']=uv_tangent_frame(p['P'],p['F'],p['UV'],p['N'],flip_v=True)


def sample_texture(image,uv,sampler=None):
    """Bilinear repeat sampling, glTF stored V increases down the image."""
    h,w=image.shape[:2];xy=uv*np.array([w,h])-.5;lo=np.floor(xy).astype(np.int64);f=xy-lo
    sampler=sampler or {}
    def idx(k,axis):
        size=[w,h][axis];mode=sampler.get(['wrapS','wrapT'][axis]) or 10497
        if mode==10497:return k%size
        if mode==33071:return np.clip(k,0,size-1)
        if mode==33648:
            k=k%(2*size);return np.where(k<size,k,2*size-1-k)
        raise ValueError('unsupported texture wrap')
    ix,iy=idx(lo[:,0],0),idx(lo[:,1],1);jx,jy=idx(lo[:,0]+1,0),idx(lo[:,1]+1,1)
    return ((1-f[:,0,None])*(1-f[:,1,None])*image[iy,ix]+
            f[:,0,None]*(1-f[:,1,None])*image[iy,jx]+
            (1-f[:,0,None])*f[:,1,None]*image[jy,ix]+
            f[:,0,None]*f[:,1,None]*image[jy,jx])


def sample(mesh,face,bary):
    result=np.empty((len(face),3));base=np.empty_like(result);start=0
    for p in mesh['primitives']:
        count=len(p['F']);hit=(face>=start)&(face<start+count);f=face[hit]-start;b=bary[hit]
        N,_=normalize(np.einsum('ni,nij->nj',b,p['normal_corners'][f]));base[hit]=N
        if p['normal_present']:
            if p['texture'] is None:raise ValueError('texture not loaded')
            uv=np.einsum('ni,nij->nj',b,p['UV'][p['F'][f]])
            ts=2*sample_texture(p['texture'],uv,p['normal_sampler'])-1;ts[:,:2]*=p['normal_scale']
            T=np.einsum('ni,nij->nj',b,p['T'][f]);w=np.sign(np.sum(b*p['w'][f],axis=1))
            result[hit]=tangent_to_world(ts,N,T,w)
        else:result[hit]=N
        start+=count
    return result,base
