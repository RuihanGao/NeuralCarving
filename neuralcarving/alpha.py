"""GLB metadata-only opacity edits and deterministic surface-area alpha sampling."""
import copy
import hashlib
import io
import json
import struct
from pathlib import Path
import numpy as np
from PIL import Image

def unpack(path):
    blob = Path(path).read_bytes()
    magic, version, total = struct.unpack_from('<4sII', blob)
    assert magic == b'glTF' and version == 2 and total == len(blob)
    chunks, offset = [], 12
    while offset < len(blob):
        count, kind = struct.unpack_from('<II', blob, offset)
        chunks.append((kind, blob[offset+8:offset+8+count]))
        offset += 8+count
    assert chunks[0][0] == 0x4E4F534A
    doc = json.loads(chunks[0][1])
    binary = next((data for kind, data in chunks if kind == 0x004E4942), b'')
    return doc, binary, chunks, hashlib.sha256(blob).hexdigest()

def derive(path, output, mode='BLEND'):
    doc, binary, chunks, source_hash = unpack(path)
    before = copy.deepcopy(doc)
    changes = []
    for index, mat in enumerate(doc.get('materials', [])):
        old = mat.get('alphaMode', 'OPAQUE')
        if old != mode:
            mat['alphaMode'] = mode
            changes.append(dict(material=index, before=old, after=mode))
    raw = json.dumps(doc, separators=(',', ':')).encode()
    raw += b' '*((-len(raw)) % 4)
    parts = [(chunks[0][0], raw)]+chunks[1:]
    payload = b''.join(struct.pack('<II', len(data), kind)+data for kind, data in parts)
    out = struct.pack('<4sII', b'glTF', 2, len(payload)+12)+payload
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(out)
    checked, check_bin, check_chunks, digest = unpack(output)
    assert check_chunks[1:] == chunks[1:] and check_bin == binary
    for old, new in zip(before.get('materials', []), checked.get('materials', [])):
        new.pop('alphaMode', None)
        old.pop('alphaMode', None)
    assert before == checked
    return dict(source=str(path), source_sha256=source_hash, path=str(output), sha256=digest,
                changes=changes, geometry_and_textures_byte_identical=True,
                binary_sha256=hashlib.sha256(binary).hexdigest())

def accessor(doc, binary, index):
    a = doc['accessors'][index]
    assert 'sparse' not in a, 'Sparse accessor needs explicit support'
    view = doc['bufferViews'][a['bufferView']]
    assert view.get('buffer', 0) == 0
    dtype = np.dtype({5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
    width = dict(SCALAR=1,VEC2=2,VEC3=3,VEC4=4)[a['type']]
    result = np.ndarray((a['count'],width),dtype=dtype,buffer=binary,
                        offset=view.get('byteOffset',0)+a.get('byteOffset',0),
                        strides=(view.get('byteStride',dtype.itemsize*width),dtype.itemsize)).copy()
    if a.get('normalized'):
        info = np.iinfo(dtype)
        result = np.maximum(result.astype(float)/info.max, -1) if info.min < 0 else result.astype(float)/info.max
    return result

def primitives(doc):
    def visit(index, parent):
        node = doc['nodes'][index]
        assert 'skin' not in node, 'Skinned prediction needs evaluated pose'
        if 'matrix' in node:
            local = np.array(node['matrix']).reshape(4,4).T
        else:
            x,y,z,w = node.get('rotation',[0,0,0,1])
            rot = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
            local = np.eye(4)
            local[:3,:3] = rot@np.diag(node.get('scale',[1,1,1]))
            local[:3,3] = node.get('translation',[0,0,0])
        matrix = parent@local
        if 'mesh' in node:
            for prim in doc['meshes'][node['mesh']]['primitives']:
                assert prim.get('mode',4) == 4 and not prim.get('targets')
                yield prim, matrix
        for child in node.get('children',[]):
            yield from visit(child,matrix)
    for root in doc['scenes'][doc.get('scene',0)].get('nodes',[]):
        yield from visit(root,np.eye(4))

def alpha_texture(doc, binary, info, source):
    tex = doc['textures'][info['index']]
    img = doc['images'][tex['source']]
    if 'bufferView' in img:
        view = doc['bufferViews'][img['bufferView']]
        raw = binary[view.get('byteOffset',0):view.get('byteOffset',0)+view['byteLength']]
    else:
        assert not img['uri'].startswith('data:'), 'data URI not implemented'
        raw = (Path(source).parent/img['uri']).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        has_alpha = 'A' in im.getbands() or 'transparency' in im.info
        values = np.array(im.convert('RGBA').getchannel('A')) if has_alpha else np.full((im.height,im.width),255,np.uint8)
    sampler = doc.get('samplers',[])[tex['sampler']] if 'sampler' in tex else {}
    return values, sampler, has_alpha

def tex_sample(alpha, uv, sampler):
    h,w = alpha.shape
    def indices(index,size,mode):
        if mode == 33071:return np.clip(index,0,size-1)
        if mode == 33648:
            a = index%(2*size)
            return np.where(a<size,a,2*size-1-a)
        assert mode == 10497
        return index%size
    x,y = uv[:,0]*w-.5,uv[:,1]*h-.5
    x0,y0 = np.floor(x).astype(int),np.floor(y).astype(int)
    sx,sy = sampler.get('wrapS',10497),sampler.get('wrapT',10497)
    fx,fy = x-x0,y-y0
    # LOD0 bilinear sampling; no projection-dependent mip level is assumed.
    return ((1-fx)*(1-fy)*alpha[indices(y0,h,sy),indices(x0,w,sx)]+
            fx*(1-fy)*alpha[indices(y0,h,sy),indices(x0+1,w,sx)]+
            (1-fx)*fy*alpha[indices(y0+1,h,sy),indices(x0,w,sx)]+
            fx*fy*alpha[indices(y0+1,h,sy),indices(x0+1,w,sx)])/255

def audit(path, seed, samples=131072):
    doc,binary,_,digest = unpack(path)
    active = list(primitives(doc))
    rng = np.random.default_rng(seed)
    surfaces, material_info, textures = [], {}, {}
    for prim,matrix in active:
        p = accessor(doc,binary,prim['attributes']['POSITION']).astype(float)
        p = p@matrix[:3,:3].T+matrix[:3,3]
        face = accessor(doc,binary,prim['indices']).reshape(-1,3) if 'indices'in prim else np.arange(len(p)).reshape(-1,3)
        area = np.linalg.norm(np.cross(p[face[:,1]]-p[face[:,0]],p[face[:,2]]-p[face[:,0]]),axis=1)*.5
        mid = prim.get('material',-1)
        mat = doc['materials'][mid] if mid>=0 else {}
        pbr = mat.get('pbrMetallicRoughness',{})
        info = pbr.get('baseColorTexture')
        factor = pbr.get('baseColorFactor',[1,1,1,1])[3]
        material_info[mid] = dict(index=mid,mode=mat.get('alphaMode','OPAQUE'),factor=factor,has_base_color_texture=info is not None)
        if info:
            ti = info['index']
            if ti not in textures:textures[ti] = alpha_texture(doc,binary,info,path)
            tex,sampler,has_alpha = textures[ti]
            material_info[mid].update(has_alpha_channel=has_alpha,atlas_alpha_min=int(tex.min()),atlas_alpha_max=int(tex.max()))
            ext = info.get('extensions',{}).get('KHR_texture_transform',{})
            tc = ext.get('texCoord',info.get('texCoord',0))
            uv = accessor(doc,binary,prim['attributes'][f'TEXCOORD_{tc}']).astype(float)
            angle = ext.get('rotation',0)
            rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            uv = (uv*np.array(ext.get('scale',[1,1])))@rotation.T+np.array(ext.get('offset',[0,0]))
        else:
            tex,sampler,uv = None,None,None
        surfaces.append((area,face,uv,tex,sampler,factor))
    areas = np.array([x[0].sum()for x in surfaces])
    assert areas.sum()>0
    counts = rng.multinomial(samples,areas/areas.sum())
    alphas=[]
    for n,(area,face,uv,tex,sampler,factor) in zip(counts,surfaces):
        if n == 0:continue
        if tex is None or tex.min()==tex.max():
            alphas.append(np.full(n,factor*(1 if tex is None else tex.flat[0]/255)))
            continue
        ids = rng.choice(len(area),size=n,p=area/area.sum())
        q = rng.random((n,2));root=np.sqrt(q[:,0])
        weights=np.stack([1-root,root*(1-q[:,1]),root*q[:,1]],axis=1)
        positions=(uv[face[ids]]*weights[:,:,None]).sum(axis=1)
        alphas.append(tex_sample(tex,positions,sampler)*factor)
    alpha=np.concatenate(alphas)
    assert np.isfinite(alpha).all()
    baker = any(m.get('extras',{}).get('voxel_bake',{}).get('policy','').startswith('supplied-mesh-voxel-bake')for m in doc.get('meshes',[]))
    return dict(source_sha256=digest,voxel_baker=baker,materials=list(material_info.values()),samples=samples,
                alpha_min_sampled=float(alpha.min()),alpha_mean=float(alpha.mean()),
                opacity_loss_percent=float((1-alpha).mean()*100),
                surface_percent_below={str(t):float((alpha<t).mean()*100) for t in [.99,.95,.9,.5,.1]},
                alpha_quantiles={str(q):float(np.quantile(alpha,q))for q in [0,.001,.01,.05,.5,1]})
