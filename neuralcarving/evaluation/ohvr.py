"""Canonical glTF OHVR; no renderer strength substitution."""
import numpy as np
from pygltflib import GLTF2
from eval.lib.tangent_spec import _accessor_array
from tools.eval.normal_geometry_real.mesh import load_mesh, sample_texture


def load(path):
    m = load_mesh(path, textures=True)
    g = GLTF2().load(str(path)); blob = g.binary_blob()
    unsupported = [x for x in m['unsupported'] if x not in ('nonzero_normal_texcoord', 'normal_texture_extensions')]
    if unsupported:
        raise ValueError(str(unsupported))
    for p in m['primitives']:
        prim = g.meshes[p['mesh']].primitives[p['primitive']]
        nt = g.materials[prim.material].normalTexture if prim.material is not None else None
        if nt:
            ext = nt.extensions or {}
            if set(ext) - {'KHR_texture_transform'}:
                raise ValueError('unsupported normal extension')
            tr = ext.get('KHR_texture_transform', {})
            coord = tr.get('texCoord', nt.texCoord or 0)
            acc = getattr(prim.attributes, f'TEXCOORD_{coord}', None)
            if acc is None:
                raise ValueError('referenced normal texture lacks UV')
            uv = _accessor_array(g, blob, acc).astype(float)
            a = tr.get('rotation', 0); c, s = np.cos(a), np.sin(a)
            p['UV'] = (uv * tr.get('scale', [1, 1])) @ np.array([[c, s], [-s, c]]) + tr.get('offset', [0, 0])
    return m


def decode(rgb, scale=1):
    x = 2 * np.asarray(rgb, dtype=float) - 1
    x[..., :2] *= scale
    length = np.linalg.norm(x, axis=-1)
    good = np.isfinite(x).all(-1) & (length > 1e-12)
    return np.divide(x, length[..., None], out=np.full_like(x, np.nan), where=good[..., None]), good


def at_uv(p, uv):
    if not p['normal_present']:
        return np.tile([0., 0., 1.], (len(uv), 1))
    return decode(sample_texture(p['texture'], uv, p['normal_sampler']), p['normal_scale'])[0]


def vertex(m):
    values=[]; count=0
    for p in m['primitives']:
        count += len(p['P'])
        used=np.unique(p['F'])
        uv=p['UV'][used] if p['UV'] is not None else np.zeros((len(used),2))
        values.append(at_uv(p, uv))
    return np.concatenate(values), count


def surface(m, face, bary):
    result=np.full((len(face),3),np.nan); start=0
    for p in m['primitives']:
        hit=(face>=start)&(face<start+len(p['F'])); f=face[hit]-start
        uv=np.einsum('ni,nij->nj',bary[hit],p['UV'][p['F'][f]]) if p['UV'] is not None else np.zeros((sum(hit),2))
        result[hit]=at_uv(p,uv); start+=len(p['F'])
    return result


def summarize(m, weights=None):
    good=np.isfinite(m).all(1)&(np.linalg.norm(m,axis=1)>1e-12)
    w=np.ones(len(m)) if weights is None else np.asarray(weights)
    good &= np.isfinite(w)&(w>0)
    z=m[good,2]; w=w[good]; total=w.sum()
    out=dict(evaluated_count=len(m), valid_count=int(sum(good)), invalid_count=int(sum(~good)), violating_count=int(sum(z<0)))
    if not total:
        return dict(out, ohvr=None)
    frac=lambda mask:float(100*w[mask].sum()/total)
    angle=np.degrees(np.arccos(np.clip(z,-1,1)))
    order=np.argsort(angle); cum=np.cumsum(w[order])/total
    out.update(ohvr=frac(z<0),minimum_z=float(z.min()),tangent_percent=frac(z==0),near_zero_percent=frac((abs(z)<=1e-6)&(z!=0)),valid_weight=float(total))
    for q,name in [(0.5,'median'),(.95,'p95'),(.99,'p99')]:
        out['inclination_'+name]=float(angle[order[min(np.searchsorted(cum,q),len(order)-1)]])
    for deg in [60,75,90,105,120]:
        out[f'above_{deg}']=frac(z<0) if deg==90 else frac(angle>deg)
    out['histogram']=np.histogram(angle,bins=np.arange(181),weights=w/total)[0].tolist()
    return out


def main():
    """Canonical material-normal OHVR on an explicit, authenticated cohort."""
    import argparse
    import hashlib
    import json
    from pathlib import Path
    from tools.eval.normal_geometry_real.surface import cells
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = manifest['assets']
    if not rows or len({row['uid'] for row in rows}) != len(rows):
        raise ValueError('Explicit unique cohort required')
    results = {}
    for row in rows:
        path = Path(row['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('GLB hash mismatch')
        mesh = load(path)
        samples = cells(mesh, budget=200000)
        normals, count = vertex(mesh)
        results[row['uid']] = dict(vertex=summarize(normals), source_vertices=count,
            surface=summarize(surface(mesh, samples['face'], samples['bary']), samples['area']))
    means = {}
    for role in ('vertex', 'surface'):
        values = [r[role]['ohvr'] for r in results.values()]
        if any(value is None for value in values):
            raise ValueError('Undefined asset OHVR; do not silently drop cohort members')
        means[role] = float(np.mean(values))
    with args.output.open('x') as stream:
        json.dump(dict(per_asset=results, equal_asset_ohvr_percent=means,
                       surface_budget=200000, protocol='canonical-glTF-normal-scale-UV-transform'), stream, indent=2)


if __name__ == '__main__':
    main()
