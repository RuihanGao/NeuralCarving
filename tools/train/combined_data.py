"""Combine immutable VAE caches without copying payloads or changing geometry splits."""
from pathlib import Path
import copy


def combine(parents, canonical_split):
    """Pure builder: namespaced samples, original geometry partition, exact provenance."""
    train, test = set(canonical_split['train']), set(canonical_split['test'])
    if train & test or len(train)!=len(canonical_split['train']) or len(test)!=len(canonical_split['test']):
        raise ValueError('invalid canonical geometry split')
    assets=[]; adopted=[]; split=dict(train=[],test=[]); seen=set(); namespaces=set()
    for namespace, prepared, parent_split, index, curation in parents:
        if namespace in namespaces or not namespace.isalnum():raise ValueError('invalid namespace')
        namespaces.add(namespace)
        rows={r['uid']:r for r in index['assets']}
        records=prepared['assets']; ids={r['uid'] for r in records}
        ptr,pte=set(parent_split['train']),set(parent_split['test'])
        if (len(rows)!=len(index['assets']) or len(ids)!=len(records) or ids!=set(rows)
            or ptr & pte or ptr | pte != ids or not ptr<=train or not pte<=test
            or len(ptr)!=len(parent_split['train']) or len(pte)!=len(parent_split['test'])):
            raise ValueError('foreign, duplicate, incomplete or leaking parent membership')
        for original in records:
            geometry=original['uid']; uid=namespace+'__'+geometry; source=rows[geometry]
            if uid in seen:raise ValueError('duplicate sample')
            seen.add(uid)
            for key in ('assignment_sha256','execution_id'):
                if original[key]!=source[key]:raise ValueError('cache/adoption identity mismatch')
            if original['resolution']!=1024 or original['adapter']!='method-d-ws-perturbation-as-color-v1':
                raise ValueError('incompatible normal representation')
            r=copy.deepcopy(original);r.update(uid=uid,geometry_uid=geometry,namespace=namespace,original_cache_receipt=copy.deepcopy(original))
            a=copy.deepcopy(source);a.update(uid=uid,geometry_uid=geometry,namespace=namespace,curation_root=curation,original_adoption=copy.deepcopy(source))
            assets.append(r);adopted.append(a);split['train' if geometry in train else 'test'].append(uid)
    for k in ('train','test'):split[k].sort()
    split.update(schema='normal-vae-combined-geometry-split-v1',geometry_disjoint=True,
                 policy='inherit original geometry split across all material namespaces; no material coverage constraint')
    return dict(schema='normal-vae-prepared-v1',assets=sorted(assets,key=lambda r:r['uid'])),dict(schema='normal-vae-combined-adoption-references-v1',assets=sorted(adopted,key=lambda r:r['uid'])),split


def development(prepared,eligible,count=64):
    by={r['uid']:r for r in prepared['assets']};names=sorted({r['namespace'] for r in by.values()})
    if count%len(names):raise ValueError('unbalanced development size')
    cohorts={}
    for split in ('train','test'):
        ids=[]
        for name in names:
            ordered=sorted((u for u in eligible[split] if by[u]['namespace']==name),key=lambda u:(by[u]['active_voxels'],u))
            n=count//len(names)
            if len(ordered)<n:raise ValueError('insufficient development samples')
            ids.extend(ordered[round(i*(len(ordered)-1)/(n-1))] for i in range(n))
        cohorts[split]=dict(uids=ids,fixed_continuity_uids=ids[:2]+ids[count//2:count//2+2],
                            strata={u:dict(namespace=by[u]['namespace'],active_voxels=by[u]['active_voxels']) for u in ids})
    return dict(schema='normal-vae-combined-development-v1',cohorts=cohorts,
                full_endpoint_population=eligible['test'],selection='equal material-pool counts; deterministic active-voxel quantiles; 64 train and 64 held-out samples')
