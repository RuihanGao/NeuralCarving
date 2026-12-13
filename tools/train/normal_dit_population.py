"""Explicit population extension; the original 5042 release remains the default."""
from pathlib import Path
from tools.train.prepare_method_d_synthetic import read,sha

def counts(root):
    root=Path(root);path=root/'population_contract.json'
    if not path.exists():return 5042,4538,504
    c=read(path)
    if c['schema']!='normal-dit-combined-population-v1' or c['counts']!=[10068,9065,1003]:raise ValueError('unrecognized combined population')
    if c['manifest_sha256']!=sha(root/'manifest.json') or c['split_sha256']!=sha(root/'split.json'):raise ValueError('population identity changed')
    assets=read(root/'manifest.json')['assets'];split=read(root/'split.json');by={a['uid']:a for a in assets}
    tr,te=set(split['train']),set(split['test'])
    if (len(by)!=len(assets) or len(assets)!=c['counts'][0] or len(tr)!=c['counts'][1] or len(te)!=c['counts'][2]
        or len(split['train'])!=len(tr) or len(split['test'])!=len(te) or tr&te or tr|te!=set(by)):
        raise ValueError('invalid combined membership')
    if {by[u]['geometry_uid'] for u in tr}&{by[u]['geometry_uid'] for u in te}:raise ValueError('geometry leakage')
    return tuple(c['counts'])
