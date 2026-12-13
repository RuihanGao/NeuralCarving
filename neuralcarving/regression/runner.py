"""Run candidate tests with explicit inputs and record actual source identity."""
import argparse
import hashlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {'trellis2', 'data_toolkit', 'neuralcarving', 'apps', 'eval', 'tools'}

class CandidateOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] not in PACKAGES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            locations = list(spec.submodule_search_locations or [])
            if spec.origin and spec.origin not in ('built-in', 'frozen'):
                locations.append(spec.origin)
            for location in locations:
                if ROOT not in Path(location).resolve().parents and Path(location).resolve() != ROOT:
                    raise ImportError(f'Non-candidate implementation: {fullname}: {location}')
        return spec

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def imports():
    result = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if path and Path(path).is_file():
            resolved = Path(path).resolve()
            if name.split('.')[0] in PACKAGES and ROOT not in resolved.parents:
                raise RuntimeError(f'Implementation escaped candidate: {name}: {resolved}')
            result[name] = {'path': str(resolved), 'sha256': sha(resolved)}
    return result

def compare_sparse(actual, expected):
    import numpy as np
    with np.load(actual) as a, np.load(expected) as b:
        if set(a.files) != set(b.files):
            raise AssertionError('Latent roles differ')
        orders = []
        for z in (a, b):
            c = z['coords']
            if len(np.unique(c, axis=0)) != len(c):
                raise AssertionError('Duplicate sparse support')
            orders.append(np.lexsort(tuple(c[:, i] for i in reversed(range(c.shape[1])))))
        if not np.array_equal(a['coords'][orders[0]], b['coords'][orders[1]]):
            raise AssertionError('Sparse support differs')
        results = {}
        for key in a.files:
            if a[key].shape != b[key].shape or a[key].dtype != b[key].dtype:
                raise AssertionError('Latent shape or dtype differs: '+key)
            x, y = a[key][orders[0]], b[key][orders[1]]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise AssertionError('Nonfinite latent values: '+key)
            diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
            results[key] = dict(exact=bool(np.array_equal(x, y)), max_abs=float(diff.max()), mean_abs=float(diff.mean()), p95_abs=float(np.percentile(diff,95)), p99_abs=float(np.percentile(diff,99)))
        return results

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', required=True, choices=['runner-tests','contracts','strict-load','exact-replay','fresh-generation','generated-reference','editing','refinement','alpha-render'])
    p.add_argument('--config', type=Path, help='External case configuration; never a Python module')
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    sys.meta_path.insert(0, CandidateOnly())
    start = time.monotonic(); report = {'case': a.case, 'candidate':str(ROOT),'source':{str(f.relative_to(ROOT)):sha(f) for package in sorted(PACKAGES) for f in sorted((ROOT/package).rglob('*.py'))}, 'status':'FAIL'}
    if a.config:
        report['config_sha256'] = sha(a.config)
    try:
        from .cases import execute
        report['result'] = execute(a.case, a.config, a.output)
        report['status'] = 'PASS'
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        report['runtime_imports'] = imports()
        report['seconds'] = time.monotonic()-start
        (a.output/'report.json').write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
