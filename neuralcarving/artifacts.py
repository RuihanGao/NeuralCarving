import hashlib,json
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)

def verify_receipt(path, identity):
    """Fail closed on stale or incomplete output; never overwrite a failed campaign."""
    path = Path(path)
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    if receipt.get('status') != 'complete' or receipt['identity'] != identity:
        raise ValueError('stale/incomplete receipt; choose a new run directory: ' + str(path))
    for name, expected in receipt['outputs'].items():
        if sha(path.parent / name) != expected:
            raise ValueError('changed output: ' + name)
    return True

def finish(path, identity, outputs, **metadata):
    path = Path(path)
    write_json(path, dict(status='complete', identity=identity,
                         outputs={str(Path(p).relative_to(path.parent)): sha(p) for p in outputs},
                         **metadata))


def select_application_components():
    """Select the application's captured source variant before dataset import."""
    import importlib.util
    import sys
    if 'trellis2.datasets.structured_latent_svpbr' in sys.modules:
        raise RuntimeError('Application source selection requires a fresh process')
    path = Path(__file__).resolve().parents[1]/'trellis2/datasets/components_current.py'
    name = 'trellis2.datasets.components'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
