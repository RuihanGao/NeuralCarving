"""Shared harness for the cluster-D (sampler / sparse trainer) repros.

`trellis2/__init__` imports models + CUDA extensions, so the samplers package is loaded
standalone from its directory under the name `rt1_samplers`. `easydict` is stubbed when
absent (conda env `ns` has torch 2.0.1 but no easydict / pytest).

`Feats` is the smallest stand-in for `sp.SparseTensor` the samplers touch: `.feats`,
`.shape`, `.device`, `.replace`, and the elementwise ops used by `sample_once`.
Run a test file directly (`python test_x.py`) when pytest is unavailable.
"""
import importlib.util, pathlib, sys, traceback, types

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
SAMPLERS = REPO / "trellis2/pipelines/samplers"


def load_samplers():
    try:
        import easydict  # noqa: F401
    except ImportError:
        m = types.ModuleType("easydict")

        class EasyDict(dict):
            def __getattr__(self, k):
                try:
                    return self[k]
                except KeyError:
                    raise AttributeError(k)

            def __setattr__(self, k, v):
                self[k] = v

        m.EasyDict = EasyDict
        sys.modules["easydict"] = m
    name = "rt1_samplers"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, SAMPLERS / "__init__.py", submodule_search_locations=[str(SAMPLERS)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _f(o):
    return o.feats if isinstance(o, Feats) else o


class Feats:
    def __init__(self, feats):
        self.feats = feats

    @property
    def shape(self):
        return self.feats.shape

    @property
    def device(self):
        return self.feats.device

    def replace(self, feats):
        return Feats(feats)

    def __add__(self, o): return Feats(self.feats + _f(o))
    __radd__ = __add__
    def __sub__(self, o): return Feats(self.feats - _f(o))
    def __rsub__(self, o): return Feats(_f(o) - self.feats)
    def __mul__(self, o): return Feats(self.feats * _f(o))
    __rmul__ = __mul__
    def __truediv__(self, o): return Feats(self.feats / _f(o))


def make_models(torch):
    """Two deterministic stand-in denoisers (no RNG inside forward)."""
    class Tanh(torch.nn.Module):
        """v = tanh(x_t) in the parameter's dtype; records the dtype of every x_t it sees."""
        def __init__(self, dtype):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1, dtype=dtype))
            self.seen = []

        def forward(self, x_t, t, cond=None, **kw):
            self.seen.append(x_t.feats.dtype)
            return x_t.replace(torch.tanh(x_t.feats.float()).to(self.p.dtype) * self.p)

    class Oracle(torch.nn.Module):
        """Knows the true x_0 and returns the exact flow velocity for the sampler's kernel."""
        def __init__(self, x_0, sigma_min):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))
            self.x_0, self.sm = x_0, sigma_min

        def forward(self, x_t, t, cond=None, **kw):
            tt = float(t[0]) / 1000.0
            sig = self.sm + (1 - self.sm) * tt
            eps = (x_t.feats - (1 - tt) * self.x_0) / sig
            return x_t.replace((1 - self.sm) * eps - self.x_0)

    return Tanh, Oracle


def run_as_script(g):
    """pytest-free runner: python test_x.py"""
    tests = [v for k, v in sorted(g.items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            bad += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    sys.exit(1 if bad else 0)
