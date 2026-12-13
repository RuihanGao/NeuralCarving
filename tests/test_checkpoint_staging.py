"""F-0027: same-step jobs cannot reuse each other's staged bytes."""
import ast
import neuralcarving
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace


def test_same_step_different_sources_are_isolated(tmp_path):
    source = Path(neuralcarving.__file__).resolve().parents[1] / "trellis2/trainers/basic.py"
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_stage_ckpt_locally")
    namespace = dict(os=os, shutil=shutil, tempfile=tempfile, time=time)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    stage = namespace[method.name]
    paths = []
    for name, content in [("a", b"first"), ("b", b"other")]:
        root = tmp_path / name
        (root / "ckpts").mkdir(parents=True)
        (root / "ckpts/fixture_step0000001.pt").write_bytes(content)
        staged = Path(stage(SimpleNamespace(output_dir=str(tmp_path / "run")), str(root), 1))
        assert (staged / "fixture_step0000001.pt").read_bytes() == content
        paths.append(staged)
    assert paths[0] != paths[1]
    shutil.rmtree(paths[1])
    assert (paths[0] / "fixture_step0000001.pt").read_bytes() == b"first"
