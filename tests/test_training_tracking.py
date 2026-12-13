"""Constructor policy tests without allocating models or creating an optimizer."""
import ast
import neuralcarving
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(neuralcarving.__file__).resolve().parents[1]


@pytest.mark.parametrize("kind", ["vae", "dit"])
def test_tracking_optional_and_explicit_requirement(tmp_path, kind):
    class Base:
        def __init__(self, *args, **kwargs):
            self.is_master = True
            self.use_wandb = False
            self.world_size = 1
            self.rank = 0
            self.device = "cpu"
            self.models = {"encoder": object(), "decoder": object()}
            self.model_params = [SimpleNamespace(requires_grad=True)]
            self.output_dir = str(tmp_path)
            self._validation_ids = ["fixture"]

    relative, name = {
        "vae": ("vae/normal_vae.py", "NormalVaeTrainer"),
        "dit": ("flow_matching/synthetic_perturbation.py", "SyntheticPerturbationTrainer"),
    }[kind]
    source = ROOT / "trellis2/trainers" / relative
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    # Execute the actual constructor, substituting only its expensive parent.
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"]
    namespace = dict(torch=torch, Path=Path, json=__import__("json"),
                     BasicTrainer=Base, PbrVaeTrainer=Base,
                     ImageConditionedSparseFlowMatchingCFGTrainer=Base,
                     NormalAttributeRenderer=lambda *args, **kwargs: object())
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), "exec"), namespace)
    trainer = namespace[name]
    trainer()
    with pytest.raises(RuntimeError, match="W&B"):
        trainer(require_wandb=True)


def test_v2_disabled_tracking_does_not_import_wandb(monkeypatch):
    import builtins
    source = ROOT / "trellis2/trainers/vae/normal_vae_v2.py"
    tree = ast.parse(source.read_text())
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                 and any(isinstance(child, ast.Import) and any(alias.name == "wandb" for alias in child.names)
                         for child in node.body))
    original_import = builtins.__import__
    def no_tracking(name, *args, **kwargs):
        if name == "wandb":
            raise AssertionError("disabled tracking imported wandb")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_tracking)
    exec(compile(ast.Module(body=[guard], type_ignores=[]), str(source), "exec"),
         dict(self=SimpleNamespace(use_wandb=False, step=1, log_every=1), result={"updated": True}))
