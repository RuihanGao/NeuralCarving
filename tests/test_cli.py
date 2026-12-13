"""Public command routing can be exercised without importing CUDA models."""
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest
from neuralcarving import cli


def test_generation_requires_explicit_preparation_and_preserves_reference_choice(
    tmp_path, monkeypatch
):
    config = tmp_path / "arguments.json"
    config.write_text(json.dumps({"uid": "mesh", "workdir": str(tmp_path / "work")}))
    calls = []
    monkeypatch.setattr(cli, "generate", lambda args, **kw: calls.append((args, kw)))
    cli.main(["generate", "--config", str(config), "--reference", "generated"])
    args, options = calls.pop()
    assert options["alpha_mode"] == "OPAQUE"
    assert args.uid == "mesh" and args.method == "D16_MS"
    assert options["reference"] == "generated" and not options["prepare"]
    with pytest.raises(SystemExit):
        cli.main(["generate", "--config", str(config), "--reference", "unknown"])


def test_edit_routes_explicit_paths_and_default_masked_control(tmp_path, monkeypatch):
    config = tmp_path / "edit.json"
    config.write_text(json.dumps({"out": str(tmp_path / "edit")}))
    calls = []
    module = ModuleType("neuralcarving.editing")
    module.run = calls.append
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(cli, "publish", lambda source, mode: {"path": str(source)})
    cli.main(["edit", "--config", str(config)])
    assert calls[0].out == tmp_path / "edit"
    assert calls[0].control == "masked"
