"""Plan provenance and independent replay must fail closed."""
import copy
import json
import sys
from types import ModuleType
import pytest
from tools.train import normal_encoder_plan as m
from tools.train.prepare_method_d_synthetic import sha


def fixture(root, monkeypatch):
    (root/'selected_normal_vae.json').write_text('{"encoder":"approved"}')
    (root/'manifest.json').write_text('{"schema":"normal-dit-combined-input-v1"}')
    runtime={'device':'H100','native_python':{'kernel.py':'original'}}
    cache={'H100':{'kernel':{'shape':{'SPLITK':2}}}}
    monkeypatch.setattr(m,'runtime_identity',lambda:copy.deepcopy(runtime))
    monkeypatch.setattr(m,'current_cache',lambda:copy.deepcopy(cache))
    asset={'uid':'asset','synthetic_sha':'assignment'}
    relative=m.capture(root,asset)
    receipt={'outputs':{relative:sha(root/relative)}}
    return asset,receipt,runtime,cache,root/relative


def test_plan_owns_copy_and_detects_retuning(tmp_path,monkeypatch):
    asset,receipt,runtime,cache,path=fixture(tmp_path,monkeypatch)
    plan=m.verify(tmp_path,asset,receipt,runtime)
    m.assert_unchanged(plan)
    cache['H100']['kernel']['shape']['SPLITK']=4
    assert json.loads(path.read_text())['cache']['H100']['kernel']['shape']['SPLITK']==2
    with pytest.raises(ValueError,match='retuned'):m.assert_unchanged(plan)


@pytest.mark.parametrize('change',['bytes','assignment','selection','runtime','missing','unreceipted'])
def test_foreign_plan_cannot_validate(tmp_path,monkeypatch,change):
    asset,receipt,runtime,cache,path=fixture(tmp_path,monkeypatch)
    if change=='bytes':path.write_text(path.read_text()+' ')
    if change=='assignment':asset['synthetic_sha']='foreign'
    if change=='selection':(tmp_path/'selected_normal_vae.json').write_text('{}')
    if change=='runtime':runtime['native_python']['kernel.py']='changed'
    if change=='missing':path.unlink()
    if change=='unreceipted':receipt['outputs']={}
    with pytest.raises((ValueError,FileNotFoundError)):m.verify(tmp_path,asset,receipt,runtime)


def test_legacy_manifest_does_not_require_plan(tmp_path):
    (tmp_path/'manifest.json').write_text('{"assets":[]}')
    assert not m.required(tmp_path)


def test_native_loader_cannot_mutate_expected_plan(tmp_path,monkeypatch):
    asset,receipt,runtime,cache,path=fixture(tmp_path,monkeypatch)
    native=ModuleType('flex_gemm.utils.autotuner')
    loaded={}
    def loader(value):loaded['value']=value  # Actual native loader aliases dictionaries.
    native.load_autotune_cache=loader
    monkeypatch.setitem(sys.modules,'flex_gemm.utils.autotuner',native)
    monkeypatch.setattr(m,'current_cache',lambda:copy.deepcopy(loaded.get('value',cache)))
    plan=m.replay(tmp_path,asset,receipt)
    loaded['value']['H100']['kernel']['new-shape']={'SPLITK':4}
    assert 'new-shape' not in plan['cache']['H100']['kernel']
    with pytest.raises(ValueError,match='retuned'):m.assert_unchanged(plan)
