import importlib
import sys
from pathlib import Path
import numpy as np
import pytest
from neuralcarving.regression.runner import CandidateOnly, compare_sparse


def test_support_alignment_and_missing_or_duplicate_rejection(tmp_path):
    coords = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    feats = np.array([[.25, -.5], [.75, 1.]], dtype=np.float32)
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    np.savez(a, coords=coords, normal=feats)
    np.savez(b, coords=coords[::-1], normal=feats[::-1])
    assert all(x['exact'] for x in compare_sparse(a,b).values())
    np.savez(b, coords=coords[:1], normal=feats[:1])
    with pytest.raises(AssertionError, match='support'):
        compare_sparse(a,b)
    np.savez(b, coords=np.repeat(coords[:1],2,axis=0), normal=feats)
    with pytest.raises(AssertionError, match='Duplicate'):
        compare_sparse(a,b)
    np.savez(b, coords=coords, normal=feats+1e-4)
    assert not compare_sparse(a,b)['normal']['exact']


def test_original_package_shadow_is_rejected(tmp_path, monkeypatch):
    package=tmp_path/'data_toolkit';package.mkdir()
    (package/'__init__.py').write_text('raise AssertionError("must never execute")')
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    with pytest.raises(ImportError, match='Non-candidate'):
        CandidateOnly().find_spec('data_toolkit')


def test_dtype_and_nonfinite_values_cannot_pass(tmp_path):
    coords=np.array([[0,1,2]],dtype=np.int32)
    a,b=tmp_path/'a.npz',tmp_path/'b.npz'
    values=np.ones((1,32),dtype=np.float32)
    np.savez(a,coords=coords,normal=values)
    np.savez(b,coords=coords,normal=values.astype(np.float64))
    with pytest.raises(AssertionError,match='dtype'):
        compare_sparse(a,b)
    np.savez(b,coords=coords,normal=values*np.nan)
    with pytest.raises(AssertionError,match='Nonfinite'):
        compare_sparse(a,b)


def test_render_repeatability_is_sparse_bounded_and_opt_in():
    from neuralcarving.regression.rendering import compare_image, policy_accepts
    policy = "matched-alpha-repeatability-v1"
    expected = np.zeros((512,512,4), dtype=np.uint8)
    actual = expected.copy()
    actual.reshape(-1,4)[:14,0] = 1
    assert compare_image(actual,expected,policy)['accepted']
    assert not compare_image(actual,expected)['accepted']
    actual[14,0,0] = 1
    assert not compare_image(actual,expected,policy)['accepted']
    actual = expected.copy(); actual[0,0,0] = 2
    assert not compare_image(actual,expected,policy)['accepted']
    actual = expected.copy(); actual[0,0,3] = 1
    assert not compare_image(actual,expected,policy)['accepted']
    rows = {str(i): dict(accepted=True,different_values=6) for i in range(8)}
    assert not policy_accepts(rows,policy)
    rows['0']['different_values'] = 4
    assert policy_accepts(rows,policy)
    with pytest.raises(ValueError): compare_image(expected,expected,'unrelated-fixture')
