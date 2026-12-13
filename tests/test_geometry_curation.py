"""Source-vs-reconstruction chamfer filter for the PartVerse-derived pool.

Plan `_plans/data_toolkit/partverse_chamfer_filter.md`, Phase 1. Written before
the implementation. Tier 1 (CPU, synthetic trimesh fixtures written to tmp_path).

What "done" means:
  - an identical reconstruction scores ratio ~1 and is kept
  - a shattered (one part left) or flattened-to-a-disc reconstruction is rejected
  - the score is invariant to the source's scale and translation (both meshes
    are normalised to a unit cube before scoring)
  - a missing / empty reconstruction is rejected with a reason, never a crash
  - the CLI writes one CSV row per asset with the documented columns and
    deletes nothing
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from neuralcarving.data import geometry as F

N = 20000
THR = dict(threshold_abs=0.01, threshold_ratio=2.0)


def _assembly():
    """A multi-part asset: a table (top + 4 legs) and a sphere on it."""
    parts = [trimesh.creation.box((1.0, 0.6, 0.05)).apply_translation((0, 0, 0.5))]
    for x in (-0.45, 0.45):
        for y in (-0.25, 0.25):
            parts.append(trimesh.creation.box((0.05, 0.05, 0.5))
                         .apply_translation((x, y, 0.25)))
    parts.append(trimesh.creation.icosphere(3, radius=0.15)
                 .apply_translation((0.2, 0.0, 0.68)))
    return parts


def _write(path, meshes):
    scene = trimesh.Scene()
    for i, m in enumerate(meshes):
        scene.add_geometry(m, geom_name=f'p{i}')
    scene.export(path)
    return path


def _pair(tmp_path, sha, src, rec):
    s = _write(tmp_path / f'{sha}_original.glb', src)
    r = _write(tmp_path / f'{sha}_reconstructed.glb', rec) if rec is not None else \
        tmp_path / f'{sha}_reconstructed.glb'
    return s, r


def test_identical_reconstruction_scores_floor_and_is_kept(tmp_path):
    parts = _assembly()
    s, r = _pair(tmp_path, 'same', parts, [p.copy() for p in parts])
    row = F.score_pair(s, r, n_samples=N, **THR)
    assert row['ratio'] == pytest.approx(1.0, abs=0.15)
    assert row['silhouette_iou'] > 0.97
    assert row['verdict'] == 'keep', row
    assert row['n_src_faces'] == row['n_rec_faces'] > 0


def test_shattered_reconstruction_is_rejected(tmp_path):
    parts = _assembly()
    # D11-like: the object is gone, one leg is left
    s, r = _pair(tmp_path, 'shatter', parts, [parts[1].copy()])
    row = F.score_pair(s, r, n_samples=N, **THR)
    assert row['verdict'] == 'reject', row
    assert row['ratio'] > 2.0 and row['chamfer_mean_unit'] > 0.01
    assert 'chamfer' in row['reason']


def test_flattened_to_a_disc_is_rejected(tmp_path):
    parts = _assembly()
    flat = []
    for p in parts:
        q = p.copy()
        q.vertices[:, 2] *= 0.02
        flat.append(q)
    s, r = _pair(tmp_path, 'disc', parts, flat)
    row = F.score_pair(s, r, n_samples=N, **THR)
    assert row['verdict'] == 'reject', row


def test_silhouette_iou_threshold_rejects_and_can_be_disabled():
    # calibration (Phase 2): IoU has the widest legacy margin, so it is a verdict
    # input, not only a reported column
    assert F.verdict(0.001, 1.0, 0.01, 2.5, iou=0.80, threshold_iou=0.9) == \
        ('reject', 'sil_iou<0.9')
    assert F.verdict(0.001, 1.0, 0.01, 2.5, iou=0.80, threshold_iou=-1) == ('keep', '')
    assert F.verdict(0.001, 1.0, 0.01, 2.5, iou=0.95, threshold_iou=0.9) == ('keep', '')
    v, why = F.verdict(0.05, 9.0, 0.01, 2.5, iou=0.5, threshold_iou=0.9)
    assert v == 'reject' and why.split(';') == ['chamfer_abs>0.01', 'chamfer_ratio>2.5',
                                                'sil_iou<0.9']


def test_flattened_disc_is_rejected_by_iou_alone(tmp_path):
    parts = _assembly()
    flat = []
    for p in parts:
        q = p.copy()
        q.vertices[:, 2] *= 0.02
        flat.append(q)
    s, r = _pair(tmp_path, 'disc_iou', parts, flat)
    row = F.score_pair(s, r, n_samples=N, threshold_abs=-1, threshold_ratio=-1,
                       threshold_iou=0.9)
    assert row['verdict'] == 'reject' and row['reason'] == 'sil_iou<0.9', row


def test_score_is_invariant_to_source_scale_and_translation(tmp_path):
    parts = _assembly()
    rec = [p.copy() for p in parts[:-1]]           # lose the sphere: a real, mid score
    s1, r1 = _pair(tmp_path, 'a', parts, rec)
    moved = [p.copy().apply_scale(7.0).apply_translation((3.0, -11.0, 5.0)) for p in parts]
    s2 = _write(tmp_path / 'b_original.glb', moved)
    a = F.score_pair(s1, r1, n_samples=N, **THR)
    b = F.score_pair(s2, r1, n_samples=N, **THR)
    for k in ('chamfer_mean_unit', 'chamfer_p95_unit', 'self_floor', 'ratio'):
        assert b[k] == pytest.approx(a[k], rel=0.05), k
    assert b['silhouette_iou'] == pytest.approx(a['silhouette_iou'], abs=0.01)


def test_missing_reconstruction_is_rejected_with_reason(tmp_path):
    s, r = _pair(tmp_path, 'missing', _assembly(), None)
    row = F.score_pair(s, r, n_samples=N, **THR)
    assert row['verdict'] == 'reject'
    assert row['reason'] == 'missing_rec'
    assert np.isnan(row['chamfer_mean_unit'])


def test_empty_reconstruction_is_rejected_with_reason(tmp_path):
    # trimesh refuses to export a scene with no geometry, so "empty" is covered
    # by the two shapes a failed to_glb actually leaves: a truncated (0-byte)
    # file and a mesh whose triangles have no area.
    s = _write(tmp_path / 'empty_original.glb', _assembly())
    r0 = tmp_path / 'trunc_reconstructed.glb'
    r0.write_bytes(b'')
    row = F.score_pair(s, r0, n_samples=N, **THR)
    assert row['verdict'] == 'reject' and row['reason'].startswith('unreadable_rec'), row

    flat = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
                           faces=[[0, 1, 2]], process=False)
    r1 = _write(tmp_path / 'zero_reconstructed.glb', [flat])
    row = F.score_pair(s, r1, n_samples=N, **THR)
    assert row['verdict'] == 'reject' and row['reason'] in ('empty_rec', 'zero_area'), row


def test_missing_source_is_rejected_with_reason(tmp_path):
    parts = _assembly()
    r = _write(tmp_path / 'nosrc_reconstructed.glb', parts)
    row = F.score_pair(tmp_path / 'nosrc_original.glb', r, n_samples=N, **THR)
    assert row['verdict'] == 'reject' and row['reason'] == 'missing_src'


def test_cli_glb_dir_writes_one_row_per_asset_and_deletes_nothing(tmp_path):
    parts = _assembly()
    _pair(tmp_path, 'aaa', parts, [p.copy() for p in parts])
    _pair(tmp_path, 'bbb', parts, [parts[1].copy()])
    _pair(tmp_path, 'ccc', parts, None)
    before = sorted(p.name for p in tmp_path.iterdir())
    out = tmp_path / 'out' / 'scores.csv'
    rc = F.main(['--glb_dir', str(tmp_path), '--out_csv', str(out),
                 '--n_samples', str(N), '--threshold_abs', '0.01',
                 '--threshold_ratio', '2.0'])
    assert rc == 0
    rows = {r['sha']: r for r in csv.DictReader(open(out))}
    assert set(rows) == {'aaa', 'bbb', 'ccc'}
    for col in F.COLUMNS:
        assert col in rows['aaa']
    assert [rows[k]['verdict'] for k in ('aaa', 'bbb', 'ccc')] == ['keep', 'reject', 'reject']
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != 'out') == before


def test_cli_pairs_csv(tmp_path):
    parts = _assembly()
    s, r = _pair(tmp_path, 'x', parts, [p.copy() for p in parts])
    pc = tmp_path / 'pairs.csv'
    pc.write_text(f'sha,src_glb,rec_glb\nx,{s},{r}\n')
    out = tmp_path / 'scores.csv'
    assert F.main(['--pairs_csv', str(pc), '--out_csv', str(out), '--n_samples', str(N),
                   '--threshold_abs', '0.01', '--threshold_ratio', '2.0']) == 0
    (row,) = list(csv.DictReader(open(out)))
    assert row['sha'] == 'x' and row['verdict'] == 'keep'


# --- keep-list override (user decision 2026-09-15: keep 9d11992da5bc) ------------------
# A geometry reject the user has looked at and accepted is kept, with the scores and the
# original reason preserved. A failed reconstruction cannot be kept: there is no mesh.

SHA_9D11 = '9d11992da5bc4c5a935dcf84429302b51802ac501b7276002266e773db71979e'


def test_keep_list_overrides_a_geometry_reject_and_preserves_the_reason(tmp_path):
    parts = _assembly()
    s, r = _pair(tmp_path, 'shatter', parts, [parts[1].copy()])
    plain = F.score_pair(s, r, n_samples=N, **THR)
    kept = F.score_pair(s, r, n_samples=N, keep_shas={'shatter'}, **THR)
    assert plain['verdict'] == 'reject'
    assert kept['verdict'] == 'keep', kept
    assert kept['reason'] == f"keep_override({plain['reason']})"
    assert kept['chamfer_mean_unit'] == pytest.approx(plain['chamfer_mean_unit'])


def test_keep_list_does_not_rescue_a_failed_reconstruction(tmp_path):
    s, r = _pair(tmp_path, 'missing', _assembly(), None)
    row = F.score_pair(s, r, n_samples=N, keep_shas={'missing'}, **THR)
    assert row['verdict'] == 'reject' and row['reason'] == 'missing_rec', row


def test_keep_list_file_skips_comments_and_blank_lines(tmp_path):
    p = tmp_path / 'keep.txt'
    p.write_text('# header\n\naaa  # trailing note\n  bbb\n')
    assert F.load_keep_shas(p) == {'aaa', 'bbb'}
    assert F.load_keep_shas('') == set()




def test_cli_keep_shas_keeps_the_listed_reject_only(tmp_path):
    parts = _assembly()
    _pair(tmp_path, 'bbb', parts, [parts[1].copy()])
    _pair(tmp_path, 'ddd', parts, [parts[1].copy()])
    keep = tmp_path / 'keep.txt'
    keep.write_text('bbb\n')
    out = tmp_path / 'out' / 'scores.csv'
    assert F.main(['--glb_dir', str(tmp_path), '--out_csv', str(out), '--n_samples', str(N),
                   '--threshold_abs', '0.01', '--threshold_ratio', '2.0',
                   '--keep_shas', str(keep)]) == 0
    rows = {r['sha']: r for r in csv.DictReader(open(out))}
    assert rows['bbb']['verdict'] == 'keep' and rows['bbb']['reason'].startswith('keep_override(')
    assert rows['ddd']['verdict'] == 'reject'
