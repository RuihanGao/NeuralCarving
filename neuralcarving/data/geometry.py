#!/usr/bin/env python3
"""partverse_chamfer_filter — flag assets whose o-voxel reconstruction is broken.

User goal (2026-09-15): upstream TRELLIS.2's `to_glb` can introduce broken
geometry; filter PartVerse-derived assets by the chamfer distance between the
original GLB and the GLB reconstructed from o-voxels, both normalised to a unit
cube. Plan: `_plans/data_toolkit/partverse_chamfer_filter.md`.

Per asset, both meshes are loaded with every primitive under its node transform
(`ws1_geom_triage.load_scene_mesh`), each normalised independently to the unit
cube (`normalize_unit_box`, uniform on the longest axis), and scored with the
shared metrics:

  chamfer_mean_unit  symmetric chamfer, mean of the two one-sided means (unit cube)
  chamfer_p95_unit   max of the two one-sided 95th percentiles
  self_floor         source against an independent draw of itself; the sampling
                     noise level (grows with sample spacing, so the absolute
                     chamfer is not comparable across tessellations on its own)
  ratio              chamfer_mean_unit / self_floor (~1 when indistinguishable)
  silhouette_iou     3-axis orthographic silhouette IoU in a shared frame

Verdict: `reject` when chamfer_mean_unit > --threshold_abs OR ratio >
--threshold_ratio OR silhouette_iou < --threshold_iou (each can be disabled with
a negative value), or when a file is missing / unreadable / empty. A sha on the keep
list (--keep_shas, default `partverse_chamfer_keep.txt`: rejects the user has looked at
and accepted) turns a geometry reject into verdict `keep`, reason
`keep_override(<reason>)`; a failed reconstruction stays rejected. Independent
unit-cube normalisation amplifies a lost protruding part (it shrinks the recon's
box, so the rest is rescaled): the filter is deliberately sensitive to that. Chamfer does not see face winding
(D2/D4): this is a tripwire for gross failure (D11 destroyed, D5 shattered),
not a quality curator.

NOTHING IS DELETED OR MOVED. Output is a CSV of verdicts; acting on it is a
separate, confirmed step.

    python tools/recon/partverse_chamfer_filter.py --glb_dir <dir with
        {sha}_original.glb + {sha}_reconstructed.glb> --out_csv scores.csv
    python tools/recon/partverse_chamfer_filter.py --pairs_csv pairs.csv \
        --out_csv scores.csv          # columns sha,src_glb,rec_glb

CPU only (~1 s/asset at 50k samples).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from neuralcarving.data import geometry_metrics as T
from neuralcarving.data.curation import verdict

# Calibrated 2026-09-15 on the 28-asset WS1 probe set, both recon arms
# (logs/2026-09-15/partverse_chamfer_filter/threshold_table.md).
DEFAULT_THRESHOLD_ABS = 0.010
DEFAULT_THRESHOLD_RATIO = 2.5
DEFAULT_THRESHOLD_IOU = 0.90
DEFAULT_N_SAMPLES = 50000
SIL_SAMPLES = 200000
DEFAULT_KEEP_SHAS = ""

COLUMNS = ['sha', 'n_src_faces', 'n_rec_faces', 'chamfer_mean_unit',
           'chamfer_p95_unit', 'self_floor', 'ratio', 'silhouette_iou',
           'verdict', 'reason', 'seconds', 'src_glb', 'rec_glb']


def _row(sha, src, rec, **kw):
    nan = float('nan')
    r = dict(sha=sha, n_src_faces=0, n_rec_faces=0, chamfer_mean_unit=nan,
             chamfer_p95_unit=nan, self_floor=nan, ratio=nan,
             silhouette_iou=nan, verdict='reject', reason='', seconds=0.0,
             src_glb=str(src), rec_glb=str(rec))
    r.update(kw)
    return r


def _load(path, tag):
    """(v, f, reason) — reason is '' when the mesh is usable."""
    if not Path(path).is_file():
        return None, None, f'missing_{tag}'
    try:
        v, f = T.load_scene_mesh(str(path))
    except Exception as e:  # noqa: BLE001 — a bad GLB is a verdict, not a crash
        return None, None, f'unreadable_{tag}:{type(e).__name__}'
    if len(f) == 0 or len(v) == 0:
        return v, f, f'empty_{tag}'
    return v, f, ''


def load_keep_shas(path):
    """Set of shas from a keep-list file ('#' comments, blank lines skipped). '' -> empty."""
    if not path:
        return set()
    return {ln.split('#', 1)[0].strip() for ln in open(path)} - {''}




def score_pair(src_glb, rec_glb, sha=None, n_samples=DEFAULT_N_SAMPLES, seed=0,
               threshold_abs=DEFAULT_THRESHOLD_ABS,
               threshold_ratio=DEFAULT_THRESHOLD_RATIO,
               threshold_iou=DEFAULT_THRESHOLD_IOU, keep_shas=()):
    t0 = time.time()
    sha = sha or Path(src_glb).name.split('_')[0]
    sv, sf, why = _load(src_glb, 'src')
    if why:
        return _row(sha, src_glb, rec_glb, reason=why, seconds=time.time() - t0)
    rv, rf, why = _load(rec_glb, 'rec')
    if why:
        return _row(sha, src_glb, rec_glb, n_src_faces=len(sf), reason=why,
                    n_rec_faces=0 if rf is None else len(rf),
                    seconds=time.time() - t0)
    sv, rv = T.normalize_unit_box(sv), T.normalize_unit_box(rv)
    c = T.chamfer(sv, sf, rv, rf, n=n_samples, seed=seed)
    if not math.isfinite(c['chamfer_mean']):   # zero-area mesh: no samples
        return _row(sha, src_glb, rec_glb, n_src_faces=len(sf), n_rec_faces=len(rf),
                    reason='zero_area', seconds=time.time() - t0)
    sil = T.silhouette_iou(sv, sf, rv, rf, n_samples=SIL_SAMPLES, seed=seed)
    v, why = verdict(c['chamfer_mean'], c['chamfer_ratio'], threshold_abs, threshold_ratio,
                     iou=sil['iou'], threshold_iou=threshold_iou)
    if v == 'reject' and sha in keep_shas:
        v, why = 'keep', f'keep_override({why})'
    return _row(sha, src_glb, rec_glb, n_src_faces=len(sf), n_rec_faces=len(rf),
                chamfer_mean_unit=c['chamfer_mean'], chamfer_p95_unit=c['chamfer_p95'],
                self_floor=c['chamfer_self_floor'], ratio=c['chamfer_ratio'],
                silhouette_iou=sil['iou'], verdict=v, reason=why,
                seconds=time.time() - t0)


def pairs_from_glb_dir(glb_dir, rec_dir=None, src_suffix='_original.glb',
                       rec_suffix='_reconstructed.glb'):
    """Every `{sha}{src_suffix}` in glb_dir, paired with `{sha}{rec_suffix}` in
    rec_dir (default glb_dir). A missing recon is kept as a pair (-> reject)."""
    glb_dir = Path(glb_dir)
    rec_dir = Path(rec_dir) if rec_dir else glb_dir
    return [(p.name[:-len(src_suffix)], p, rec_dir / (p.name[:-len(src_suffix)] + rec_suffix))
            for p in sorted(glb_dir.glob(f'*{src_suffix}'))]


def pairs_from_csv(path):
    return [(r['sha'], Path(r['src_glb']), Path(r['rec_glb']))
            for r in csv.DictReader(open(path))]


def _score_star(a):
    sha, s, r, kw = a
    return score_pair(s, r, sha=sha, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--pairs_csv', help='CSV with columns sha,src_glb,rec_glb')
    src.add_argument('--glb_dir', help='dir of {sha}_original.glb (+ recon unless --rec_dir)')
    ap.add_argument('--rec_dir', help='dir of {sha}_reconstructed.glb (default --glb_dir)')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--n_samples', type=int, default=DEFAULT_N_SAMPLES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threshold_abs', type=float, default=DEFAULT_THRESHOLD_ABS,
                    help='reject if unit-cube chamfer_mean exceeds this (<0 disables)')
    ap.add_argument('--threshold_ratio', type=float, default=DEFAULT_THRESHOLD_RATIO,
                    help='reject if chamfer_mean / self_floor exceeds this (<0 disables)')
    ap.add_argument('--threshold_iou', type=float, default=DEFAULT_THRESHOLD_IOU,
                    help='reject if 3-axis silhouette IoU is below this (<0 disables)')
    ap.add_argument('--keep_shas', default=str(DEFAULT_KEEP_SHAS),
                    help="keep-list file of accepted geometry rejects ('' disables)")
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--shard', default='0/1', help='i/n: score every n-th pair starting at i')
    args = ap.parse_args(argv)

    pairs = pairs_from_csv(args.pairs_csv) if args.pairs_csv else \
        pairs_from_glb_dir(args.glb_dir, args.rec_dir)
    i, n = (int(x) for x in args.shard.split('/'))
    pairs = pairs[i::n]
    kw = dict(n_samples=args.n_samples, seed=args.seed,
              threshold_abs=args.threshold_abs, threshold_ratio=args.threshold_ratio,
              threshold_iou=args.threshold_iou,
              keep_shas=frozenset(load_keep_shas(args.keep_shas)))
    print(f"keep list: {len(kw['keep_shas'])} sha(s) from {args.keep_shas or '(disabled)'}")
    jobs = [(sha, s, r, kw) for sha, s, r in pairs]

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {'keep': 0, 'reject': 0, 'override': 0}
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        it = map(_score_star, jobs) if args.workers <= 1 else \
            ProcessPoolExecutor(args.workers).map(_score_star, jobs, chunksize=4)
        for row in it:
            w.writerow(row)
            fh.flush()
            counts[row['verdict']] += 1
            counts['override'] += row['reason'].startswith('keep_override')
            print(f"{row['sha'][:12]} {row['verdict']:6s} abs {row['chamfer_mean_unit']:.5f} "
                  f"ratio {row['ratio']:.2f} iou {row['silhouette_iou']:.3f} "
                  f"{row['reason']} ({row['seconds']:.1f}s)", flush=True)
    print(f'wrote {out}: {counts["keep"]} keep ({counts["override"]} by keep list), '
          f'{counts["reject"]} reject '
          f'(abs>{args.threshold_abs:g} or ratio>{args.threshold_ratio:g}); nothing deleted')
    return 0


if __name__ == '__main__':
    sys.exit(main())
