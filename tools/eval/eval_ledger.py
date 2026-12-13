#!/usr/bin/env python3
"""
eval_ledger.py — the campaign's resume state: files nobody else writes.

    from eval_ledger import Ledger
    L = Ledger()                                  # logs/eval_campaign/ledger/
    for row in L.chunk(task_id=3, chunk=5):       # registry rows 15..19
        if L.has_marker(row["uid"], "gen_D"): continue
        ...
        L.record_run(row["uid"], "D", status="ok", wall_s=312.4, glb=path)
        L.mark(row["uid"], "gen_D")               # AFTER the artifact, never before

The constraint that dictates the whole shape
--------------------------------------------
Up to ~16 array tasks write concurrently on Lustre, and **any of them can be
SIGKILLed by walltime at any instant.** Therefore: no shared mutable file, no
locking, no append-to-a-common-CSV. Every writer owns its path — one JSON per
(asset, method), one CSV per asset, one ``.npy`` per (asset, method, modality).
Concurrency safety is then structural, not enforced, which is the only kind that
survives a scheduler.

Four mechanisms against the walltime cutoff, because one is not enough
---------------------------------------------------------------------
1. **Markers written after the artifact.** :meth:`mark` refuses to run before the
   thing it attests to exists — see its docstring. A GLB written but unmarked is
   simply redone (the safe direction); a marker written before its GLB would make
   a later run skip work that was never finished, which is the unsafe one.
2. **A remaining-time guard.** :meth:`time_for` compares
   ``$SLURM_JOB_END_TIME - now`` against the *measured* p90 wall-clock for that
   method (read back out of this ledger) and says no if the work will not fit —
   so the task exits 0 cleanly instead of being killed mid-bake, leaving a
   half-written GLB that a later run would happily treat as complete.
3. ``--requeue`` + ``--open-mode=append`` in the sbatch templates.
4. **Atomic writes** — every write goes to ``<file>.tmp`` then ``os.replace``.
   On Lustre a truncated CSV is otherwise indistinguishable from a short one.

Set-level metrics and the embedding cache
-----------------------------------------
``clip_fid`` and ``cmmd`` are distribution distances over the *pooled* render
set — there is no per-asset value to compute when an asset finishes. Caching the
CLIP embeddings per (asset, method, modality) is what makes them incremental
anyway: after each chunk, aggregation reads ``.npy`` files and recomputes the
set-level numbers over everything that has landed, in seconds of CPU, with no
re-render and no re-encode.

⚠ **One caveat the plan's design did not anticipate, surfaced 2026-08-03.** The
embedding cache is ViT-L/14 (``eval.metrics.embed_images``), which serves
``clip_i`` and ``cmmd`` exactly. ``clip_fid`` as currently implemented does
**not** share it: ``eval/metrics/clip_fid.py`` delegates to ``clean-fid`` with
``model_name="clip_vit_b_32"``, a different backbone, and clean-fid reads images
from directories rather than taking embeddings. So "one encode pass serves three
metrics" holds for two of the three. Set-level shards therefore record which
``backbone`` produced each value (:meth:`record_set_level`), and the choice of
what ``clip_fid`` should mean for this campaign is left explicit rather than
decided by whichever code path ran — see the Phase 0 report.
"""
from __future__ import annotations

import csv
import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

DEFAULT_LEDGER = REPO_ROOT / "logs" / "eval_campaign" / "ledger"
DEFAULT_REGISTRY = REPO_ROOT / "logs" / "eval_campaign" / "registry.csv"

#: Assets dropped from the eval set permanently, uid → why.
#:
#: This is ON BY DEFAULT, unlike ``pool_exclude``. The distinction is deliberate:
#: a pool exclusion is a property of one *round* (which subset am I running now),
#: while an entry here is a property of the *set* (this asset should never have
#: been in it). A property of the set must not depend on a flag someone can forget
#: to type on the fourth of five stages.
#:
#: Like ``pool_exclude`` it is a **predicate, not a deletion**: the row stays in
#: registry.csv, :meth:`Ledger.registry` still returns it, and every survivor keeps
#: its original ``idx``. That is what makes it reversible (delete the entry) and
#: what keeps ``idx 38`` in the Phase-2.6 report pointing at the asset it pointed
#: at when the report was written. Do NOT instead delete the row: renumbering 161
#: assets to remove one silently invalidates every marker, sheet and doc reference
#: keyed on idx.
#: The 12 material/mesh combinations the `synthetic_kangle` pool renders, each
#: built twice — once on the plain sample mesh (`samples_<stem>`) and once on the
#: bunny (`samples_bunny_<stem>`) — giving the 24 v1 rows at registry idx 176-199.
_KANGLE_STEMS = (
    "s01_rock030_grass001", "s02_rock035_moss001", "s03_rock051_snow006",
    "s04_rock058_grass005", "s05_rock060_ground068", "s06_gravel022_grass004",
    "s07_gravel040_moss002", "s08_bark012_moss001", "s09_bark014_snow010a",
    "s10_paving070_grass001", "s11_bricks066_ground054", "s12_rocks023_grass004",
)

#: v1's uids, generated rather than transcribed so the list cannot drift by a typo.
#: v2's uids are the same stems under a `v2_samples[_bunny]_` prefix, so exclusion
#: by string equality separates the generations cleanly.
KANGLE_V1_EXCLUDED: tuple[str, ...] = tuple(
    f"samples_bunny_{s}" for s in _KANGLE_STEMS
) + tuple(f"samples_{s}" for s in _KANGLE_STEMS)

_KANGLE_V1_REASON = (
    "synthetic_kangle v1 (idx 176-199), replaced by synthetic_kangle_v2 "
    "(idx 200-223) on 2026-08-10 after the v2 set passed 24/24 spec and visual "
    "inspection; v1's per-material normal maps were the broken generation"
)

EXCLUDED_UIDS: dict[str, str] = {
    # Phase 2.6b, 2026-08-04. A manhole-cover decal: 4 verts, 2 triangles, local
    # extents [2,2,0] — no thickness, so not a 3D asset at all. HY3D-Paint died on
    # it (empty visible_mask → .max() on a 0-element tensor in MeshRender.back_project)
    # while D textured it fine, which is a real difference between the methods but
    # not one this eval set is trying to measure. It reached the set because every
    # filter criterion was about texture quality or poly budget and none asked
    # whether the mesh had volume; the visual triage gate passed it because it
    # *looks* like a detailed manhole cover — all the relief is in the normal map.
    # The filter gap is closed by criterion F in
    # tools/experiments/eval_set/pool_filter_config.json.
    "2a9505f4992d4133ab510a49d9bf7dec":
        "zero-thickness billboard (4 verts, 2 tris, extents [2,2,0]); "
        "min_extent_frac 1.6e-7 — fails criterion F, added after this was found",
    # Phase 3.7f, 2026-08-10. The synthetic_kangle v1 → v2 swap. v1 was previously
    # dropped per-round with `--pool-exclude synthetic_kangle` (the "176-asset
    # subset"); making it always-on is what turns that convention into a property of
    # the set, so no stage can re-admit v1 by omitting a flag. The already-published
    # 176-asset metrics tables are unaffected: they excluded the same 24 assets.
    **{uid: _KANGLE_V1_REASON for uid in KANGLE_V1_EXCLUDED},
}

#: Schema of ``per_image/<uid>.csv`` — same long format as compute_metrics.py /
#: score_textured_assets.py, so eval/scripts/aggregate.py stays usable on it.
PER_IMAGE_COLUMNS = ["uid", "method", "view", "modality", "metric", "value", "reason"]

#: Schema of ``runs/<uid>/<method>.json``.
RUN_FIELDS = ["uid", "method", "status", "glb_sha256", "glb_path", "wall_s",
              "jobid", "array_task", "host", "timestamp", "failure_reason"]

#: Terminal statuses. The distinction between the last three is the whole point
#: of the `coverage` sheet: "not attempted", "attempted and broke", and
#: "attempted and the method itself declined" are three different facts, and a
#: blank cell that means all three is how a table lies by omission.
STATUS_OK = "ok"               # artifact exists and passed inspection
STATUS_FAILED = "failed"       # attempted, errored — failure_reason set
STATUS_REFUSED = "refused"     # method declined by its own gate (e.g. DSINE
                               #   median_deg > 30) — a *method result*, not a bug
STATUS_SKIPPED = "skipped"     # deliberately not attempted (time guard, prio)
STATUSES = (STATUS_OK, STATUS_FAILED, STATUS_REFUSED, STATUS_SKIPPED)


class LedgerError(RuntimeError):
    """Raised when a shard is malformed. Always names the offending file.

    The aggregator must refuse a malformed shard rather than skip it: a table
    that is quietly short a few assets reads exactly like a complete one.
    """


# ─── atomic primitives ───────────────────────────────────────────────────────
def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def atomic_write_csv(path: Path, columns: list[str], rows: Iterable[dict]) -> int:
    import io

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    n = 0
    for r in rows:
        w.writerow(r)
        n += 1
    atomic_write_text(path, buf.getvalue())
    return n


def atomic_write_npy(path: Path, arr) -> None:
    import io

    import numpy as np

    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr))
    atomic_write_bytes(path, buf.getvalue())


# ─── the ledger ──────────────────────────────────────────────────────────────
class Ledger:
    def __init__(self, root: Path | str = DEFAULT_LEDGER,
                 registry: Path | str | None = None,
                 pool_exclude: Iterable[str] | None = None,
                 uid_exclude: Iterable[str] | None = None):
        self.root = Path(root)
        self._registry_arg = Path(registry) if registry else None
        self._registry_cache: Optional[list[dict]] = None
        #: Pools dropped from the *work list* for ONE round. A filter, never a
        #: deletion: :meth:`registry` still returns every row and each surviving row
        #: keeps its original ``idx``, so the exclusion is undone by dropping the
        #: flag, not by rebuilding anything. `synthetic_kangle` was passed here up
        #: to 2026-08-10 and is now an always-on entry in :data:`EXCLUDED_UIDS`
        #: instead — see :data:`KANGLE_V1_EXCLUDED`.
        self.pool_exclude: tuple[str, ...] = tuple(pool_exclude or ())
        #: Individual assets dropped from the work list. Defaults to
        #: :data:`EXCLUDED_UIDS` (224 → 199: 24 kangle v1 rows superseded by v2,
        #: plus the degenerate billboard); pass a value to add more for one run.
        #: ``uid_exclude=[]`` is *not* a way to switch the defaults back on — an
        #: empty iterable means "no extras", the defaults always apply.
        self.uid_exclude: tuple[str, ...] = tuple(uid_exclude or ())

    # ── paths (one writer per path, by construction) ──
    @property
    def registry_path(self) -> Path:
        if self._registry_arg:
            return self._registry_arg
        local = self.root / "registry.csv"
        return local if local.exists() else DEFAULT_REGISTRY

    def run_json(self, uid: str, method: str) -> Path:
        return self.root / "runs" / uid / f"{method}.json"

    def per_image_csv(self, uid: str) -> Path:
        return self.root / "per_image" / f"{uid}.csv"

    def embedding_npy(self, uid: str, method: str, modality: str) -> Path:
        return self.root / "embeddings" / uid / f"{method}__{modality}.npy"

    def set_level_json(self, method: str, modality: str) -> Path:
        return self.root / "set_level" / f"{method}__{modality}.json"

    def marker(self, uid: str, name: str) -> Path:
        return self.root / "markers" / uid / f".done_{name}"

    @property
    def agg_dir(self) -> Path:
        return self.root / "agg"

    # ── registry / work assignment ──
    def registry(self) -> list[dict]:
        if self._registry_cache is None:
            p = self.registry_path
            if not p.exists():
                raise LedgerError(f"registry not found: {p} — run "
                                  "tools/eval/build_eval_registry.py first")
            with open(p, newline="") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                raise LedgerError(f"registry is empty: {p}")
            for i, r in enumerate(rows):
                if int(r["idx"]) != i:
                    raise LedgerError(
                        f"{p}: idx column is not 0..N-1 in order (row {i} has "
                        f"idx={r['idx']}). The array→asset mapping must be stable "
                        "across resubmissions; do not reorder the registry.")
            self._registry_cache = rows
        return self._registry_cache

    def work_rows(self) -> list[dict]:
        """The registry rows this round actually runs, after both exclusions.

        Everything that assigns or counts work goes through here — :meth:`chunk`,
        :meth:`n_tasks`, :meth:`uids` — so a filter cannot be honoured by one
        stage and ignored by another.

        A pool name or an explicitly-passed uid that matches nothing is a **hard
        error**. The failure it prevents is silent and expensive: a typo'd
        ``--pool-exclude synthetic_kangel`` would exclude zero assets and run the
        whole registry where a subset was asked for, and an over-spend looks exactly
        like a successful run in every log. :data:`EXCLUDED_UIDS` is exempt from that check — it describes the
        campaign registry, but this class also runs against test and future
        registries where a default entry legitimately matches nothing.
        """
        rows = self.registry()
        if self.pool_exclude:
            present = {r["pool"] for r in rows}
            unknown = [p for p in self.pool_exclude if p not in present]
            if unknown:
                raise LedgerError(
                    f"--pool-exclude names pool(s) {unknown} that do not appear in "
                    f"{self.registry_path}; known pools: {sorted(present)}. Refusing "
                    "rather than excluding nothing — a typo here silently runs the "
                    "whole registry.")
        if self.uid_exclude:
            present_uids = {r["uid"] for r in rows}
            unknown = [u for u in self.uid_exclude if u not in present_uids]
            if unknown:
                raise LedgerError(
                    f"--uid-exclude names uid(s) {unknown} that do not appear in "
                    f"{self.registry_path}. Refusing rather than excluding nothing "
                    "— a typo here silently runs more assets than were asked for.")
        drop_pools = set(self.pool_exclude)
        drop_uids = set(self.uid_exclude) | set(EXCLUDED_UIDS)
        return [r for r in rows
                if r["pool"] not in drop_pools and r["uid"] not in drop_uids]

    def uids(self) -> list[str]:
        return [r["uid"] for r in self.work_rows()]

    def chunk(self, task_id: int, chunk: int = 5) -> list[dict]:
        """Work rows for array task ``task_id`` at ``CHUNK`` rows per task.

        Returns ``[]`` for a task index past the end — an array range wider than
        the work list should be a no-op exit 0, not a crash, so ``--array=0-39``
        stays correct as the tail is reached.
        """
        rows = self.work_rows()
        start = task_id * chunk
        return rows[start:start + chunk] if start < len(rows) else []

    def n_tasks(self, chunk: int = 5) -> int:
        return (len(self.work_rows()) + chunk - 1) // chunk

    # ── markers ──
    def has_marker(self, uid: str, name: str) -> bool:
        return self.marker(uid, name).exists()

    def mark(self, uid: str, name: str, artifact: Path | None = None) -> None:
        """Write a completion marker — **after** the artifact it attests to.

        ``artifact`` is checked when given, and that check is the point: a marker
        is a promise to a *future* run that it can skip this work, so writing one
        for an artifact that does not exist converts "redo it" (safe) into
        "silently missing forever" (not).
        """
        if artifact is not None:
            a = Path(artifact)
            if not a.exists():
                raise LedgerError(
                    f"refusing to mark {uid}/{name}: artifact does not exist "
                    f"({a}). Markers go after the artifact, never before.")
            if a.is_file() and a.stat().st_size == 0:
                raise LedgerError(
                    f"refusing to mark {uid}/{name}: artifact is 0 bytes ({a}) "
                    "— a partial write, not a result.")
        m = self.marker(uid, name)
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} "
                     f"{os.environ.get('SLURM_JOB_ID', '-')} {socket.gethostname()}\n")

    def unmark(self, uid: str, name: str) -> None:
        self.marker(uid, name).unlink(missing_ok=True)

    # ── runs ──
    def record_run(self, uid: str, method: str, *, status: str,
                   wall_s: float | None = None, glb: Path | str | None = None,
                   glb_sha256: str | None = None,
                   failure_reason: str | None = None,
                   extra: dict[str, Any] | None = None) -> Path:
        """Write ``runs/<uid>/<method>.json`` — the forensic trail per cell.

        ``extra`` merges stage-specific facts into the record (S1 writes the
        subprocess rc and whether this asset's wall clock carries the chunk's
        model load). It may not overwrite a field in :data:`RUN_FIELDS`: the
        forensic columns have one writer each, and a stage quietly redefining
        ``status`` would make every reader of the trail wrong.
        """
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        if status == STATUS_OK and glb is None:
            raise ValueError("status='ok' requires the artifact path")
        if status in (STATUS_FAILED, STATUS_REFUSED) and not failure_reason:
            raise ValueError(f"status={status!r} requires a failure_reason — an "
                             "unexplained ✗ in `coverage` is the thing this "
                             "ledger exists to prevent")
        rec = {
            "uid": uid, "method": method, "status": status,
            "glb_path": str(glb) if glb else None,
            "glb_sha256": glb_sha256,
            "wall_s": round(float(wall_s), 2) if wall_s is not None else None,
            "jobid": os.environ.get("SLURM_JOB_ID"),
            "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "host": socket.gethostname(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "failure_reason": failure_reason,
        }
        if extra:
            clash = sorted(set(extra) & set(RUN_FIELDS))
            if clash:
                raise ValueError(
                    f"extra may not overwrite the run shard's own field(s) {clash}")
            rec.update(extra)
        p = self.run_json(uid, method)
        atomic_write_json(p, rec)
        return p

    def read_run(self, uid: str, method: str) -> Optional[dict]:
        p = self.run_json(uid, method)
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise LedgerError(f"malformed run shard {p}: {e}") from e
        if not isinstance(rec, dict) or "status" not in rec:
            raise LedgerError(f"malformed run shard {p}: no 'status' field")
        return rec

    def all_runs(self) -> list[dict]:
        """Every run shard, sorted by (uid, method). Refuses malformed ones."""
        out = []
        base = self.root / "runs"
        if not base.exists():
            return out
        for uid_dir in sorted(base.iterdir()):
            if not uid_dir.is_dir():
                continue
            for p in sorted(uid_dir.glob("*.json")):
                rec = self.read_run(uid_dir.name, p.stem)
                if rec is not None:
                    out.append(rec)
        return out

    # ── per-image metric rows ──
    def write_per_image(self, uid: str, rows: Iterable[dict]) -> int:
        """Replace ``per_image/<uid>.csv`` atomically. One writer per asset.

        Whole-file replace rather than append: appending from a task that may be
        killed mid-line is how a CSV ends up with half a row, and a half row on
        Lustre looks like a short file, not a broken one.
        """
        return atomic_write_csv(self.per_image_csv(uid), PER_IMAGE_COLUMNS, rows)

    def read_per_image(self, uid: str) -> list[dict]:
        p = self.per_image_csv(uid)
        if not p.exists():
            return []
        with open(p, newline="") as f:
            rdr = csv.DictReader(f)
            missing = set(PER_IMAGE_COLUMNS[:6]) - set(rdr.fieldnames or [])
            if missing:
                raise LedgerError(f"malformed per-image shard {p}: missing "
                                  f"column(s) {sorted(missing)}")
            rows = []
            for lineno, r in enumerate(rdr, start=2):
                try:
                    r["value"] = float(r["value"]) if r["value"] else None
                except (TypeError, ValueError) as e:
                    raise LedgerError(f"malformed per-image shard {p}:{lineno}: "
                                      f"value={r.get('value')!r} is not a float") from e
                rows.append(r)
        return rows

    def all_per_image(self) -> list[dict]:
        """Every per-image row across all assets. Refuses malformed shards."""
        out: list[dict] = []
        base = self.root / "per_image"
        if not base.exists():
            return out
        for p in sorted(base.glob("*.csv")):
            out.extend(self.read_per_image(p.stem))
        return out

    def expected_view_records(self, uid):
        p = self.root / "expected_views" / f"{uid}.json"
        return json.loads(p.read_text()) if p.exists() else []

    def write_expected_views(self, uid, records):
        atomic_write_json(self.root / "expected_views" / f"{uid}.json", records)

    # ── embeddings (the cache that makes set-level metrics incremental) ──
    def save_embedding(self, uid: str, method: str, modality: str, arr, *, views=None) -> Path:
        import numpy as np
        arr = np.asarray(arr)
        if arr.ndim != 2 or not all(arr.shape) or not np.isfinite(arr).all():
            raise LedgerError(f"invalid embedding {uid}/{method}/{modality}")
        p = self.embedding_npy(uid, method, modality)
        if views is not None and (len(views) != len(arr) or len(set(views)) != len(views)):
            raise LedgerError("embedding view identities must be unique and match row count")
        atomic_write_npy(p, arr)
        if views is not None:
            atomic_write_json(p.with_suffix(".json"), {"views": list(views), "schema": "b10-v1"})
        return p

    def load_embedding(self, uid: str, method: str, modality: str):
        import numpy as np

        p = self.embedding_npy(uid, method, modality)
        if not p.exists():
            return None
        try:
            a = np.load(p)
        except Exception as e:                                   # noqa: BLE001
            raise LedgerError(f"malformed embedding shard {p}: {e}") from e
        if a.ndim != 2:
            raise LedgerError(f"malformed embedding shard {p}: expected (n_views, D), "
                              f"got shape {a.shape}")
        if not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
            raise LedgerError(f"nonfinite or nonnumeric embedding shard {p}")
        if not all(a.shape):
            raise LedgerError(f"empty embedding shard {p}: {a.shape}")
        meta = p.with_suffix(".json")
        if meta.exists():
            views = json.loads(meta.read_text()).get("views", [])
            if len(views) != len(a) or len(set(views)) != len(views):
                raise LedgerError(f"invalid embedding view identities {meta}")
        return a

    def pooled_embeddings(self, method: str, modality: str,
                          uids: list[str] | None = None):
        """Concatenate every cached embedding for (method, modality).

        This is the set-level metrics' whole input: whatever has landed so far.
        Returns ``(N, D)`` and the list of uids that contributed, so `n` can
        travel with the aggregate (FID is biased at small N — the count is not
        decoration).
        """
        import numpy as np

        uids = uids if uids is not None else self.uids()
        mats, got = [], []
        for uid in uids:
            a = self.load_embedding(uid, method, modality)
            if a is not None and a.size:
                mats.append(a)
                got.append(uid)
        if not mats:
            return np.zeros((0, 0), dtype="float32"), []
        return np.concatenate(mats, axis=0), got

    # ── set-level shards ──
    def record_set_level(self, method: str, modality: str, values: dict[str, Any],
                         *, backbone: str, n_pred: int, n_gt: int,
                         n_assets: int, extra: dict[str, Any] | None = None) -> Path:
        """Write one set-level shard per (method, modality).

        ``backbone`` is recorded because the campaign's set-level metrics do not
        all share one: ``cmmd`` runs on the cached ViT-L/14 embeddings, while
        ``clip_fid`` (clean-fid) uses its own ViT-B/32 unless that is changed.
        A distribution distance is meaningless without knowing the space it was
        measured in, so the space is written down next to the number.

        ``extra`` merges stage-specific facts in — S4 records ``gt_pool``, i.e.
        whether the reference distribution was the assets this method actually
        produced or the whole set. Same rule as :meth:`record_run`: it may not
        overwrite a field this method owns, because every reader of the shard
        would then be wrong about what it is looking at.
        """
        rec = {"method": method, "modality": modality, "backbone": backbone,
               "n_pred": n_pred, "n_gt": n_gt, "n_assets": n_assets,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "values": values}
        if extra:
            clash = sorted(set(extra) & set(rec))
            if clash:
                raise ValueError(
                    f"extra may not overwrite the set-level shard's own field(s) "
                    f"{clash}")
            rec.update(extra)
        p = self.set_level_json(method, modality)
        atomic_write_json(p, rec)
        return p

    def all_set_level(self) -> list[dict]:
        out = []
        base = self.root / "set_level"
        if not base.exists():
            return out
        for p in sorted(base.glob("*.json")):
            try:
                rec = json.loads(p.read_text())
            except json.JSONDecodeError as e:
                raise LedgerError(f"malformed set-level shard {p}: {e}") from e
            for k in ("method", "modality", "values"):
                if k not in rec:
                    raise LedgerError(f"malformed set-level shard {p}: no {k!r}")
            out.append(rec)
        return out

    # ── the remaining-time guard ──
    def wall_times(self, method: str) -> list[float]:
        """Per-asset wall-clock seconds for successful runs of ``method``.

        **Excludes the first asset of each chunk.** S1 runs one subprocess per
        chunk, so that asset's wall clock also contains the model load — ~10 min
        for D against ~40 s of actual work. Left in, it dominates the p90, and
        the remaining-time guard then refuses chunks that would have fit with
        room to spare. The load is budgeted separately and once, by
        :meth:`model_load_allowance_s`, because it is paid once per chunk.
        """
        return sorted(r["wall_s"] for r in self.all_runs()
                      if r["method"] == method and r.get("status") == STATUS_OK
                      and r.get("wall_s")
                      and not r.get("wall_includes_model_load"))

    def model_load_allowance_s(self, method: str, default: float = 900.0) -> float:
        """Seconds to reserve for the one model load a chunk pays.

        Measured as the median of the runs S1 flagged as carrying it (that number
        is load + one asset, so it is a slight over-estimate — the safe direction
        for a guard whose job is to avoid being killed mid-work).
        """
        flagged = sorted(r["wall_s"] for r in self.all_runs()
                         if r["method"] == method and r.get("status") == STATUS_OK
                         and r.get("wall_s") and r.get("wall_includes_model_load"))
        if not flagged:
            return float(default)
        return flagged[len(flagged) // 2]

    def p90_wall_s(self, method: str) -> Optional[float]:
        """p90 of measured wall-clock, or None with fewer than 3 samples.

        Deliberately p90 and not the mean: the guard's job is to avoid being
        killed mid-work, so it must budget for a slow asset, not a typical one.
        """
        w = self.wall_times(method)
        if len(w) < 3:
            return None
        return w[min(len(w) - 1, int(round(0.9 * (len(w) - 1))))]

    def time_for(self, method: str, fallback_s: float,
                 safety: float = 1.25) -> tuple[bool, str]:
        """Is there time to run ``method`` before ``$SLURM_JOB_END_TIME``?

        Returns ``(ok, reason)``. Uses the ledger's own measured p90 once ≥3
        successes exist, otherwise ``fallback_s`` (the pre-pilot estimate from
        ``eval.campaign_methods``). Outside Slurm it always returns True — an
        interactive debug run should not be gated by a clock that is not there.
        """
        end = os.environ.get("SLURM_JOB_END_TIME")
        if not end:
            return True, "no SLURM_JOB_END_TIME (not in a job) — not gating"
        try:
            remaining = float(end) - time.time()
        except ValueError:
            return True, f"unparseable SLURM_JOB_END_TIME={end!r} — not gating"
        p90 = self.p90_wall_s(method)
        need = (p90 if p90 is not None else float(fallback_s)) * safety
        src = f"p90 over {len(self.wall_times(method))} runs" if p90 is not None \
            else "pre-pilot estimate"
        if remaining >= need:
            return True, (f"{remaining / 60:.1f} min left, need "
                          f"{need / 60:.1f} min ({src} × {safety})")
        return False, (f"only {remaining / 60:.1f} min left, need "
                       f"{need / 60:.1f} min ({src} × {safety}) — exiting cleanly "
                       "rather than being killed mid-work")

    # ── setup ──
    def ensure_dirs(self) -> None:
        for sub in ("runs", "per_image", "embeddings", "markers", "set_level", "agg"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def freeze_registry(self) -> Path:
        """Copy registry.csv into the ledger so the resume state is self-contained.

        The ledger is the thing that gets archived and reasoned about months
        later; a registry that lives only outside it can be regenerated
        differently, and then every `idx` in every marker means something else.
        """
        src = self.registry_path
        dst = self.root / "registry.csv"
        if src.resolve() != dst.resolve():
            atomic_write_bytes(dst, src.read_bytes())
        return dst


# ─── CLI: status / init ──────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Inspect or initialise the eval ledger.")
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--registry", type=Path, default=None)
    ap.add_argument("--pool-exclude", nargs="*", default=[], metavar="POOL",
                    help="Drop these registry pools from the work list for THIS "
                         "round. Every stage must pass the SAME value: the "
                         "array→asset mapping is derived from the filtered list, so "
                         "a stage that forgets it works on different assets. "
                         "`synthetic_kangle` no longer needs it — v1 is an always-on "
                         "exclusion since 2026-08-10.")
    ap.add_argument("--uid-exclude", nargs="*", default=[], metavar="UID",
                    help="Drop these individual uids from the work list, IN "
                         "ADDITION to the always-on EXCLUDED_UIDS (the degenerate "
                         "billboard plus the 24 superseded kangle v1 rows, "
                         "224 → 199). A uid that is not in the registry is a hard "
                         "error.")
    ap.add_argument("--init", action="store_true",
                    help="Create the directory skeleton and freeze registry.csv into it.")
    ap.add_argument("--status", action="store_true", help="Print per-method coverage counts.")
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--chunk-of", type=int, default=None, metavar="TASK_ID",
                    help="Print `uid<TAB>glb_abs` for array task TASK_ID's chunk and "
                         "exit. The sbatch templates use this instead of doing their "
                         "own arithmetic on registry.csv — the array→asset mapping "
                         "must have exactly one definition.")
    ap.add_argument("--n-tasks", action="store_true",
                    help="Print the array size for --chunk and exit (for --array=0-N).")
    args = ap.parse_args(argv)

    L = Ledger(args.ledger, args.registry, pool_exclude=args.pool_exclude,
               uid_exclude=args.uid_exclude)

    if args.n_tasks:
        print(L.n_tasks(args.chunk))
        return 0
    if args.chunk_of is not None:
        for r in L.chunk(args.chunk_of, args.chunk):
            print(f"{r['uid']}\t{r['glb_abs']}")
        return 0

    if args.init:
        L.ensure_dirs()
        p = L.freeze_registry()
        print(f"[init] {L.root}")
        print(f"[init] registry frozen -> {p} ({len(L.registry())} assets, "
              f"{len(L.work_rows())} in the work list, "
              f"{L.n_tasks(args.chunk)} array tasks at CHUNK={args.chunk})")

    if args.status or not args.init:
        sys.path.insert(0, str(REPO_ROOT))
        from eval import campaign_methods as cm

        runs = L.all_runs()
        work = L.work_rows()
        work_uids = {r["uid"] for r in work}
        n_assets = len(work)
        pi_dir = L.root / "per_image"
        n_pi = len(list(pi_dir.glob("*.csv"))) if pi_dir.exists() else 0
        print(f"\nledger: {L.root}")
        print(f"assets: {n_assets}   run shards: {len(runs)}   "
              f"per-image shards: {n_pi}")
        # State the denominator, and name every asset that is not in it. A `175`
        # that a reader has to reverse-engineer from a filter flag is how "n"
        # quietly stops meaning what it says — and an always-on exclusion is the
        # easiest kind to forget, so it prints whether or not a flag was passed.
        dropped_uids = [r["uid"] for r in L.registry()
                        if r["uid"] in EXCLUDED_UIDS or r["uid"] in L.uid_exclude]
        if L.pool_exclude or dropped_uids:
            if L.pool_exclude:
                print(f"pool_exclude: {' '.join(L.pool_exclude)}")
            # Group by reason: 25 one-line-per-uid entries buries the one asset that
            # is excluded for its own sake under 24 that share a single cause.
            by_reason: dict[str, list[str]] = {}
            for u in dropped_uids:
                why = EXCLUDED_UIDS.get(u, "--uid-exclude on the command line")
                by_reason.setdefault(why, []).append(u)
            for why, us in by_reason.items():
                head = us[0] if len(us) == 1 else f"{len(us)} uids ({us[0]}, …)"
                print(f"uid_exclude:  {head}  ({why})")
            print(f"              ({len(L.registry())} in registry "
                  f"→ {n_assets} in this round)")
        print(f"\n{'method':<8}{'ok':>6}{'failed':>8}{'refused':>9}"
              f"{'skipped':>9}{'blank':>7}")
        for m in cm.all_methods():
            by = {s: 0 for s in STATUSES}
            for r in runs:
                # Only count assets in this round's work list, or a leftover shard
                # from an excluded pool would make `blank` go negative.
                if (r["method"] == m.tag and r["status"] in by
                        and r["uid"] in work_uids):
                    by[r["status"]] += 1
            done = sum(by.values())
            tag = m.tag if m.enabled else f"{m.tag}*"
            print(f"{tag:<8}{by[STATUS_OK]:>6}{by[STATUS_FAILED]:>8}"
                  f"{by[STATUS_REFUSED]:>9}{by[STATUS_SKIPPED]:>9}"
                  f"{n_assets - done:>7}")
        print("\n* = enabled=False in eval/campaign_methods.py (D3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
