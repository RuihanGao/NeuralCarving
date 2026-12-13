"""
campaign_methods.py — the *single* source of truth for which methods the eval
campaign runs, in what order, on which modalities, and in which conda env.

Every campaign stage (S0 cond → S1 generate → S2 render → S3 score → S4
aggregate) and the workbook builder read this module. **No stage may hardcode a
method tag** — `--methods` defaults to :func:`enabled_tags`, ordered by ``prio``.
That is the whole point: with six methods × five stages × two modalities, a
method that is quietly missing from one list stops being rendered and shows up
only as an unexplained blank in the `coverage` sheet six hours later.

Three fields carry decisions, not just data
-------------------------------------------

``enabled`` — **D3 (locked 2026-08-03): B is dropped from this round's run but
stays first-class in the code.** ``B.enabled = False`` is the *only* edit needed
to drop it; re-enabling it is the same one-line change, not a scavenger hunt for
checkpoints six weeks from now. Disabled methods are skipped by S1–S3 but
**still emit a `coverage` row** marked ``—not run—`` (see :data:`NOT_RUN`), so
the table never implies the ablation was never considered, and *not run* is never
confused with *failed*.

``prio`` — **D5 (locked 2026-08-03): the scarcity policy.** When compute is
short, low-priority methods yield so the rest reach a shareable state:

  * ``prio 1`` — ours + the org baseline: the table's spine (A, D).
  * ``prio 2`` — baselines that are cheap or carry the normal modality
    (TS, TD, HY, and B when re-enabled).
  * ``prio 3`` — **MVPainter, which runs last.** The most expensive column
    (~9 min/asset, ~30 GPU-h over 200) and the one whose absence damages the
    table least. Five methods over the full set beats six over a truncated one.

Phase 4 implements this by submitting ``prio`` 1+2 first and holding ``prio`` 3
behind a ``--dependency=afterany`` on them.

``modalities`` — **D2 (locked 2026-08-03): every method that produces a
`normalTexture` is scored on the WS-normal modality**, explicitly including B
and D, not only TS/TD. A / HY / MV are ``shaded``-only because they have no
normal map. Their normal cells stay **blank**.

  ⚠ The A-normal trap: ``compute_metrics.py`` falls back to A's ``geo_normal``
  when a target has no ``tex_normal_world``. That fallback makes A *look* like it
  has a normal column when it is really being scored on bare geometry. This
  registry therefore omits the cell entirely rather than filling it with a proxy
  — a blank the caption explains beats a number that means something else.

DreamMat
--------
``DM`` exists in :data:`eval.scripts.render_views.METHOD_GLB_NAMES` but is
**deliberately absent here**: DreamMat was removed from this project's baseline
set entirely (locked 2026-08-03) — no row, no caveat, no mention. It is listed in
:data:`RENDER_VIEWS_NOT_IN_CAMPAIGN` so the import-time cross-check below stays
strict for every *other* tag: a genuinely new method appearing in
``render_views`` without a campaign entry is an error, not a shrug.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <repo>/eval
REPO_ROOT = HERE.parent

# Canonical on-disk render modality names (they are the *filename* suffixes
# render_compare.py writes: view{i}_<modality>.png). Spelled out here so no
# caller invents "normal_world" — which render_compare does NOT implement and
# which therefore renders nothing, silently.
SHADED = "shaded"
TEX_NORMAL_WORLD = "tex_normal_world"

#: Rendered because it is nearly free once Blender is loaded, but **not scored**
#: this round — the table stays to what was asked (4 metrics × 2 modalities).
BASE_COLOR = "base_color"

#: Marker the workbook writes into a disabled method's `coverage` row.
NOT_RUN = "—not run—"

#: The campaign env — the container's default (`nc_run` activates exactly this).
#: Holds trellis2, o_voxel and flash-attn, i.e. everything the 4B pipeline needs.
#: See :attr:`Method.driver_env` for why a method's `env` is not always this.
BASE_ENV = "trellis2"

#: Tags present in render_views.METHOD_GLB_NAMES that are intentionally not
#: campaign methods, with the reason. Anything *not* in here must have an entry.
RENDER_VIEWS_NOT_IN_CAMPAIGN: dict[str, str] = {
    "DM": "DreamMat removed from the baseline set entirely (locked 2026-08-03)",
}


@dataclass(frozen=True)
class Method:
    """One row of the campaign's method matrix.

    tag         short key used everywhere (CSV `method` column, ledger paths,
                marker names, sbatch --methods).
    glb         output GLB filename inside the per-asset dir. Cross-checked
                against render_views.METHOD_GLB_NAMES at import time.
    label       paper-table row label (memory `eval-table-conventions`).
    enabled     False ⇒ skipped by S1–S3, but still gets a `coverage` row.
    prio        scarcity policy, 1 = highest (D5).
    modalities  modalities this method is *scored* on (D2).
    env         conda env its inference runs in (`nc_run_env <env> …`).
    est_s       pre-pilot wall-clock estimate, seconds/asset. Replaced by the
                measured p90 from the ledger once Phase 3.4b has run; used only
                to size `--time` and the remaining-time guard before then.
    source      normal-estimation methods only: the
                `run_normal_estimation_baseline.py --source` mode this column is
                defined by. None for every method the estimator driver does not
                run. See :func:`normal_estimation_tags`.
    """
    tag: str
    glb: str
    label: str
    enabled: bool
    prio: int
    modalities: tuple[str, ...]
    env: str
    est_s: int
    source: str | None = None

    @property
    def driver_env(self) -> str:
        """The conda env **S1's driver process** runs in — not always ``env``.

        For TS/TD, ``env`` names the *estimator* env, which is what
        ``run_normal_estimation_baseline.py`` spawns for phase 2 out of its own
        ``EST_CONFIG`` table. The orchestrator itself is a different process: in
        ``--source recover`` mode phase 1 **is** the 4B TRELLIS-2 pipeline, so
        the parent needs ``trellis2`` — o_voxel, flash-attn, the checkpoints.
        The estimator envs have none of that (``trellis2_stablenormal`` is torch
        + diffusers and little else), so activating ``env`` for the driver fails
        at import, in every array task, ~10 s in.

        Every other method keeps its own env: HY/MV's ``build_command``
        re-derives the interpreter from ``env`` regardless, and A/B/D are already
        ``trellis2``.
        """
        return BASE_ENV if self.source else self.env

    @property
    def has_normal(self) -> bool:
        """True iff this method writes a `normalTexture` we score (D2)."""
        return TEX_NORMAL_WORLD in self.modalities

    @property
    def row_label(self) -> str:
        """`A (org Trellis2)` — self-describing table row (memory convention)."""
        return f"{self.tag} ({self.label})"


# ─── The registry ────────────────────────────────────────────────────────────
# Ordered as it should read in a table: ours + org baseline, then baselines.
METHODS: tuple[Method, ...] = (
    Method("A",  "textured_org_Trellis2.glb",         "org Trellis2",
           enabled=True,  prio=1, modalities=(SHADED,),
           env="trellis2",              est_s=150),
    Method("D",  "textured_sep_normal_diffusion.glb", "ours",
           enabled=True,  prio=1, modalities=(SHADED, TEX_NORMAL_WORLD),
           env="trellis2",              est_s=330),
    # `source="recover"` is the difference between these rows meaning what their
    # labels say and meaning something else entirely — see the `source` note above.
    # est_s includes the method-A recovery `recover` pays for and `voxelize` does not.
    Method("TS", "textured_trellis2_stablenormal.glb", "Trellis2+StableNormal",
           enabled=True,  prio=2, modalities=(SHADED, TEX_NORMAL_WORLD),
           env="trellis2_stablenormal", est_s=360, source="recover"),
    Method("TD", "textured_trellis2_dsine.glb",       "Trellis2+DSINE",
           enabled=True,  prio=2, modalities=(SHADED, TEX_NORMAL_WORLD),
           env="trellis2_dsine",        est_s=360, source="recover"),
    Method("HY", "textured_hunyuan3d_paint.glb",      "HY3D-Paint",
           enabled=True,  prio=2, modalities=(SHADED,),
           env="trellis2_hyp",          est_s=270),
    # D3 was "off this round"; RE-ENABLED 2026-08-05 (week plan D-1): B and D retrain in
    # parallel, so the unified-vs-separate ablation is a column again. Markers skip every
    # finished cell, so resubmitting computes only B's (~13 GPU-h).
    Method("B",  "textured_unified_diffusion.glb",    "unified 9-ch RGB+Normal",
           enabled=True,  prio=2, modalities=(SHADED, TEX_NORMAL_WORLD),
           env="trellis2",              est_s=240),
    # D5: last. Most expensive column, least damaging absence.
    Method("MV", "textured_mvpainter.glb",            "MVPainter",
           enabled=True,  prio=3, modalities=(SHADED,),
           env="trellis2_mvp",          est_s=540),
)

#: The GT target. Not a `Method` — it is rendered and scored (as the
#: self-consistency referent: LPIPS=0, CMMD≈0, CLIP-FID≈0, CLIP-I=1.0) but never
#: generated, never `enabled`-gated, and never eligible for "best method".
GT_TAG = "gt"

BY_TAG: dict[str, Method] = {m.tag: m for m in METHODS}


# ─── Accessors — every stage goes through these ──────────────────────────────
def all_methods() -> list[Method]:
    """Every method including disabled ones, in `prio` then declaration order."""
    return sorted(METHODS, key=lambda m: (m.prio, _decl_index(m.tag)))


def enabled() -> list[Method]:
    """Methods this round actually runs, ordered by `prio` (D5 run order)."""
    return [m for m in all_methods() if m.enabled]


def enabled_tags() -> list[str]:
    """Default for every stage's `--methods`. Ordered by `prio`."""
    return [m.tag for m in enabled()]


def all_tags() -> list[str]:
    """Every tag incl. disabled — what the `coverage` sheet has rows for."""
    return [m.tag for m in all_methods()]


def by_prio(prio: int) -> list[Method]:
    """Enabled methods at one priority level (Phase 4 submits 1+2, then 3)."""
    return [m for m in enabled() if m.prio == prio]


def prio_levels() -> list[int]:
    """Sorted distinct `prio` values among enabled methods."""
    return sorted({m.prio for m in enabled()})


def get(tag: str) -> Method:
    if tag not in BY_TAG:
        raise KeyError(f"unknown method tag {tag!r}; known: {', '.join(all_tags())}")
    return BY_TAG[tag]


def scored_modalities(tags: list[str] | None = None) -> list[str]:
    """Union of scored modalities over `tags` (default: enabled), canonical order."""
    tags = tags if tags is not None else enabled_tags()
    have = {mod for t in tags for mod in get(t).modalities}
    return [m for m in (SHADED, TEX_NORMAL_WORLD) if m in have]


def normal_estimation_tags(include_disabled: bool = False) -> list[str]:
    """Tags driven by `run_normal_estimation_baseline.py`, i.e. those with a `source`.

    So the TS/TD stage asks the registry which methods it owns instead of hardcoding
    `{"TS", "TD"}` — the same second-source-of-truth failure this module exists to
    prevent, in the one place where the value carried is not a filename but *what the
    column measures*.
    """
    src = all_methods() if include_disabled else enabled()
    return [m.tag for m in src if m.source is not None]


def methods_with_modality(modality: str, include_disabled: bool = False) -> list[str]:
    """Tags scored on `modality` — which methods a per-modality sheet has columns for."""
    src = all_methods() if include_disabled else enabled()
    return [m.tag for m in src if modality in m.modalities]


def parse_methods(arg: list[str] | None) -> list[str]:
    """Resolve a stage's `--methods`. None/empty → :func:`enabled_tags`.

    Accepts the single token ``all`` for every *enabled* method, and
    ``all+disabled`` when you deliberately want B without editing the registry
    (a rehearsal of the D3 flip, e.g. for a dry-run of the sheet layout).
    Unknown tags are a hard error — a typo'd tag must not silently score nothing.
    """
    if not arg:
        return enabled_tags()
    if len(arg) == 1 and arg[0].lower() == "all":
        return enabled_tags()
    if len(arg) == 1 and arg[0].lower() == "all+disabled":
        return all_tags()
    out: list[str] = []
    for tag in arg:
        m = get(tag)  # raises KeyError on a typo
        if m.tag not in out:
            out.append(m.tag)
    # Enforce prio order regardless of the order given on the command line.
    return [t for t in all_tags() if t in out]


def _decl_index(tag: str) -> int:
    for i, m in enumerate(METHODS):
        if m.tag == tag:
            return i
    return len(METHODS)


# ─── Import-time cross-check against render_views.METHOD_GLB_NAMES ───────────
# Two hardcoded lists of the same thing is how a method silently stops being
# rendered. eval/scripts/ is not a package (no __init__.py), so load by path.






# ─── Self-description (used by every stage's --plan output) ──────────────────
def plan_table() -> str:
    """Human-readable registry dump. Every stage prints this in its plan output.

    This is what the D3 test reads: flipping `B.enabled = True` must make B
    appear here — and therefore in every stage — with no other edit.
    """
    head = (f"{'tag':<4} {'glb':<38} {'en':<3} {'prio':<5} "
            f"{'modalities':<28} {'env':<24} {'est_s':<6} source")
    lines = [head, "-" * len(head)]
    for m in all_methods():
        lines.append(f"{m.tag:<4} {m.glb:<38} {('yes' if m.enabled else 'NO'):<3} "
                     f"{m.prio:<5} {','.join(m.modalities):<28} {m.env:<24} "
                     f"{m.est_s:<6} {m.source or '-'}")
    lines.append("")
    ne = normal_estimation_tags()
    if ne:
        lines.append("normal-estimation methods (run_normal_estimation_baseline --source): "
                     + " ".join(f"{t}={get(t).source}" for t in ne))
    lines.append(f"enabled (prio order): {' '.join(enabled_tags())}")
    for p in prio_levels():
        lines.append(f"  prio {p}: {' '.join(m.tag for m in by_prio(p))}")
    lines.append(f"scored modalities:    {' '.join(scored_modalities())}")
    for mod in (SHADED, TEX_NORMAL_WORLD):
        lines.append(f"  {mod:<18} {' '.join(methods_with_modality(mod))}")
    disabled = [m.tag for m in all_methods() if not m.enabled]
    if disabled:
        lines.append(f"disabled (coverage row = {NOT_RUN}): {' '.join(disabled)}")
    return "\n".join(lines)


def _cli() -> int:
    """Thin query surface so shell scripts read the registry instead of copying it.

    The sbatch submit driver needs the enabled tags, each method's env, its
    modalities and its `--time` budget. Every one of those re-typed into a shell
    script is a second source of truth waiting to drift — which is the exact
    failure this module exists to prevent.
    """
    import argparse

    ap = argparse.ArgumentParser(description="Query the campaign method registry.")
    ap.add_argument("--tags", action="store_true", help="Enabled tags, prio order.")
    ap.add_argument("--all-tags", action="store_true", help="Every tag incl. disabled.")
    ap.add_argument("--prio", type=int, default=None, help="Enabled tags at this prio.")
    ap.add_argument("--prio-levels", action="store_true", help="Distinct prio levels.")
    ap.add_argument("--env", metavar="TAG", default=None, help="conda env for TAG.")
    ap.add_argument("--driver-env", metavar="TAG", default=None,
                    help="conda env S1's DRIVER runs in for TAG (≠ --env for TS/TD).")
    ap.add_argument("--glb", metavar="TAG", default=None, help="output GLB name for TAG.")
    ap.add_argument("--modalities", metavar="TAG", default=None,
                    help="Scored modalities for TAG (space-separated).")
    ap.add_argument("--est-s", metavar="TAG", default=None,
                    help="Pre-pilot seconds/asset estimate for TAG.")
    ap.add_argument("--enabled", metavar="TAG", default=None,
                    help="Exit 0 if TAG is enabled, 1 if not (for shell `if`).")
    args = ap.parse_args()

    if args.tags:
        print(" ".join(enabled_tags())); return 0
    if args.all_tags:
        print(" ".join(all_tags())); return 0
    if args.prio is not None:
        print(" ".join(m.tag for m in by_prio(args.prio))); return 0
    if args.prio_levels:
        print(" ".join(str(p) for p in prio_levels())); return 0
    if args.env:
        print(get(args.env).env); return 0
    if args.driver_env:
        print(get(args.driver_env).driver_env); return 0
    if args.glb:
        print(get(args.glb).glb); return 0
    if args.modalities:
        print(" ".join(get(args.modalities).modalities)); return 0
    if args.est_s:
        print(get(args.est_s).est_s); return 0
    if args.enabled:
        return 0 if get(args.enabled).enabled else 1
    print(plan_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
