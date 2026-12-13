"""Score a complete explicit inventory and freeze independent normal-richness labels.

No source-pool writes or population exclusions. Missing/changed inputs are
recorded in progress; publication requires every input to score successfully.
Per-material checkpoints permit resume with identical code, inventory and config.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import PIL
import scipy

from data_toolkit.synthetic import material_nus as nus

RULE_PATH = Path(__file__).with_name("material_nus_richness_v1.json")


def load_rule(path=RULE_PATH):
    rule = json.loads(Path(path).read_text())
    minima = rule["minimum_scores"]
    if (rule["operator"] != "all_greater_than_or_equal" or set(minima) != {"B", "C", "D"}
            or any(not np.isfinite(v) or not 0 <= v <= 1 for v in minima.values())
            or rule["overrides"]):
        raise ValueError("Invalid B/C/D richness rule")
    return rule


def label_scores(scores, rule):
    output = []
    for row in scores:
        if (row["config_hash"] != rule["nus_config_hash"]
                or row["normalization_stats_id"] != rule["normalization_stats_id"]):
            raise ValueError("Rule calibration/config differs from reviewed scores")
        if any(not np.isfinite(row[k]) or not 0 <= row[k] <= 1 for k in ("B", "C", "D")):
            raise ValueError("Cannot label an unscored/nonfinite material")
        failed = [k for k, cutoff in rule["minimum_scores"].items() if row[k] < cutoff]
        output.append(dict(row, normal_richness_label="reject" if failed else "accept",
                           failed_metrics=failed, richness_rule_version=rule["rule_version"],
                           richness_rule_hash=nus.digest(rule)))
    return output


def inventory(table, roots):
    with Path(table).open(newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        uid = row["material_uid"]
        nus.check_uid(uid)
        if uid in seen:
            raise ValueError(f"Duplicate inventory ID: {uid}")
        seen.add(uid)
        if row["plausibility_version"] != nus.PRIOR_VERSION or not row["normal_sha256"]:
            raise ValueError(f"Unresolved archived input provenance: {uid}")
    return {"schema": "nus-population-v1", "method": "Every row of the current richness inventory; no exclusions",
            "source_table": str(Path(table).resolve()), "source_table_sha256": nus.sha256(table),
            "source_count": len(rows), "roots": [str(Path(p).resolve()) for p in roots],
            "eligible_counts": dict(Counter(r["band"] for r in rows)), "excluded": [], "selected": rows}


def resolve_map(selection, uid, kind, expected_hash=None):
    nus.check_uid(uid)
    for root in selection["roots"]:
        path = Path(root) / uid / f"{kind}.png"
        if path.is_file() and (expected_hash is None or nus.sha256(path) == expected_hash):
            return path
    raise FileNotFoundError(f"Missing {kind} map with expected source hash: {uid}")


def measure_one(row, selection, config):
    uid = row["material_uid"]
    path = resolve_map(selection, uid, "normal", row["normal_sha256"])
    rgb, meta = nus.read_normal(path, row["normal_sha256"])
    result = nus.raw_metrics(nus.canonical_normals(rgb, config), config)
    result.update(meta, material_uid=uid, material_id=row["material_id"], category=row["category"],
                  richness_band=row["band"], texture_richness=float(row["texture_richness"]),
                  validity_version=row["plausibility_version"], prior_plausible=row["plausible"],
                  prior_reject_reasons=row["reject_reasons"], prior_isotropy_score=row["isotropic_score"],
                  prior_isotropy_decision=row["iso_decision"], selection_hash=selection["selection_hash"])
    return result


def run(selection_path, out, workers, resume=False, reuse_raw=None):
    selection = json.loads(selection_path.read_text())
    config = nus.load_config()
    manifest = {"code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "implementation_sha256": nus.sha256(nus.__file__), "runner_sha256": nus.sha256(__file__),
                "config_hash": nus.digest(config), "selection_hash": nus.digest(selection),
                "packages": {"python": platform.python_version(), "numpy": np.__version__,
                             "scipy": scipy.__version__, "Pillow": PIL.__version__}}
    if reuse_raw:
        parent = json.loads((reuse_raw / "run_manifest.json").read_text())
        for key in ("implementation_sha256", "config_hash", "selection_hash", "packages"):
            if parent[key] != manifest[key]:
                raise ValueError(f"Cannot reuse checkpoints with different {key}")
        manifest["checkpoint_source"] = {"path": str(reuse_raw.resolve()),
                                         "manifest_sha256": nus.sha256(reuse_raw / "run_manifest.json")}
    if resume:
        if json.loads((out / "run_manifest.json").read_text()) != manifest:
            raise ValueError("Resume requires identical code, inputs and environment")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "checkpoints").mkdir()
        nus.save_json(out / "selection.json", selection)
        nus.save_json(out / "config.json", config)
        nus.save_json(out / "run_manifest.json", manifest)
    def checkpoint(uid):
        return out / "checkpoints" / (nus.digest(uid) + ".json")
    completed, pending, errors = {}, [], []
    for row in selection["selected"]:
        uid = row["material_uid"]
        path = checkpoint(uid)
        reused = False
        if not path.exists() and reuse_raw:
            candidate = reuse_raw / "checkpoints" / path.name
            if candidate.exists():
                path = candidate
                reused = True
        if path.exists():
            record = json.loads(path.read_text())
            if (record["material_uid"] != uid or record["selection_hash"] != manifest["selection_hash"]
                    or record["config_hash"] != nus.digest(config)
                    or record["normal_sha256"] != row["normal_sha256"]):
                raise ValueError(f"Checkpoint provenance mismatch: {uid}")
            if reused:
                # Recheck bytes when carrying a checkpoint into a new run.
                current = resolve_map(selection, uid, "normal", row["normal_sha256"])
                record["normal_path"] = str(current.resolve())
                nus.save_json(checkpoint(uid), record)
            completed[uid] = record
        else:
            pending.append(row)
    print(f"{len(completed)} complete; {len(pending)} pending; workers={workers}", flush=True)
    with (out / "progress.jsonl").open("a") as progress, ProcessPoolExecutor(max_workers=workers) as pool:
        context = {"roots": selection["roots"], "selection_hash": manifest["selection_hash"]}
        jobs = {pool.submit(measure_one, row, context, config): row["material_uid"] for row in pending}
        for future in as_completed(jobs):
            uid = jobs[future]
            try:
                result = future.result()
            except (OSError, ValueError) as e:
                status = {"material_uid": uid, "status": "error", "error": str(e)}
                errors.append(status)
            else:
                nus.save_json(checkpoint(uid), result)
                completed[uid] = result
                status = {"material_uid": uid, "status": "ok"}
            progress.write(json.dumps(status) + "\n")
            progress.flush()
            if len(completed) % 100 == 0 or status["status"] != "ok":
                print(f"{len(completed)}/{selection['source_count']} scored; errors={len(errors)}; {uid}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} inputs need recovery; checkpoints retained. No incomplete labels published.")
    rows = [completed[r["material_uid"]] for r in selection["selected"]]
    nus.validate_raw(rows, config)
    nus.save_json(out / "raw.json", rows)
    nus.save_csv(out / "raw.csv", rows)


def publish(raw_dir, stats_path, out, rule_path=RULE_PATH):
    config = nus.load_config(raw_dir / "config.json")
    stats = json.loads(stats_path.read_text())
    raw = json.loads((raw_dir / "raw.json").read_text())
    selection = json.loads((raw_dir / "selection.json").read_text())
    if {r["material_uid"] for r in raw} != {r["material_uid"] for r in selection["selected"]}:
        raise ValueError("Incomplete population")
    rule = load_rule(rule_path)
    scores = nus.normalize(raw, config, stats)
    decisions = label_scores(scores, rule)
    out.mkdir(parents=True, exist_ok=False)
    for name, obj in (("config", config), ("normalization", stats), ("richness_rule", rule),
                      ("scores", scores), ("decisions", decisions)):
        nus.save_json(out / f"{name}.json", obj)
    nus.save_csv(out / "scores.csv", scores)
    nus.save_csv(out / "decisions.csv", decisions)
    for label in ("accept", "reject"):
        with (out / f"{label}_material_ids.txt").open("x") as f:
            f.write("".join(uid + "\n" for uid in sorted(r["material_uid"] for r in decisions
                                                       if r["normal_richness_label"] == label)))
    counts = dict(Counter(r["normal_richness_label"] for r in decisions))
    summary = {"materials": len(scores), "labels": counts,
               "failed_per_metric": {k: sum(k in r["failed_metrics"] for r in decisions) for k in ("B", "C", "D")},
               "failure_combinations": dict(Counter("+".join(r["failed_metrics"]) or "none" for r in decisions)),
               "source_table_sha256": selection["source_table_sha256"],
               "selection_hash": nus.digest(selection), "raw_hash": nus.digest(raw),
               "richness_rule_hash": nus.digest(rule), "normalization_stats_id": stats["normalization_stats_id"],
               "overrides": [], "source_mutations": 0}
    nus.save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    inv = sub.add_parser("inventory")
    inv.add_argument("--table", type=Path, required=True)
    inv.add_argument("--root", type=Path, action="append", required=True)
    inv.add_argument("--out", type=Path, required=True)
    raw = sub.add_parser("raw")
    raw.add_argument("--selection", type=Path, required=True)
    raw.add_argument("--out", type=Path, required=True)
    raw.add_argument("--workers", type=int, default=16)
    raw.add_argument("--resume", action="store_true")
    raw.add_argument("--reuse-raw", type=Path, help="Import matching checkpoints into a new explicit run")
    pub = sub.add_parser("publish")
    pub.add_argument("--raw-dir", type=Path, required=True)
    pub.add_argument("--stats", type=Path, required=True)
    pub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "inventory":
        nus.save_json(args.out, inventory(args.table, args.root))
    elif args.stage == "raw":
        if args.workers < 1:
            parser.error("workers must be positive")
        run(args.selection, args.out, args.workers, args.resume, args.reuse_raw)
    else:
        publish(args.raw_dir, args.stats, args.out)


if __name__ == "__main__":
    main()
