"""Restore preserved manual/R1 validity exclusions before NUS richness selection.

This writes derived decisions only. Scores, sources and previous publications
are immutable. The frozen validity snapshot records every prior decision and
named inclusion/exclusion; it cannot be bypassed by lowering richness cutoffs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess

from data_toolkit.synthetic import material_detail as detail
from data_toolkit.synthetic import material_nus as nus
from data_toolkit.synthetic import material_nus_population as pop


def freeze_validity(table):
    with Path(table).open(newline="") as f:
        rows = list(csv.DictReader(f))
    entries = {}
    for r in rows:
        uid = r["material_uid"]
        nus.check_uid(uid)
        if uid in entries or r["plausibility_version"] != detail.PLAUSIBILITY_VERSION:
            raise ValueError(f"Duplicate ID or incompatible validity version: {uid}")
        reasons = detail.plausibility_reject_reasons(r)
        if r["plausible"] != str(not reasons) or r["reject_reasons"] != ";".join(reasons):
            raise ValueError(f"Archived validity disagrees with preserved policy: {uid}")
        entries[uid] = {"normal_sha256": r["normal_sha256"], "eligible": not reasons,
                        "reject_reason": r["reject_reasons"],
                        "manual_reject_reason": detail.MANUAL_EXCLUSIONS.get(uid, ""),
                        "manual_include_reason": detail.MANUAL_INCLUSIONS.get(uid, "")}
    result = {"schema": "nus-prior-validity-v1", "version": detail.PLAUSIBILITY_VERSION,
              "source_table": str(Path(table).resolve()), "source_table_sha256": nus.sha256(table),
              "policy_source": str(Path(detail.__file__).resolve()), "policy_source_sha256": nus.sha256(detail.__file__),
              "manual_exclusions": dict(detail.MANUAL_EXCLUSIONS),
              "manual_inclusions": dict(detail.MANUAL_INCLUSIONS),
              "entries": entries}
    result["snapshot_hash"] = nus.digest(result)
    return result


def apply_validity(decisions, gate):
    body = {k: v for k, v in gate.items() if k != "snapshot_hash"}
    if (gate["schema"] != "nus-prior-validity-v1" or nus.digest(body) != gate["snapshot_hash"]
            or len(decisions) != len(gate["entries"])
            or {r["material_uid"] for r in decisions} != set(gate["entries"])):
        raise ValueError("Modified validity snapshot or incomplete/duplicate population")
    output = []
    for row in decisions:
        entry = gate["entries"][row["material_uid"]]
        if (row["normal_sha256"] != entry["normal_sha256"] or row["validity_version"] != gate["version"]
                or row["prior_plausible"] != str(entry["eligible"])
                or row["prior_reject_reasons"] != entry["reject_reason"]):
            raise ValueError(f"Score/validity provenance mismatch: {row['material_uid']}")
        if row["normal_richness_label"] not in {"accept", "reject"}:
            raise ValueError("Invalid richness label")
        reasons = [] if entry["eligible"] else ["validity:" + entry["reject_reason"]]
        reasons += ["richness:" + k for k in row["failed_metrics"]]
        label = "accept" if entry["eligible"] and row["normal_richness_label"] == "accept" else "reject"
        output.append(dict(row, validity_eligible=entry["eligible"],
                           validity_reject_reason=entry["reject_reason"],
                           manual_reject_reason=entry["manual_reject_reason"],
                           manual_include_reason=entry["manual_include_reason"],
                           validity_snapshot_hash=gate["snapshot_hash"],
                           final_label=label, final_reject_reasons=reasons))
    return output


def apply_manual_review(decisions, review):
    """Apply explicit, hash-bound user rejections without rewriting archived validity."""
    by_id = {r["material_uid"]: r for r in decisions}
    if (review["schema"] != "nus-manual-review-v1" or not review["version"]
            or len(by_id) != len(decisions) or not set(review["rejections"]) <= set(by_id)):
        raise ValueError("Invalid manual review or incomplete/duplicate population")
    for uid, entry in review["rejections"].items():
        nus.check_uid(uid)
        if (entry["normal_sha256"] != by_id[uid]["normal_sha256"]
                or not entry["reason"].strip() or not entry["evidence"].strip()):
            raise ValueError(f"Manual review input hash/reason mismatch: {uid}")
    output = []
    for row in decisions:
        entry = review["rejections"].get(row["material_uid"], {})
        reason = entry.get("reason", "")
        output.append(dict(row, manual_review_eligible=not bool(entry),
                           manual_review_reason=reason, manual_review_evidence=entry.get("evidence", ""),
                           manual_review_hash=nus.digest(review),
                           prior_manual_reject_reason=row["manual_reject_reason"],
                           manual_reject_reason="; ".join(filter(None, [row["manual_reject_reason"], reason])),
                           final_label="reject" if entry else row["final_label"],
                           final_reject_reasons=row["final_reject_reasons"] + (["manual_review:" + reason] if entry else [])))
    return output


def publish(scores_dir, table, out, manual_review=None, lock=False):
    scores = json.loads((scores_dir / "scores.json").read_text())
    rule = pop.load_rule(scores_dir / "richness_rule.json")
    gate = freeze_validity(table)
    base = pop.label_scores(scores, rule)
    decisions = apply_validity(base, gate)
    review = json.loads(Path(manual_review).read_text()) if manual_review else None
    if lock and not review:
        raise ValueError("Lock requires an explicit final manual review")
    if review:
        if review["source_table_sha256"] != gate["source_table_sha256"]:
            raise ValueError("Manual review and validity must use the identical source inventory")
        decisions = apply_manual_review(decisions, review)
    summary = json.loads((scores_dir / "summary.json").read_text())
    if summary["source_table_sha256"] != gate["source_table_sha256"]:
        raise ValueError("Validity and scores must use the identical source inventory")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("config.json", "normalization.json", "richness_rule.json", "scores.json", "scores.csv"):
        shutil.copyfile(scores_dir / name, out / name)
    nus.save_json(out / "validity_snapshot.json", gate)
    final_rule = {"version": "normal-selection-r1-and-bcd-v1-20261008",
                  "description": "Accept iff preserved manual/R1 validity passes AND B >= 0.3 AND C >= 0.3 AND D >= 0.3.",
                  "validity_snapshot_hash": gate["snapshot_hash"], "richness_rule_hash": nus.digest(rule),
                  "source_mutations": 0, "isotropy_filter_applied": False}
    if review:
        final_rule.update(version=review["version"], manual_review_hash=nus.digest(review), locked=lock,
                          description="Accept iff preserved manual/R1 validity passes AND B >= 0.3 AND C >= 0.3 AND D >= 0.3 AND no final manual rejection.")
        nus.save_json(out / "manual_review.json", review)
    nus.save_json(out / "final_selection_rule.json", final_rule)
    nus.save_json(out / "decisions.json", decisions)
    nus.save_csv(out / "decisions.csv", decisions)
    excluded = [dict(material_uid=uid, **entry) for uid, entry in gate["entries"].items() if not entry["eligible"]]
    nus.save_csv(out / "validity_rejections.csv", excluded)
    manual_exclusions = dict(gate["manual_exclusions"])
    if review:
        manual_exclusions.update({r["material_uid"]: r["manual_reject_reason"] for r in decisions if r["manual_reject_reason"]})
    nus.save_json(out / "manual_exclusions.json", manual_exclusions)
    nus.save_json(out / "manual_inclusions.json", gate["manual_inclusions"])
    for label in ("accept", "reject"):
        with (out / f"{label}_material_ids.txt").open("x") as f:
            f.write("".join(uid + "\n" for uid in sorted(r["material_uid"] for r in decisions if r["final_label"] == label)))
    summary.update(labels=dict(Counter(r["final_label"] for r in decisions)),
                   richness_only_labels=dict(Counter(r["normal_richness_label"] for r in decisions)),
                   validity_rejected=len(excluded),
                   explicit_manual_exclusions=sum(bool(r["manual_reject_reason"]) for r in decisions),
                   newly_rejected=sum(r["normal_richness_label"] == "accept" and r["final_label"] == "reject" for r in decisions),
                   validity_snapshot_hash=gate["snapshot_hash"], final_selection_rule_hash=nus.digest(final_rule))
    summary["richness_overrides"] = summary.pop("overrides", [])
    summary["preserved_manual_inclusions"] = sum(bool(r["manual_include_reason"]) for r in decisions)
    if review:
        summary.update(manual_review_rejected=len(review["rejections"]),
                       prior_explicit_manual_exclusions=len(gate["manual_exclusions"]),
                       manual_review_hash=nus.digest(review), locked=lock, selection_version=review["version"])
    nus.save_json(out / "summary.json", summary)
    nus.save_json(out / "selection_manifest.json", {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": nus.sha256(__file__), "prior_scores_dir": str(scores_dir.resolve()),
        "prior_scores_sha256": nus.sha256(scores_dir / "scores.json"),
        "validity_snapshot_hash": gate["snapshot_hash"], "final_selection_rule_hash": nus.digest(final_rule),
        "decisions_sha256": nus.sha256(out / "decisions.json"),
    })
    if lock:
        frozen = {"schema": "matsynth-selection-lock-v1", "status": "locked",
                  "version": review["version"], "approval": review["approval"],
                  "description": final_rule["description"], "labels": summary["labels"],
                  "population": len(decisions), "source_table_sha256": gate["source_table_sha256"],
                  "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "implementation_sha256": {Path(m.__file__).name: nus.sha256(m.__file__) for m in (nus, pop, detail)},
                  "selection_implementation_sha256": nus.sha256(__file__),
                  "change_policy": "Frozen release. Any later change requires explicit user approval and a new version; never overwrite this release.",
                  "sliders": "Read-only exploration; cannot update this saved selection or bypass manual rejections.",
                  "files": {p.name: nus.sha256(p) for p in sorted(out.iterdir()) if p.is_file()}}
        frozen["lock_hash"] = nus.digest(frozen)
        nus.save_json(out / "selection_lock.json", frozen)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manual-review", type=Path)
    parser.add_argument("--lock", action="store_true", help="Freeze final selection and every output hash")
    args = parser.parse_args()
    publish(args.scores_dir, args.table, args.out, args.manual_review, args.lock)


if __name__ == "__main__":
    main()
