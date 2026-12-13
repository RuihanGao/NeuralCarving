"""Versioned, hash-verified dataset membership independent of execution identity.

Original receipts are read only. An explicit measured compatibility record is
required for each execution. Selection is earliest verified completion, then
attempt name; never a quality-score maximum or a per-asset arm preference.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from data_toolkit.synthetic.assembly_audit import atomic_json, sha_file

STAGES = ("assembly", "source_render", "voxelization", "reconstruction", "validation_render", "independent")
REQUIRED = {
    "assembly": {"assembled.glb", "audit.json", "atlas.json", "maps/basecolor.png", "maps/normal.png", "maps/roughness.png", "maps/metallic.png"},
    "voxelization": {"dual_grid_1024.vxz", "residual_u8_r2_rne_v1.vxz", "residual_u8_r2_rne_v1.vxz.json", "record.json"},
    "reconstruction": {"reconstructed.glb", "bake_audit.json", "record.json"},
    "independent": {"verification.json"},
    **{stage: {f"{prefix}_{mode}_{view}.png" for prefix in prefixes
               for mode in ("basecolor", "normal", "material", "normal_ts") for view in (45, 135, 225, 315)}
       for stage, prefixes in (("source_render", ("assembled",)), ("validation_render", ("assembled", "reconstructed")))},
}


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def assignment_hash(asset, manifest):
    pool = {m["material_uid"]: m["consumed_map_hashes"] for m in manifest["materials"]}
    return digest(dict(asset=asset, maps={p["material_uid"]: pool[p["material_uid"]] for p in asset["parts"]}))


def child(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    target = root / rel
    if rel.is_absolute() or ".." in rel.parts or target.is_symlink() or root not in target.resolve().parents:
        raise ValueError("unsafe artifact path: " + str(relative))
    # Directory symlinks could silently redirect a traversal even within root.
    if any(p.is_symlink() for p in [target, *target.parents] if p != root and root in p.parents):
        raise ValueError("symlinked artifact traversal")
    return target


def checked_file(root, relative, expected):
    path = child(root, relative)
    if not path.is_file() or sha_file(path) != expected:
        raise ValueError("artifact missing/corrupted: " + str(path))
    return path


def verify_candidate(run, manifest, contract_hash, asset, attempt, compatibility):
    execution_path = child(run, f"attempts/{attempt}/execution.json")
    execution = read(execution_path)
    identity = execution["identity"]
    if (compatibility.get("schema") != "curation-compatibility-v1"
            or compatibility.get("dataset_contract_sha256") != contract_hash
            or compatibility.get("execution_id") != identity
            or compatibility.get("execution_sha256") != sha_file(execution_path)
            or compatibility.get("status") != "measured-compatible"
            or not compatibility.get("evidence")):
        raise ValueError("execution lacks measured dataset compatibility")
    if execution["manifest_sha256"] != contract_hash:
        raise ValueError("foreign assignment manifest")
    for name, expected in compatibility["evidence"].items():
        checked_file(run, name, expected)
    directory = child(run, f"attempts/{attempt}/assets/{asset['uid']}")
    status = read(directory / "status.json")
    expected_identity = dict(execution=identity, uid=asset["uid"])
    if status.get("identity") != expected_identity or status.get("status") != "admitted" or not status.get("end_utc"):
        raise ValueError("partial/failed/foreign asset")
    files, receipts = {}, {}
    independent = None
    for stage in STAGES:
        receipt_path = child(directory, stage + "/complete.json")
        receipt = read(receipt_path)
        if receipt.get("identity") != expected_identity or not receipt.get("files"):
            raise ValueError("missing or foreign completion receipt")
        if not REQUIRED[stage] | {"input_identity.json"} <= set(receipt["files"]):
            raise ValueError("required artifacts absent from completion receipt: " + stage)
        base = child(directory, stage + "/" + receipt["directory"])
        for name, expected in receipt["files"].items():
            path = checked_file(base, name, expected)
            files[str(path.relative_to(run.resolve()))] = expected
        receipts[str(receipt_path.relative_to(run.resolve()))] = sha_file(receipt_path)
        if read(base / "input_identity.json") != expected_identity:
            raise ValueError("stage input identity differs")
        if stage == "assembly":
            actual = {p["part_file"]: p for p in receipt["result"]["parts"]}
            pool = {m["material_uid"]: m["consumed_map_hashes"] for m in manifest["materials"]}
            if set(actual) != {p["part_file"] for p in asset["parts"]}:
                raise ValueError("assembled original part membership differs")
            for p in asset["parts"]:
                built = actual[p["part_file"]]
                if (built["source_part_id"] != p["source_part_id"] or built["source_sha256"] != p["sha256"]
                        or built["material_id"] != p["material_uid"] or built["material_files"] != pool[p["material_uid"]]):
                    raise ValueError("assembled source/material assignment differs")
        if stage == "independent":
            independent = read(checked_file(base, "verification.json", receipt["files"]["verification.json"]))
            if independent != receipt["result"] or independent != status["stages"]["independent"]:
                raise ValueError("independent admission receipts disagree")
    if not independent.get("quality_pass") or not independent.get("source_pass") or not independent.get("ts_comparable"):
        raise ValueError("independent admission gates failed")
    rows = independent["rows"]
    if ({(r["mode"], r["view"]) for r in rows} != {(m, v) for m in ("basecolor", "normal", "material", "normal_ts") for v in (45, 135, 225, 315)}
            or len(rows) != 16 or any(r["mask_pixels"] <= 0 or (r["mode"] != "normal_ts" and not r["psnr_db"] > 28) for r in rows)):
        raise ValueError("independent fidelity rows incomplete/failed")
    if asset["variant"] != "v00":
        raise ValueError("unexpected variant")
    return dict(uid=asset["uid"], variant="v00", assignment_sha256=assignment_hash(asset, manifest),
                dataset_contract_sha256=contract_hash, execution_id=identity, attempt=attempt,
                execution_path=str(execution_path), execution_sha256=sha_file(execution_path),
                artifact_root=str(directory), artifact_hashes=files, receipt_hashes=receipts,
                status_path=str(directory / "status.json"), status_sha256=sha_file(directory / "status.json"),
                end_utc=status["end_utc"], compatibility=compatibility,
                compatibility_sha256=digest(compatibility), independent_verified=True)


def verify_adopted(run, manifest, contract_hash, record):
    asset = next((a for a in manifest["assets"] if a["uid"] == record["uid"]), None)
    if asset is None or record["assignment_sha256"] != assignment_hash(asset, manifest):
        raise ValueError("adopted assignment changed")
    current = verify_candidate(run, manifest, contract_hash, asset, record["attempt"], record["compatibility"])
    if current != record:
        raise ValueError("adopted receipt changed")


def remaining(run, selected=None):
    """Full payload verification precedes any generation subprocess decision."""
    run = Path(run).resolve()
    path = run / "inputs/frozen/manifest.json"
    manifest, contract_hash = read(path), sha_file(path)
    target = run / "adoption/adopted_assets.json"
    adopted = []
    (run / "adoption").mkdir(parents=True, exist_ok=True)
    with (run / "adoption/.registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if target.exists():
            index = read(target)
            if index.get("schema") != "curation-adoption-v1" or index.get("dataset_contract_sha256") != contract_hash:
                raise ValueError("adoption index contract changed")
            adopted = index["assets"]
            if len({r["uid"] for r in adopted}) != len(adopted):
                raise ValueError("duplicate adopted UID")
            for record in adopted:
                verify_adopted(run, manifest, contract_hash, record)
    all_ids = {a["uid"] for a in manifest["assets"]}
    selected = all_ids if selected is None else set(selected)
    if not selected <= all_ids:
        raise ValueError("continuation requests foreign geometry")
    done = {r["uid"] for r in adopted}
    return [a for a in manifest["assets"] if a["uid"] in selected-done]


def adopt(run, compatibility_paths):
    run = Path(run).resolve()
    path = run / "inputs/frozen/manifest.json"
    manifest, contract_hash = read(path), sha_file(path)
    directory = run / "adoption"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        candidates, rejected = {}, []
        previous = directory / "adopted_assets.json"
        if previous.exists():
            old = read(previous)
            if old["dataset_contract_sha256"] != contract_hash:
                raise ValueError("existing adoption contract differs")
            for r in old["assets"]:
                verify_adopted(run, manifest, contract_hash, r)
                candidates.setdefault(r["uid"], []).append(r)
        for compatibility_path in compatibility_paths:
            compatibility = read(compatibility_path)
            attempt = compatibility["attempt"]
            for asset in manifest["assets"]:
                status = run / "attempts" / attempt / "assets" / asset["uid"] / "status.json"
                if not status.exists():
                    continue
                try:
                    r = verify_candidate(run, manifest, contract_hash, asset, attempt, compatibility)
                    candidates.setdefault(asset["uid"], []).append(r)
                except (ValueError, KeyError, OSError) as error:
                    rejected.append(dict(uid=asset["uid"], attempt=attempt, reason=str(error)))
        chosen = [min(rows, key=lambda r: (r["end_utc"], r["attempt"])) for _, rows in sorted(candidates.items())]
        all_ids = {a["uid"] for a in manifest["assets"]}
        done = {r["uid"] for r in chosen}
        pending = all_ids-done
        if done & pending or done | pending != all_ids:
            raise ValueError("dataset membership partition failed")
        result = dict(schema="curation-adoption-v1", dataset_contract_sha256=contract_hash, assets=chosen,
                      representative_policy="earliest verified UTC completion; attempt name breaks ties; no score selection")
        atomic_json(previous, result)
        # All readers of this export use the registry lock above.
        for name, ids in (("adopted_uids.txt", done), ("remaining_uids.txt", pending)):
            temp = directory / (name + ".tmp")
            temp.write_text("".join(x + "\n" for x in sorted(ids)))
            temp.replace(directory / name)
        report = dict(schema="curation-adoption-report-v1", dataset_contract_sha256=contract_hash,
                      adopted=len(done), remaining=len(pending), population=len(all_ids),
                      partition_verified=True, rejected=rejected, index_sha256=sha_file(previous))
        atomic_json(directory / "adoption_report.json", report)
        atomic_json(run / "dataset/index.json", dict(schema="curated-artifact-index-v1",
                    adoption_index="../adoption/adopted_assets.json", adoption_index_sha256=sha_file(previous),
                    dataset_contract_sha256=contract_hash, unique_assets=len(done),
                    reader_contract="read explicit artifact paths and verify their hashes; preserve original execution identities; no recursive symlink traversal"))
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--compatibility", type=Path, action="append", default=[])
    p.add_argument("--dry-run-continuation", action="store_true")
    p.add_argument("--uids", type=Path)
    args = p.parse_args()
    if args.dry_run_continuation:
        pending = remaining(args.run, args.uids.read_text().splitlines() if args.uids else None)
        print(json.dumps(dict(pending=len(pending), uids=[a["uid"] for a in pending], generation_subprocesses=0)))
    else:
        print(json.dumps(adopt(args.run, args.compatibility)))
