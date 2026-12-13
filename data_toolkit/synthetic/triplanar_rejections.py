"""Persistent, material-independent geometry exclusions for triplanar curation.

Keep one shared root across variants/runs. A UID remains excluded until an explicit
versioned revalidation decision; changing material, policy or code does not retry it.
Only typed structural validation failures enter this ledger. Runtime, input and
material errors still fail the attempt, but do not blacklist geometry.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import traceback

from data_toolkit.synthetic import assembly_audit as audit
from data_toolkit.synthetic.inherited_uv_contract import policy_hash

RULE = "triplanar-geometry-rejection-v1"
SEEDS = Path(__file__).with_name("triplanar_rejection_seeds_v1.json")


class GeometryValidationError(ValueError):
    """A failed geometry/UV/frame guard, independent of the selected material."""

    def __init__(self, reason, message):
        if reason not in {"atlas_uv", "bake_tangent", "export_tangent", "glb_export"}:
            raise ValueError("unknown geometry rejection reason")
        self.reason = reason
        super().__init__(message)


class GeometryRejected(ValueError):
    def __init__(self, record, path):
        self.record, self.path = record, str(path)
        super().__init__(f"geometry {record['uid']} skipped: {record['reason']} ({path})")


def seed_records():
    data = json.loads(SEEDS.read_text())
    if data["rule"] != RULE:
        raise ValueError("geometry rejection seed rule mismatch")
    rows = {r["uid"]: r for r in data["records"]}
    if len(rows) != len(data["records"]):
        raise ValueError("duplicate geometry rejection seeds")
    return rows


@contextmanager
def guard(uid, root, source_paths, cfg, *, artifacts, implementation):
    """Lock all variants of a UID; check before material selection; retain first failure.

    fcntl locks coordinate workers sharing a filesystem with POSIX advisory locks.
    Do not use independent ledger copies for simultaneously executing variants.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", uid):
        raise ValueError("geometry rejection requires a safe mesh UID")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    locks = root / ".locks"
    locks.mkdir(exist_ok=True)
    target = root / f"{uid}.json"
    with (locks / f"{uid}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            record = json.loads(target.read_text())
            if record["uid"] != uid or record["rule"] != RULE:
                raise ValueError("geometry rejection record identity mismatch")
            raise GeometryRejected(record, target)
        seeded = seed_records().get(uid)
        if seeded is not None:
            audit.atomic_json(target, seeded)
            raise GeometryRejected(seeded, target)
        # Hash before execution: failures retain the exact source identity. No
        # materials are read here, and missing inputs cannot poison the ledger.
        sources = [dict(path=str(p), sha256=audit.sha_file(p)) for p in source_paths]
        try:
            yield
        except GeometryValidationError as error:
            # Preserve actual failing locals; no repeat assembly or altered inputs.
            # A plotting/I/O failure must not erase the original structural decision.
            try:
                from data_toolkit.synthetic.geometry_failure_evidence import capture
                evidence = capture(error, artifacts)
            except Exception:
                evidence = dict(capture_error=traceback.format_exc())
            record = dict(
                rule=RULE, uid=uid, decision="reject", reason=error.reason,
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
                source_files=sources, policy=cfg, policy_sha256=policy_hash(cfg),
                implementation_sha256=implementation,
                artifacts=str(Path(artifacts).resolve()),
                failure_evidence=evidence,
                recorded_utc=datetime.now(timezone.utc).isoformat(),
                authority="user-approved structural geometry exclusion rule 2026-09-28",
            )
            audit.atomic_json(target, record)
            raise
