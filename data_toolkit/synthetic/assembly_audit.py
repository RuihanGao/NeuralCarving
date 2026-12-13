"""B2 admission evidence. Schema and CLI: _docs/blocker_fixes/B2_2026-09-18.md."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

SCHEMA = "b2-assembly-v1"


def sha_file(path):
    from data_toolkit.profile_spans import span
    with span("file.hash_read", path=str(path)) as event:
        h = hashlib.sha256()
        size, reads = 0, 0
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                size += len(block)
                reads += 1
                h.update(block)
        result = h.hexdigest()
        event.update(bytes=size, read_calls=reads+1, sha256=result)
        return result


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Strict JSON: unavailable/nonfinite measurements are null, never NaN.
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            return None
        return v

    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(clean(value), f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def glb_json(blob):
    if blob[:4] != b"glTF" or struct.unpack_from("<I", blob, 8)[0] != len(blob):
        raise ValueError("invalid/truncated GLB")
    n = struct.unpack_from("<I", blob, 12)[0]
    return json.loads(blob[20 : 20 + n])


def components(path):
    """Identity = active scene node index + mesh index + primitive index.

    Instances count separately; unreferenced mesh definitions do not. Do not use
    names (not unique), trimesh geometry count, or file count as this identity.
    Unsupported nontriangle/skinned/morphed input is rejected, never discarded.
    """
    j = glb_json(Path(path).read_bytes())
    result, visited = [], set()

    def walk(i):
        if i in visited:
            raise ValueError("duplicate/cyclic source node identity")
        visited.add(i)
        node = j["nodes"][i]
        if "skin" in node:
            raise ValueError("unsupported skinned source")
        if "mesh" in node:
            mi = node["mesh"]
            for pi, p in enumerate(j["meshes"][mi]["primitives"]):
                if p.get("mode", 4) != 4 or p.get("targets"):
                    raise ValueError("unsupported primitive mode/morph")
                attrs = p["attributes"]
                nv = j["accessors"][attrs["POSITION"]]["count"]
                ni = j["accessors"][p["indices"]]["count"] if "indices" in p else nv
                if ni == 0 or ni % 3:
                    raise ValueError("empty/invalid triangle primitive")
                uv = attrs.get("TEXCOORD_0")
                result.append(
                    dict(
                        id=f"node:{i}/mesh:{mi}/primitive:{pi}",
                        vertices=nv,
                        faces=ni // 3,
                        has_uv=uv is not None and j["accessors"][uv]["count"] == nv,
                    )
                )
        for child in node.get("children", []):
            walk(child)

    for i in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(i)
    if not result:
        raise ValueError("no active triangle primitives")
    return result


def expected_files(root, uid, inventory_path=None):
    """Use a pinned archive catalog, never infer completeness from a directory.

    PartVerse annotation labels do NOT consistently map to textured part filenames.
    """
    path = (
        Path(inventory_path)
        if inventory_path
        else Path(root) / "source_part_inventory.json"
    )
    catalog = json.loads(path.read_text())
    if catalog["schema"] != "partverse-source-inventory-v1":
        raise ValueError("unknown source inventory schema")
    files = sorted(catalog["assets"][uid])
    if not files:
        raise ValueError("empty intended part inventory")
    return files, dict(
        path=str(path),
        sha256=sha_file(path),
        complete_archive_scan=catalog.get("complete_archive_scan", False),
        source_hashes={
            name: catalog["assets"][uid][name].get("sha256") for name in files
        },
    )


def triangle_digest(mesh, export_precision=False):
    """Geometry invariant to vertex splitting/reordering by UV/normal repair."""
    vertices = np.asarray(mesh.vertices)
    if export_precision:
        vertices = vertices.astype(np.float32).astype(np.float64)
    tri = np.round(vertices[mesh.faces], 7)
    # Sort corners and faces; preserve multiplicity to expose duplicate/lost faces.
    rows = []
    for t in tri:
        rows.append(t[np.lexsort(t.T[::-1])].reshape(-1))
    a = np.asarray(rows)
    a = a[np.lexsort(a.T[::-1])]
    return hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()


def source_geometry_digest(path):
    """Independent scene walk catches a loader replacing one component by another."""
    import trimesh

    scene = trimesh.load(path, force="scene", process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        m = scene.geometry[name].copy()
        m.vertices = trimesh.transform_points(m.vertices, transform)
        meshes.append(m)
    return triangle_digest(trimesh.util.concatenate(meshes))


class Attempt:
    def __init__(self, uid, variant, root, output, expected=None):
        self.uid, self.root = uid, Path(root)
        self.sha = hashlib.sha256(f"{uid}:v{variant:02d}".encode()).hexdigest()
        self.output = Path(output)
        self.path = self.output / "assembly_audit" / f"{self.sha}.json"
        self.data = dict(
            schema=SCHEMA,
            uid=uid,
            variant=variant,
            sha256=self.sha,
            status="rejected",
            stage="inventory",
            reason="incomplete_attempt",
            parts=[],
            normalization=None,
            assembled_part_ids=[],
            override=None,
        )
        self.current = None
        self.history_path = None
        self.expected = expected

    def inventory(self):
        if self.expected is None:
            files, provenance = expected_files(self.root, self.uid)
        else:
            files = list(self.expected)
            provenance = dict(kind="explicit_expected_source_parts", files=files)
        self.data["inventory_provenance"] = provenance
        if len(files) != len(set(files)):
            raise ValueError("duplicate source part identities")
        if not files or any(Path(f).name != f or not f.endswith(".glb") for f in files):
            raise ValueError("invalid expected part inventory")
        actual = {
            p.name for p in (self.root / "textured_part_glbs" / self.uid).glob("*.glb")
        }
        self.data["unexpected_files"] = sorted(actual - set(files))
        for name in sorted(files):
            p = self.root / "textured_part_glbs" / self.uid / name
            row = dict(
                source_part_id=f"{self.uid}/{name}",
                source_path=str(p),
                part_file=name,
                material_id=None,
                outcome="pending",
                reason=None,
                stage="inventory",
                components=[],
            )
            self.data["parts"].append(row)
            try:
                row["source_sha256"] = sha_file(p)
                row["components"] = components(p)
                expected_hash = provenance.get("source_hashes", {}).get(name)
                if expected_hash is not None and row["source_sha256"] != expected_hash:
                    row.update(outcome="rejected", reason="source_hash_mismatch")
            except Exception as e:
                row.update(
                    outcome="rejected",
                    reason="source_missing" if not p.exists() else "source_invalid",
                    exception=f"{type(e).__name__}: {e}",
                )
        if self.data["unexpected_files"]:
            raise ValueError(
                "unexpected source files: " + str(self.data["unexpected_files"])
            )

    def stage(self, name, part=None):
        self.data["stage"] = name
        self.current = part
        if part is not None:
            part["stage"] = name

    def reject(self, reason, exception=None):
        row = self.current if self.current is not None else self.data
        row.update(outcome="rejected", reason=reason)
        if exception is not None:
            row["exception"] = f"{type(exception).__name__}: {exception}"

    def checkpoint(self):
        if self.history_path is None:
            history = self.output / "assembly_attempts" / self.sha
            history.mkdir(parents=True, exist_ok=True)
            self.history_path = (
                history / f"{len(list(history.glob('*.json'))):06d}.json"
            )
        self.data["source_part_count"] = len(self.data["parts"])
        self.data["source_component_count"] = sum(
            len(p["components"]) for p in self.data["parts"]
        )
        self.data["assembled_part_count"] = len(self.data["assembled_part_ids"])
        atomic_json(self.history_path, self.data)
        atomic_json(self.path, self.data)

    def finish(self, record=None):
        accepted = record is not None
        pending = self.data.get("pending_review", False) and not accepted
        self.data["status"] = "accepted" if accepted else "pending_review" if pending else "rejected"
        if accepted:
            self.data["reason"] = "complete"
        for p in self.data["parts"]:
            if p["outcome"] in ("pending", "prepared"):
                p["outcome"] = "accepted" if accepted else "pending_review" if pending else "asset_rejected"
                p["reason"] = "complete" if accepted else "render_evidence_required" if pending else "whole_asset_rejected"
        for p in self.data["parts"]:
            for c in p["components"]:
                c.update(
                    source_component_id=p["source_part_id"] + "#" + c["id"],
                    outcome=p["outcome"],
                    reason=p["reason"],
                    stage=p["stage"],
                )
        self.data["record"] = record
        self.checkpoint()


def verify_export(blob, parts):
    j = glb_json(blob)
    # Follow active instances, not mesh definitions. Duplicate instances must fail.
    exported = components_from_export(j)
    expected = {p["source_part_id"]: p for p in parts}
    ids = [x["source_part_id"] for x in exported]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"export part identity mismatch: {ids}")
    for x in exported:
        p = expected[x["source_part_id"]]
        if x["source_component_ids"] != [c["id"] for c in p["components"]]:
            raise ValueError("export component identity mismatch")
        if (
            x["faces"] != p["assembled_faces"]
            or x["vertices"] != p["assembled_vertices"]
        ):
            raise ValueError("export geometry count mismatch")
    import io
    import trimesh

    scene = trimesh.load(
        io.BytesIO(blob), file_type="glb", force="scene", process=False
    )
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        m = scene.geometry[name]
        p = expected[m.metadata["source_part_id"]]
        m.vertices = trimesh.transform_points(m.vertices, transform)
        if triangle_digest(m, export_precision=True) != p["export_geometry_sha256"]:
            raise ValueError("export triangle geometry mismatch")
    return ids


def components_from_export(j):
    out, seen = [], set()

    def walk(i):
        if i in seen:
            raise ValueError("duplicate export node")
        seen.add(i)
        n = j["nodes"][i]
        if "mesh" in n:
            m = j["meshes"][n["mesh"]]
            e = m.get("extras", {})
            out.append(
                dict(
                    source_part_id=e["source_part_id"],
                    source_component_ids=e["source_component_ids"],
                    vertices=sum(
                        j["accessors"][p["attributes"]["POSITION"]]["count"]
                        for p in m["primitives"]
                    ),
                    faces=sum(
                        j["accessors"][p["indices"]]["count"] // 3
                        for p in m["primitives"]
                    ),
                )
            )
        for c in n.get("children", []):
            walk(c)

    for i in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(i)
    return out


def report(root, expected_shas=None, check_metadata=True):
    root = Path(root)
    rows = [
        json.loads(p.read_text())
        for p in sorted((root / "assembly_audit").glob("*.json"))
    ]
    errors, reasons, part_reasons, queue = [], Counter(), Counter(), []
    accepted = 0
    for r in rows:
        sha = r["sha256"]
        reasons[r["reason"]] += 1
        ids = [p["source_part_id"] for p in r["parts"]]
        if len(ids) != len(set(ids)) or len(ids) != r["source_part_count"]:
            errors.append(f"{sha}: source identity/count mismatch")
        for p in r["parts"]:
            part_reasons[p["reason"]] += 1
            if p["outcome"] not in ("accepted", "rejected", "asset_rejected", "pending_review"):
                errors.append(f"{sha}: unterminated part")
        component_ids = [
            p["source_part_id"] + "/" + c["id"]
            for p in r["parts"]
            for c in p["components"]
        ]
        if (
            len(component_ids) != len(set(component_ids))
            or len(component_ids) != r["source_component_count"]
        ):
            errors.append(f"{sha}: component identity/count mismatch")
        if r["schema"] != SCHEMA:
            errors.append(f"{sha}: schema mismatch")
        if r["status"] == "accepted":
            accepted += 1
            try:
                raw = root / "raw" / f"{sha}.glb"
                if sha_file(raw) != r["output_sha256"]:
                    raise ValueError("output hash mismatch")
                norm = r["normalization"]
                if (
                    not norm
                    or not norm["complete"]
                    or set(norm["source_part_ids"]) != set(ids)
                    or not np.isfinite(norm["scale"])
                    or norm["scale"] <= 0
                ):
                    raise ValueError("normalization provenance mismatch")
                found = verify_export(raw.read_bytes(), r["parts"])
                if r.get("uv_policy") in ("inherited", "xatlas_regenerated", "xatlas_triplanar_baked"):
                    strict_admission(raw)
                if (
                    set(found) != set(ids)
                    or r["assembled_part_ids"] != found
                    or r["assembled_part_count"] != len(found)
                    or r["record"]["num_parts"] != len(ids)
                    or any(p["outcome"] != "accepted" for p in r["parts"])
                ):
                    raise ValueError("accepted identity/count/outcome mismatch")
            except Exception as e:
                errors.append(f"{sha}: {e}")
        elif r["status"] not in ("rejected", "pending_review"):
            errors.append(f"{sha}: nonterminal attempt")
        if r["status"] == "rejected":
            queue.append(
                dict(
                    sha256=sha,
                    uid=r["uid"],
                    reason=r["reason"],
                    part_reasons={p["source_part_id"]: p["reason"] for p in r["parts"]},
                    required_evidence=["silhouette", "world_normal"],
                    override=None,
                )
            )
    history = [
        json.loads(p.read_text())
        for p in sorted((root / "assembly_attempts").glob("*/*.json"))
    ]
    execution_totals = Counter(r["status"] for r in history)
    if execution_totals.get("running", 0):
        errors.append("interrupted/nonterminal execution records remain")
    shas = [r["sha256"] for r in rows]
    if expected_shas is not None and set(shas) != set(expected_shas):
        errors.append("attempt inventory differs from requested job manifest")
    known = {r["sha256"] for r in rows if r["status"] == "accepted"}
    if check_metadata and (root / "metadata.csv").exists():
        import csv

        with open(root / "metadata.csv") as f:
            metadata = list(csv.DictReader(f))
        meta_ids = [r["sha256"] for r in metadata]
        if len(meta_ids) != len(set(meta_ids)) or set(meta_ids) != known:
            errors.append("metadata admission set differs from accepted audits")
        by_sha = {r["sha256"]: r for r in rows}
        for r in metadata:
            if (
                r["sha256"] in known
                and int(r["num_parts"]) != by_sha[r["sha256"]]["source_part_count"]
            ):
                errors.append("metadata part count differs from audit: " + r["sha256"])
    orphan = sorted(p.stem for p in (root / "raw").glob("*.glb") if p.stem not in known)
    if orphan:
        errors.append(f"unaccepted raw artifacts: {orphan}")
    return dict(
        schema=SCHEMA,
        attempted=len(rows),
        accepted=accepted,
        rejected=sum(r["status"] == "rejected" for r in rows),
        pending_review=sum(r["status"] == "pending_review" for r in rows),
        attempt_reason_totals=dict(sorted(reasons.items())),
        part_reason_totals=dict(sorted(part_reasons.items())),
        errors=errors,
        changed_asset_queue=queue,
        executions=len(history),
        execution_status_totals=dict(sorted(execution_totals.items())),
        execution_reason_totals=dict(
            sorted(Counter(r["reason"] for r in history).items())
        ),
    )



def strict_admission(raw):
    """Validate strict membership without changing source pools or audit records."""
    from data_toolkit.synthetic.inherited_uv_assemble import implementation_hashes
    from data_toolkit.synthetic.inherited_uv_glb import validate
    raw = Path(raw)
    r = json.loads((raw.parent.parent / 'assembly_audit' / (raw.stem+'.json')).read_text())
    if (r['status'] != 'accepted' or r.get('uv_policy') not in ('inherited', 'xatlas_regenerated', 'xatlas_triplanar_baked')
            or sha_file(raw) != r['output_sha256']):
        raise ValueError('not an accepted strict artifact')
    verify_export(raw.read_bytes(), r['parts'])
    if r['uv_policy'] == 'xatlas_triplanar_baked':
        from data_toolkit.synthetic.triplanar_assemble import admission
        return admission(raw, r)
    if r['uv_policy'] == 'xatlas_regenerated':
        from data_toolkit.synthetic.xatlas_uv_assemble import implementation_hashes, validate_evidence
        from data_toolkit.synthetic.xatlas_uv_unwrap import load_policy as xatlas_policy
        if r['xatlas_uv_policy'] != xatlas_policy():
            raise ValueError('stale regenerated policy')
        ids = [p['source_part_id'] for p in r['parts']]
        if len(ids) != len(set(ids)) or r.get('source_part_count') != len(ids) or set(r['normalization'].get('source_part_ids', [])) != set(ids):
            raise ValueError('strict source part inventory mismatch')
        inventory = r['inventory_provenance']
        if 'path' in inventory:
            if sha_file(inventory['path']) != inventory['sha256']:
                raise ValueError('stale source inventory')
            expected = set(json.loads(Path(inventory['path']).read_text())['assets'][r['uid']])
        else:
            expected = set(inventory['files'])
        if expected != {p['part_file'] for p in r['parts']}:
            raise ValueError('strict source part inventory mismatch')
        for part in r['parts']:
            if sha_file(part['source_path']) != part['source_sha256']:
                raise ValueError('stale strict source')
            for name, digest in part['material_files'].items():
                if sha_file(Path(part['material_directory']) / name) != digest:
                    raise ValueError('stale strict material')
        validate(raw.read_bytes(), policy=r['xatlas_uv_policy'])
        validate_evidence(r['render_evidence'], r['output_sha256'], r['xatlas_uv_policy'], implementation_hashes())
        if set(r['render_evidence']['part_visibility']) != {p['source_part_id'] for p in r['parts']}:
            raise ValueError('render part inventory mismatch')
        return r
    validate(raw.read_bytes(), policy=r['inherited_uv_policy'])
    # Embedded evidence is revalidated using the same pure validator as admission.
    from data_toolkit.synthetic.inherited_uv_assemble import validate_evidence
    validate_evidence(r['render_evidence'], r['output_sha256'], r['inherited_uv_policy'], implementation_hashes())
    return r

def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--expected_shas", help="one attempted asset SHA per line")
    args = ap.parse_args()
    expected = (
        Path(args.expected_shas).read_text().splitlines()
        if args.expected_shas
        else None
    )
    result = report(args.root, expected)
    atomic_json(args.output, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "changed_asset_queue"}, indent=2
        )
    )
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
