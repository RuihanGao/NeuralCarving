"""Render fresh inherited-UV controls/candidates, then record explicit visual review.

render never admits an asset. review requires a named reviewer and verdict after
inspecting the generated directional/material sheets and part boundary overlays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_toolkit.synthetic import assembly_audit as audit
from data_toolkit.synthetic import inherited_uv_contract as contract
from data_toolkit.synthetic.inherited_uv_assemble import implementation_hashes
from data_toolkit.synthetic.inherited_uv_fixture import analytic, directional
from data_toolkit.synthetic.inherited_uv_glb import validate, unpack, active_primitives


def evaluate(report, out):
    measurements = []
    artifacts = {}
    part_visibility = {}
    for row in report["rows"]:
        p = Path(row["path"])
        artifacts[str(p)] = audit.sha_file(p)
        rgba = np.array(Image.open(p).convert("RGBA"))
        mask = rgba[..., 3] > 250
        if mask.sum() < 20 or not np.any(rgba[mask, :3] > 0):
            raise ValueError("empty/black render: " + row["name"])
        if row["mode"] == "parts":
            for name, rgb in row["part_labels"].items():
                count = int(
                    np.sum(
                        mask
                        & np.all(np.abs(rgba[..., :3].astype(int) - rgb) <= 1, axis=-1)
                    )
                )
                part_visibility[name] = part_visibility.get(name, 0) + count
        if row["mode"] == "normal":
            # Interior only: remove antialiasing/background mixtures.
            mask = (
                np.array(
                    Image.fromarray(mask.astype("uint8") * 255).filter(
                        ImageFilter.MinFilter(3)
                    )
                )
                > 0
            )
            n = rgba[mask, :3].astype(float) / 255 * 2 - 1
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            angle = np.degrees(
                np.arccos(np.clip(n @ np.array(row["expected_world"]), -1, 1))
            )
            mean = float(angle.mean())
            passed = mean > 10 if row["negative"] else mean < 2
            measurements.append(
                dict(
                    name=row["name"],
                    mean_angle_deg=mean,
                    expected_negative=row["negative"],
                    pass_control=passed,
                )
            )
    if len(measurements) != 9 or not all(x["pass_control"] for x in measurements):
        raise ValueError("analytic positive/negative gate failed: " + str(measurements))
    for yaw in (45, 135, 225, 315):
        part = out / f"parts_{yaw}.png"
        if not part.exists():
            continue
        ids = np.array(Image.open(part).convert("RGBA"))
        row = next(r for r in report["rows"] if r["name"] == f"parts_{yaw}")
        palette = np.array(list(row["part_labels"].values()))
        distance = np.sum(
            (ids[..., :3].astype(float)[..., None, :] - palette) ** 2, axis=-1
        )
        labels = np.argmin(distance, axis=-1) + 1
        labels[ids[..., 3] < 128] = 0
        edge = np.zeros(labels.shape, bool)
        edge[1:] |= labels[1:] != labels[:-1]
        edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
        for mode in ("directional", "material"):
            src = Image.open(out / f"{mode}_{yaw}.png").convert("RGB")
            arr = np.array(src)
            arr[edge] = [255, 0, 255]
            overlay = out / f"{mode}_{yaw}_boundaries.png"
            Image.fromarray(arr).save(overlay)
            artifacts[str(overlay)] = audit.sha_file(overlay)
    for mode in ("analytic", "directional", "material"):
        paths = (
            [Path(r["path"]) for r in report["rows"] if r["mode"] == "normal"]
            if mode == "analytic"
            else sorted(out.glob(f"{mode}_*_boundaries.png"))
        )
        if not paths:
            continue
        panels = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            panel = Image.new("RGB", (im.width, im.height + 28), "white")
            panel.paste(im, (0, 28))
            ImageDraw.Draw(panel).text((3, 5), p.stem, fill="black")
            panels.append(panel)
        sheet = Image.new(
            "RGB", (panels[0].width * len(panels), panels[0].height), "white"
        )
        for i, panel in enumerate(panels):
            sheet.paste(panel, (i * panel.width, 0))
        p = out / (mode + "_sheet.png")
        sheet.save(p)
        artifacts[str(p)] = audit.sha_file(p)
    return measurements, artifacts, part_visibility


def render(args):
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("fresh render output required")
    out.mkdir(parents=True, exist_ok=True)
    from data_toolkit.synthetic.strict_uv_policy import policy_for_glb
    regenerated = bool(args.source and policy_for_glb(Path(args.source).read_bytes()).get('uv_policy') == 'xatlas_regenerated')
    hashes = implementation_hashes
    if regenerated:
        from data_toolkit.synthetic.xatlas_uv_assemble import implementation_hashes as hashes
    implementation_before = hashes()
    source_hash_before = audit.sha_file(args.source) if args.source else None
    jobs = analytic(out / "fixtures")
    if args.source:
        source = Path(args.source).resolve()
        validate(source.read_bytes(), policy=policy_for_glb(source.read_bytes()))
        source_json, _ = unpack(source.read_bytes())
        part_names = {
            mesh["name"]: mesh["extras"]["source_part_id"]
            for mesh, _ in active_primitives(source_json)
        }
        color, normal = directional()
        color.save(out / "directional_color.png")
        normal.save(out / "directional_normal.png")
        for yaw in (45, 135, 225, 315):
            for mode in ("material", "directional", "parts"):
                jobs.append(
                    dict(
                        name=f"{mode}_{yaw}",
                        mode=mode,
                        yaw=yaw,
                        source=str(source),
                        colors=[
                            str(out / "directional_color.png"),
                            str(out / "directional_normal.png"),
                        ],
                    )
                )
    jobpath = out / "jobs.json"
    audit.atomic_json(jobpath, jobs)
    script = ROOT / "tools/validation/inherited_uv_blender.py"
    command = [
        args.blender,
        "-b",
        "--factory-startup",
        "-t",
        "4",
        "--python",
        str(script),
        "--",
        "--jobs",
        str(jobpath),
        "--out",
        str(out),
        "--resolution",
        str(args.resolution),
    ]
    instrument = dict(blender_path=args.blender)
    if args.docker_image:
        digest = subprocess.check_output(
            ["docker", "image", "inspect", args.docker_image, "--format", "{{.Id}}"],
            text=True,
        ).strip()
        command = (
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{ROOT}:{ROOT}:ro",
                "-v",
                f"{out}:{out}",
                "-e",
                "OCIO=/opt/blender/4.5/datafiles/colormanagement/config.ocio",
            ]
            + (
                ["-v", f"{source.parent}:{source.parent}:ro"]
                if args.source and not source.is_relative_to(ROOT)
                else []
            )
            + ["--entrypoint", args.blender, args.docker_image]
            + command[1:]
        )
        instrument["docker_image_id"] = digest
    else:
        instrument["blender_sha256"] = audit.sha_file(args.blender)
    with open(out / "blender.log", "w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((out / "blender_report.json").read_text())
    measurements, artifacts, visibility = evaluate(report, out)
    if args.source and any(visibility.get(name, 0) < 20 for name in part_names):
        raise ValueError(
            "insufficient per-part visual coverage; supply additional views or isolated part renders: "
            + str(visibility)
        )
    for p in (jobpath, out / "blender_report.json", out / "blender.log"):
        artifacts[str(p)] = audit.sha_file(p)
    cfg = policy_for_glb(Path(args.source).read_bytes()) if regenerated else contract.load_policy(args.policy)
    if hashes() != implementation_before or (
        args.source and audit.sha_file(source) != source_hash_before
    ):
        raise ValueError("inputs or implementation changed during rendering")
    result = dict(
        schema="inherited-uv-render-v1",
        source_sha256=audit.sha_file(source) if args.source else None,
        policy_sha256=contract.policy_hash(cfg),
        implementation_sha256=implementation_before,
        normal_fixture_pass=True,
        blender_version=report["blender_version"],
        instrument_sha256=hashlib.sha256(
            json.dumps(
                dict(
                    instrument,
                    ocio=report["ocio_sha256"],
                    build=report["blender_build_hash"],
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        coverage=["analytic", "directional", "material", "part_boundaries"]
        if args.source
        else ["analytic"],
        part_visibility={part_names[k]: visibility[k] for k in part_names}
        if args.source
        else {},
        measurements=measurements,
        artifacts=artifacts,
        visual_review=dict(verdict="pending"),
    )
    if regenerated:
        from data_toolkit.synthetic.xatlas_uv_unwrap import instrument as xatlas_instrument
        result.update(uv_policy='xatlas_regenerated', xatlas_instrument=xatlas_instrument())
    audit.atomic_json(out / "evidence.json", result)
    print(out / "evidence.json")


def review(args):
    p = Path(args.evidence)
    e = json.loads(p.read_text())
    hashes = implementation_hashes
    if e.get('uv_policy') == 'xatlas_regenerated':
        from data_toolkit.synthetic.xatlas_uv_assemble import implementation_hashes as hashes
    if e["implementation_sha256"] != hashes():
        raise ValueError("implementation changed; rerender")
    if not e["normal_fixture_pass"] or not e["source_sha256"]:
        raise ValueError("missing successful candidate render")
    for path, digest in e["artifacts"].items():
        if audit.sha_file(path) != digest:
            raise ValueError("render artifact changed")
    e["visual_review"] = dict(
        verdict=args.verdict, reviewer=args.reviewer, notes=args.notes
    )
    audit.atomic_json(args.output, e)


def main():
    ap = argparse.ArgumentParser(__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--source")
    r.add_argument("--out", required=True)
    r.add_argument("--policy")
    r.add_argument("--blender", default=os.environ.get("BLENDER_PATH", ""))
    r.add_argument("--docker-image")
    r.add_argument("--resolution", type=int, default=128)
    v = sub.add_parser("review")
    v.add_argument("--evidence", required=True)
    v.add_argument("--output", required=True)
    v.add_argument("--verdict", choices=["pass", "fail"], required=True)
    v.add_argument("--reviewer", required=True)
    v.add_argument("--notes", required=True)
    args = ap.parse_args()
    render(args) if args.cmd == "render" else review(args)


if __name__ == "__main__":
    main()
