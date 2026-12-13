"""NUS v0: Raw normal-map amplitude, coverage and periodic multiscale structure.

CLI stages are deliberately separate: sample, raw, calibrate, normalize.
Existing outputs are never overwritten. Calibration is an explicit, hashed
artifact; normalization never refits it. See the dated NUS execution plan.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import subprocess

import numpy as np
import PIL
from PIL import Image
import scipy
from scipy.ndimage import gaussian_filter, map_coordinates

CONFIG_PATH = Path(__file__).with_name("material_nus_v0.json")
BANDS = {"minimum texture (flat)": 5, "moderate texture": 10, "maximum texture": 10}
PRIOR_VERSION = "r1-green-up-2026-09-15"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    # Exclusive creation protects frozen selections/calibrations/results.
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def save_csv(path, rows):
    flat = [{k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
             for k, v in row.items()} for row in rows]
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
        writer.writeheader()
        writer.writerows(flat)


def load_config(path=CONFIG_PATH):
    config = json.loads(Path(path).read_text())
    validate_config(config)
    return config


def validate_config(c):
    def weights(values):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all() or (a < 0).any() or not np.isclose(a.sum(), 1, atol=1e-12, rtol=0):
            raise ValueError("Weights must be finite, nonnegative and sum to one")
    weights([c["weights"][k] for k in ("B", "C", "D")])
    weights([c["B"]["median_weight"], c["B"]["p90_weight"]])
    weights(c["C"]["threshold_weights"])
    weights(c["D"]["band_weights"])
    for key in ("B", "D"):
        lo, hi = c[key]["normalization_percentiles"]
        if not 0 <= lo < hi <= 100:
            raise ValueError("Invalid normalization percentiles")
    thresholds = np.asarray(c["C"]["angle_thresholds_deg"], dtype=float)
    sigmas = np.asarray(c["D"]["gaussian_sigmas_px"], dtype=float)
    if (len(thresholds) != len(c["C"]["threshold_weights"]) or not np.isfinite(thresholds).all()
            or (thresholds < 0).any() or (thresholds > 180).any() or (np.diff(thresholds) <= 0).any()):
        raise ValueError("Invalid coverage thresholds")
    if (len(sigmas) != len(c["D"]["band_weights"]) + 1 or not np.isfinite(sigmas).all()
            or (sigmas <= 0).any() or (np.diff(sigmas) <= 0).any()):
        raise ValueError("Invalid Gaussian scales")
    if (type(c["canonical_resolution"]) is not int or c["canonical_resolution"] < 2
            or c["D"]["boundary_mode"] != "wrap"
            or c["decode"] != "raw_rgb_to_unit_vector"
            or c["resize"] != "bilinear_vector_channels_then_renormalize"):
        raise ValueError("Unsupported preprocessing contract")
    for value in (c["eps"], c["normalization_epsilon"], c["D"]["gaussian_truncate"]):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Invalid numerical tolerance or Gaussian truncation")


def unit_vectors(n, eps):
    n = np.asarray(n, dtype=np.float64)
    if n.ndim != 3 or n.shape[-1] != 3 or min(n.shape[:2]) < 2 or not np.isfinite(n).all():
        raise ValueError("Expected a finite H x W x 3 normal field, at least 2 x 2")
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    if (length < eps).any():
        raise ValueError("Degenerate normal vector; validity gate required")
    # A lower bound avoids biasing an exact unit +Z normal away from zero degrees.
    return n / np.maximum(length, eps)


def canonical_normals(rgb, config):
    """Decode normalized Raw RGB, normalize, bilinearly resize vectors, normalize.

    Pixel centers and periodic boundaries are explicit. Filtering never happens
    in display/sRGB space. No convention inference or green-channel flip.
    """
    a = np.asarray(rgb, dtype=np.float64)
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("RGB must contain finite Raw samples in [0, 1]")
    n = unit_vectors(2 * a - 1, config["eps"])
    size = config["canonical_resolution"]
    if n.shape[:2] != (size, size):
        y = (np.arange(size) + 0.5) * n.shape[0] / size - 0.5
        x = (np.arange(size) + 0.5) * n.shape[1] / size - 0.5
        coords = np.meshgrid(y, x, indexing="ij")
        n = np.stack([map_coordinates(n[..., k], coords, order=1, mode="grid-wrap",
                                      prefilter=False) for k in range(3)], axis=-1)
        n = unit_vectors(n, config["eps"])
    return n


def raw_metrics(normals, config):
    """Measure unit vector normals; callers must canonicalize image inputs first."""
    n = unit_vectors(normals, config["eps"])
    theta = np.degrees(np.arccos(np.clip(n[..., 2], -1, 1)))
    median, p90 = float(np.median(theta)), float(np.percentile(theta, 90))
    result = {"nus_version": config["nus_version"], "config_hash": digest(config),
              "median_angle_deg": median, "p90_angle_deg": p90,
              "B_raw_deg": config["B"]["median_weight"] * median + config["B"]["p90_weight"] * p90}
    coverages = [float(np.mean(theta > t)) for t in config["C"]["angle_thresholds_deg"]]
    result.update({f"C{t:g}": v for t, v in zip(config["C"]["angle_thresholds_deg"], coverages)})
    result["C"] = float(np.clip(np.dot(coverages, config["C"]["threshold_weights"]), 0, 1))
    sigmas = config["D"]["gaussian_sigmas_px"]
    bands = {}
    previous = None
    for i, sigma in enumerate(sigmas):
        # Sigma zero on the channel axis prevents mixing X and Y.
        current = gaussian_filter(n[..., :2], sigma=(sigma, sigma, 0),
                                  mode=config["D"]["boundary_mode"],
                                  truncate=config["D"]["gaussian_truncate"])
        if previous is not None:
            bands[f"{sigmas[i - 1]:g}_{sigma:g}"] = float(np.linalg.norm(previous - current, axis=-1).mean())
        previous = current
    result["D_band_energy"] = bands
    result["D_raw"] = float(np.dot(list(bands.values()), config["D"]["band_weights"]))
    return result


def validate_raw(rows, config):
    if not rows:
        raise ValueError("Cannot score or calibrate an empty pool")
    seen = set()
    for r in rows:
        uid = r["material_uid"]
        if uid in seen or r["config_hash"] != digest(config):
            raise ValueError("Duplicate material or incompatible raw metric configuration")
        seen.add(uid)
        if (not all(np.isfinite(r[k]) and r[k] >= 0 for k in ("B_raw_deg", "C", "D_raw"))
                or r["C"] > 1):
            raise ValueError("Invalid raw metrics")


def calibrate(rows, config, scope):
    validate_raw(rows, config)
    result = {"nus_version": config["nus_version"], "config_hash": digest(config),
              "scope": scope, "material_count": len(rows),
              "material_uids": sorted(r["material_uid"] for r in rows),
              "raw_metrics_hash": digest(rows), "percentile_method": "linear"}
    for key, column in (("B", "B_raw_deg"), ("D", "D_raw")):
        low, high = np.percentile([r[column] for r in rows], config[key]["normalization_percentiles"])
        result[key] = {"percentiles": config[key]["normalization_percentiles"],
                       "low": float(low), "high": float(high),
                       "degenerate": bool(high - low < config["normalization_epsilon"])}
    result["normalization_stats_id"] = digest(result)
    return result


def normalize(rows, config, stats):
    validate_raw(rows, config)
    body = {k: v for k, v in stats.items() if k != "normalization_stats_id"}
    if stats["config_hash"] != digest(config) or digest(body) != stats["normalization_stats_id"]:
        raise ValueError("Incompatible or modified calibration; explicitly create a new calibration")
    output = []
    for r in rows:
        item = dict(r, normalization_stats_id=stats["normalization_stats_id"])
        for key, column in (("B", "B_raw_deg"), ("D", "D_raw")):
            low, high = stats[key]["low"], stats[key]["high"]
            if not np.isfinite([low, high]).all() or high < low:
                raise ValueError("Invalid calibration endpoints")
            item[key] = 0.0 if high - low < config["normalization_epsilon"] else float(
                np.clip((r[column] - low) / (high - low), 0, 1))
        item["NUS"] = float(np.clip(sum(config["weights"][k] * item[k] for k in ("B", "C", "D")), 0, 1))
        output.append(item)
    return output


def check_uid(uid):
    p = PurePosixPath(uid)
    if len(p.parts) != 2 or p.is_absolute() or ".." in p.parts or "\\" in uid:
        raise ValueError(f"Invalid split-qualified material ID: {uid}")


def select_sample(table, root, seed, counts=None):
    """Hash-order sampling; log every exclusion before selecting, never replace failures."""
    counts = BANDS if counts is None else counts
    with Path(table).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    candidates, excluded, seen = [], [], set()
    for r in rows:
        uid = r["material_uid"]
        check_uid(uid)
        if uid in seen:
            raise ValueError(f"Duplicate source ID: {uid}")
        seen.add(uid)
        if r["plausibility_version"] != PRIOR_VERSION:
            raise ValueError(f"Unresolved validity/convention provenance: {uid}")
        reasons = []
        if r["plausible"] != "True":
            reasons.append("prior_validity_reject: " + r["reject_reasons"])
        if r["execution_status"] != "ok" or r["input_status"] != "resolved" or r["required_maps_complete"] != "True":
            reasons.append("archived_inputs_unresolved")
        if r["band"] not in counts:
            reasons.append("unrequested_richness_band")
        for kind in ("normal", "basecolor"):
            if not (Path(root) / uid / f"{kind}.png").is_file():
                reasons.append(f"local_{kind}_missing")
        if reasons:
            excluded.append({"material_uid": uid, "band": r["band"], "reasons": reasons})
        else:
            candidates.append(r)
    selected = []
    for band, count in counts.items():
        population = sorted([r for r in candidates if r["band"] == band],
                            key=lambda r: hashlib.sha256(f"{seed}:{r['material_uid']}".encode()).hexdigest())
        if len(population) < count:
            raise ValueError(f"Insufficient eligible maps in {band}")
        selected.extend(population[:count])
    return {"schema": "nus-selection-v1", "seed": seed,
            "method": "lowest SHA256(seed:material_uid) per original richness band",
            "source_table": str(Path(table).resolve()), "source_table_sha256": sha256(table),
            "source_count": len(rows), "root": str(Path(root).resolve()),
            "eligibility": "archived R1 validity/convention pass, resolved inputs, local normal and basecolor present; no isotropy cutoff",
            "requested_counts": counts, "eligible_counts": dict(Counter(r["band"] for r in candidates)),
            "excluded": excluded, "selected": selected}


def read_normal(path, expected_hash):
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_hash:
        raise ValueError(f"Normal changed since validity/convention gate: {path}")
    with Image.open(io.BytesIO(data)) as im:
        # Pillow silently requantizes RGB16 PNGs. Fail closed, never score that conversion.
        if im.format != "PNG" or data[24] != 8 or im.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected archived RGB/RGBA 8-bit PNG, got {im.format}/{im.mode}: {path}")
        rgb = np.asarray(im)[..., :3].astype(np.float64) / 255.0
        meta = {"normal_path": str(Path(path).resolve()), "normal_sha256": actual,
                "source_resolution": list(im.size), "source_mode": im.mode,
                "input_color_handling": "Raw bytes; no gamma, ICC, sRGB or convention transform"}
    return rgb, meta


def compute_raw(selection, config):
    root = Path(selection["root"])
    rows = []
    for i, r in enumerate(selection["selected"]):
        uid = r["material_uid"]
        check_uid(uid)
        if r["plausible"] != "True" or r["plausibility_version"] != PRIOR_VERSION:
            raise ValueError(f"Missing prior validity/convention gate: {uid}")
        rgb, meta = read_normal(root / uid / "normal.png", r["normal_sha256"])
        result = raw_metrics(canonical_normals(rgb, config), config)
        result.update(meta, material_uid=uid, material_id=r["material_id"],
                      category=r["category"], richness_band=r["band"],
                      texture_richness=float(r["texture_richness"]),
                      validity_version=r["plausibility_version"],
                      prior_reject_reasons=r["reject_reasons"], selection_hash=digest(selection))
        rows.append(result)
        print(f"{i + 1}/{len(selection['selected'])} {uid}: B_raw={result['B_raw_deg']:.5f} C={result['C']:.5f} D_raw={result['D_raw']:.7f}", flush=True)
    validate_raw(rows, config)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    sample = subs.add_parser("sample")
    sample.add_argument("--table", type=Path, required=True)
    sample.add_argument("--root", type=Path, required=True)
    sample.add_argument("--seed", type=int, default=20261008)
    sample.add_argument("--out", type=Path, required=True)
    raw = subs.add_parser("raw")
    raw.add_argument("--selection", type=Path, required=True)
    raw.add_argument("--out", type=Path, required=True)
    cal = subs.add_parser("calibrate")
    cal.add_argument("--raw", type=Path, required=True)
    cal.add_argument("--scope", required=True, help="Explicit calibration pool, e.g. pilot25-provisional")
    cal.add_argument("--out", type=Path, required=True)
    norm = subs.add_parser("normalize")
    norm.add_argument("--raw", type=Path, required=True)
    norm.add_argument("--stats", type=Path, required=True)
    norm.add_argument("--out", type=Path, required=True)
    for p in (raw, cal, norm):
        p.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    if args.stage == "sample":
        save_json(args.out, select_sample(args.table, args.root, args.seed))
        return
    config = load_config(args.config)
    if args.stage == "raw":
        args.out.mkdir(parents=True, exist_ok=False)
        selection = json.loads(args.selection.read_text())
        save_json(args.out / "config.json", config)
        save_json(args.out / "selection.json", selection)
        manifest = {"code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "implementation_sha256": sha256(__file__), "config_hash": digest(config),
                    "selection_hash": digest(selection),
                    "packages": {"python": platform.python_version(), "numpy": np.__version__,
                                 "scipy": scipy.__version__, "Pillow": PIL.__version__}}
        save_json(args.out / "run_manifest.json", manifest)
        rows = compute_raw(selection, config)
        save_json(args.out / "raw.json", rows)
        save_csv(args.out / "raw.csv", rows)
    elif args.stage == "calibrate":
        save_json(args.out, calibrate(json.loads(args.raw.read_text()), config, args.scope))
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        stats = json.loads(args.stats.read_text())
        rows = normalize(json.loads(args.raw.read_text()), config, stats)
        save_json(args.out / "scores.json", rows)
        save_csv(args.out / "scores.csv", rows)
        save_json(args.out / "normalization.json", stats)
        save_json(args.out / "config.json", config)


if __name__ == "__main__":
    main()
