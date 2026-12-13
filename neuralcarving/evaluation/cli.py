"""Evaluate supplied, paired render manifests; never infer cohort membership."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def evaluate_images(manifest):
    from eval.metrics import build_metric, composite_over, load_rgba
    from eval.metrics.normal_angular import normal_angular_stats
    if manifest["protocol"] not in ("release_opaque", "paper_table1_blend_v02"):
        raise ValueError("Explicit supported alpha protocol required")
    cohort = manifest["cohort"]
    if not cohort or len(cohort) != len(set(cohort)):
        raise ValueError("Duplicate cohort IDs")
    records = manifest["records"]
    if set(row["uid"] for row in records) != set(cohort):
        raise ValueError("Incomplete or foreign cohort")
    scorers = {name: build_metric(name) for name in ("clip_i", "lpips")}
    result = {}
    for modality in sorted({row["modality"] for row in records}):
        rows = [row for row in records if row["modality"] == modality]
        by_asset = {}
        pred_images, gt_images = [], []
        for uid in cohort:
            views = sorted((row for row in rows if row["uid"] == uid), key=lambda row: row["view"])
            if [row["view"] for row in views] != sorted(manifest["views"]) or len(views) != 4 or len(set(manifest["views"])) != 4:
                raise ValueError("Exactly four declared, unique non-conditioning views required")
            values = []
            for row in views:
                images = []
                for role in ("prediction", "reference"):
                    item = row[role]
                    if hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                        raise ValueError("Render hash mismatch")
                    images.append(load_rgba(Path(item["path"])))
                if any(image is None or image.shape != (512, 512, 4) for image in images):
                    raise ValueError("Expected complete 512x512 RGBA render pair")
                pred, gt = [composite_over(image, bg=1) for image in images]
                measured = {name: scorer.score(pred, gt_rgb=gt) for name, scorer in scorers.items()}
                if modality == "normal":
                    spaces = [row[role]["normal_colorspace"] for role in ("prediction", "reference")]
                    if any(space not in ("linear", "srgb") for space in spaces):
                        raise ValueError("Normal colorspace must come from each renderer's metadata")
                    measured.update(normal_angular_stats(*images, colorspace=spaces[0], gt_colorspace=spaces[1]))
                values.append(measured)
                pred_images.append(pred)
                gt_images.append(gt)
            by_asset[uid] = {key: float(np.mean([value[key] for value in values])) for key in values[0]}
        result[modality] = dict(per_asset=by_asset,
            equal_asset_mean={key: float(np.mean([value[key] for value in by_asset.values()]))
                              for key in next(iter(by_asset.values()))},
            pooled={name: build_metric(name).score_set(pred_images, gt_images)
                    for name in ("clip_kid", "cmmd")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    result = evaluate_images(manifest)
    with args.output.open("x") as stream:
        json.dump(dict(protocol=manifest["protocol"], cohort=manifest["cohort"], results=result), stream, indent=2)


if __name__ == "__main__":
    main()
