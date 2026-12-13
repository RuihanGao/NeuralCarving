"""Deterministic assignments and geometry filtering; never mutates source pools."""
import hashlib
import math

SEED = 20260929


def key(value, seed=SEED):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()

def balanced_assign(assets, materials, seed=SEED):
    """A seeded cyclic deck gives every material floor/ceil(N/P) part draws.

    Freeze once; later failures only mark outcomes and never rerun this function.
    Input order cannot change the output, and each geometry has exactly v00.
    """
    ids = sorted(materials, key=lambda x: (key("material:" + x, seed), x))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("empty or duplicate material execution pool")
    if len({a['uid'] for a in assets}) != len(assets):
        raise ValueError("duplicate geometry")
    result, offset = [], 0
    for a in sorted(assets, key=lambda x: (key("geometry:" + x["uid"], seed), x["uid"])):
        parts = sorted(a["parts"], key=lambda p: p["part_file"])
        if not parts or len({p["part_file"] for p in parts}) != len(parts):
            raise ValueError("empty/duplicate source parts")
        assigned = [dict(p, material_uid=ids[(offset + i) % len(ids)]) for i, p in enumerate(parts)]
        result.append(dict(a, variant="v00", parts=assigned))
        offset += len(parts)
    return result

def verdict(chamfer_mean_unit, ratio, threshold_abs, threshold_ratio,
            iou=float('nan'), threshold_iou=None):
    """('keep'|'reject', reason). A negative / None threshold disables that test."""
    why = []
    if not (math.isfinite(chamfer_mean_unit) and math.isfinite(ratio)):
        return 'reject', 'chamfer_nan'
    if threshold_abs is not None and threshold_abs >= 0 and chamfer_mean_unit > threshold_abs:
        why.append(f'chamfer_abs>{threshold_abs:g}')
    if threshold_ratio is not None and threshold_ratio >= 0 and ratio > threshold_ratio:
        why.append(f'chamfer_ratio>{threshold_ratio:g}')
    if threshold_iou is not None and threshold_iou >= 0:
        if not math.isfinite(iou):
            why.append('sil_iou_nan')
        elif iou < threshold_iou:
            why.append(f'sil_iou<{threshold_iou:g}')
    return ('reject', ';'.join(why)) if why else ('keep', '')
