"""Strict view coverage and metric-specific scalar admission (schema b10-v1)."""
from __future__ import annotations

import json
import math
from collections import Counter

COUNT_FIELDS = ('expected', 'observed', 'valid', 'undefined', 'missing',
                'invalid_infinity', 'invalid', 'perfect_psnr', 'duplicate', 'unexpected')


def value_kind(value, metric):
    if value is None or value == '':
        return 'missing'
    try:
        v = float(value)
    except (ValueError, TypeError):
        return 'invalid'
    if math.isnan(v):
        return 'undefined'
    if math.isinf(v):
        return 'perfect_psnr' if metric == 'psnr' and v > 0 else 'invalid_infinity'
    return 'finite'


def reduce_views(rows, metric, expected_views=None):
    """No partial mean is published. Missing expectations also prevent completion.

    View identities are strings. `expected_views` must come from the scoring
    protocol, not from the surviving observations. Duplicate identities invalidate
    the asset, even if their values agree. +inf is valid ONLY for PSNR.
    """
    if expected_views is None:
        declarations = {r.get('expected_views') for r in rows if r.get('expected_views')}
        if len(declarations) == 1:
            expected_views = json.loads(declarations.pop())
        elif declarations:
            raise ValueError('conflicting expected_views declarations')
    expected = None if expected_views is None else [str(v) for v in expected_views]
    if expected is not None and len(set(expected)) != len(expected):
        raise ValueError('duplicate expected view identity')
    # Manifest-materialized absent identities are explicit placeholders, not
    # observed measurements. Blank-valued real records remain observed/missing.
    rows = [r for r in rows if r.get('record_status') != 'missing_expected_row']
    ids = [str(r['view']) for r in rows]
    counts = Counter(ids)
    kinds = Counter(value_kind(r.get('value'), metric) for r in rows)
    missing_ids = sorted(set(expected or ()) - set(ids))
    unexpected_ids = sorted(set(ids) - set(expected)) if expected is not None else []
    reasons = []
    if expected is None:
        reasons.append('expected_view_identity_unavailable')
    if missing_ids:
        reasons.append('missing_views:' + '|'.join(missing_ids))
    if unexpected_ids:
        reasons.append('unexpected_views:' + '|'.join(unexpected_ids))
    duplicate = sum(n - 1 for n in counts.values())
    if duplicate:
        reasons.append('duplicate_views')
    for kind in ('missing', 'undefined', 'invalid_infinity', 'invalid'):
        if kinds[kind]:
            reasons.append(kind + '_values')
    reasons += sorted({str(r['reason']) for r in rows if r.get('reason')})
    valid = kinds['finite'] + kinds['perfect_psnr']
    complete = not reasons and bool(rows)
    return dict(value=sum(float(r['value']) for r in rows) / len(rows)
                if complete else None,
                status='complete' if complete else 'incomplete',
                expected=len(expected) if expected is not None else None,
                observed=len(rows), valid=valid, undefined=kinds['undefined'],
                missing=len(missing_ids) + kinds['missing'],
                invalid_infinity=kinds['invalid_infinity'], invalid=kinds['invalid'],
                perfect_psnr=kinds['perfect_psnr'], duplicate=duplicate,
                unexpected=len(unexpected_ids), expected_views=expected,
                observed_views=ids, reasons=reasons)


def asset_groups(rows):
    """Key includes dataset AND modality so neither can be silently pooled."""
    groups = {}
    for r in rows:
        key = (r.get('dataset', 'custom'), r['uid'], r['method'],
               r.get('modality', 'shaded'), r['metric'])
        groups.setdefault(key, []).append(r)
    return {key: reduce_views(rs, key[-1]) for key, rs in groups.items()}


def coverage_text(records):
    complete = sum(r['status'] == 'complete' for r in records)
    counts = {k: sum(r[k] or 0 for r in records) for k in COUNT_FIELDS}
    expected = '?' if any(r['expected'] is None for r in records) else counts['expected']
    return (f'assets={complete}/{len(records)}; views expected={expected}, '
            + ', '.join(f'{k}={counts[k]}' for k in COUNT_FIELDS if k != 'expected')
            + ('; incomplete' if complete != len(records) else '; complete'))
