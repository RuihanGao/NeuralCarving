"""Candidate-only native, dataset and evaluation contracts with external fixtures."""
import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from .runner import CandidateOnly, ROOT, imports, sha

CASES = {
    'native': ['data_toolkit/test_ws_perturbation.py', '-k', 'native'],
    'dataset': ['data_toolkit/synthetic/test_triplanar_bake.py',
                'data_toolkit/synthetic/test_inherited_uv_contract.py',
                'tools/train/test_normal_dit_v2_data.py',
                'tools/train/test_normal_encoder_plan.py',
                'tools/train/test_normal_vae_v2_camera.py'],
    'evaluation': ['eval/metrics/test_clip_kid.py', 'eval/metrics/test_clip_score_i.py',
                   'eval/metrics/test_normal_angular.py', 'eval/metrics/test_render_meta.py',
                   'eval/metrics/test_ohvr.py', 'tests/test_vae_metrics.py'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, help='External sliver NPZ (dataset) or OHVR GLB (evaluation)')
    parser.add_argument('--fixture-sha256', help='Authenticated expected fixture checksum')
    parser.add_argument('--cpu-build', type=Path, help='Built CPU extension directory for native contracts')
    args = parser.parse_args()
    if args.case == 'native':
        if not args.cpu_build or not args.cpu_build.is_dir():
            parser.error('--cpu-build is required for native contracts')
        os.environ['INHERITED_UV_CPU_BUILD'] = str(args.cpu_build.resolve())
    else:
        if not args.fixture or not args.fixture_sha256 or sha(args.fixture) != args.fixture_sha256:
            parser.error('Supply --fixture and its authenticated --fixture-sha256')
        key = 'NC_MIKK_SLIVER_FIXTURE' if args.case == 'dataset' else 'NC_OHVR_GLB_FIXTURE'
        os.environ[key] = str(args.fixture.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    sys.meta_path.insert(0, CandidateOnly())
    import pytest
    test_root = ROOT / 'neuralcarving' / '_tests'
    paths = {value: (test_root / Path(value).name if value.startswith('tests/') and test_root.is_dir() else ROOT / value) for value in CASES[args.case] if value.endswith('.py')}
    selected = [str(paths[value]) if value.endswith('.py') else value for value in CASES[args.case]]
    report = dict(case=args.case, status='FAIL', fixture_sha256=args.fixture_sha256,
                  sources={value: sha(paths[value]) for value in CASES[args.case] if value.endswith('.py')})
    try:
        code = pytest.main(['-q', '-p', 'no:cacheprovider', '--basetemp', str(args.output / 'tmp'),
                            '--junitxml', str(args.output / 'junit.xml'), *selected])
        suite = ET.parse(args.output / 'junit.xml').getroot().find('testsuite')
        report.update(tests=int(suite.attrib['tests']), skipped=int(suite.attrib.get('skipped', 0)))
        if code or report['skipped']:
            raise RuntimeError('Contract failure or missing fixture/native symbol')
        report['status'] = 'PASS'
    finally:
        report['imports'] = imports()
        (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
