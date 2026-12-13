"""Build pinned Pillow-SIMD with a Pillow compatibility distribution name.

Only setup.cfg's distribution name changes. PIL and native numerical sources
remain byte-identical to the authenticated upstream source archive.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

SOURCE_SHA256 = '39dfb027bdaa3e35597df9a1c42ea97091f32bc83f25ab9cab0845b3c4bad331'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--workdir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError('Pillow-SIMD source archive identity mismatch')
    args.workdir.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(parents=True, exist_ok=True)
    root = 'Pillow-SIMD-9.5.0.post2'
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            path = Path(member.name)
            if (path.is_absolute() or '..' in path.parts or path.parts[0] != root
                    or not (member.isfile() or member.isdir())):
                raise ValueError('Unexpected source archive member: '+member.name)
        archive.extractall(args.workdir)
    source = args.workdir/root
    config = source/'setup.cfg'
    before = config.read_text()
    if before.count('name = Pillow-SIMD\n') != 1:
        raise ValueError('Unexpected package metadata')
    config.write_text(before.replace('name = Pillow-SIMD\n', 'name = Pillow\n'))
    subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-index',
                    '--no-build-isolation', '--wheel-dir', str(args.output.resolve()),
                    str(source.resolve())], check=True)
    wheels = list(args.output.glob('pillow-9.5.0.post2-*.whl'))
    if len(wheels) != 1: raise RuntimeError('Expected one Pillow compatibility wheel')
    (args.output/'pillow-simd-provenance.json').write_text(json.dumps({
        'upstream': 'https://pypi.org/project/Pillow-SIMD/9.5.0.post2/',
        'source_sha256': SOURCE_SHA256,
        'metadata_patch': 'setup.cfg: name = Pillow-SIMD -> name = Pillow',
        'purpose': 'Satisfy Pillow dependency metadata without overlapping PIL installations',
        'numerical_source_changes': [],
        'wheel': wheels[0].name,
        'wheel_sha256': hashlib.sha256(wheels[0].read_bytes()).hexdigest(),
    }, indent=2))

if __name__ == '__main__': main()
