"""Prepare derived manifests from explicit frozen inputs; source pools stay read-only."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['assign', 'assemble', 'combine', 'statistics'])
    parser.add_argument('--input', type=Path, required=True, help='JSON contract, or prepared dataset root for statistics')
    parser.add_argument('--output', type=Path, help='New output directory (required except for statistics)')
    args = parser.parse_args()
    if args.stage == 'statistics':
        from tools.train.normal_dit_v2_data import statistics
        statistics(args.input)
        return
    if args.output is None or args.output.exists():
        raise ValueError('Supply a new --output directory')
    source = args.input.read_bytes()
    contract = json.loads(source)
    args.output.mkdir(parents=True)
    def save(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + '\n')
    save('input-contract.json', contract)
    save('provenance.json', dict(input_sha256=hashlib.sha256(source).hexdigest(), stage=args.stage))
    if args.stage == 'assign':
        from .curation import balanced_assign
        save('assignments.json', balanced_assign(contract['assets'], contract['materials']))
    elif args.stage == 'assemble':
        from data_toolkit.synthetic.assemble import assemble_one
        # Exactly one frozen assignment, no new material draw or retry.
        options = contract['arguments']
        if options.get('uv_policy', 'xatlas_triplanar_baked') != 'xatlas_triplanar_baked':
            raise ValueError('This entrypoint implements the final triplanar protocol')
        if not options.get('expected_source_hashes') or not options.get('expected_material_hashes'):
            raise ValueError('Frozen source and material hashes are required')
        row = assemble_one(output_root=args.output, **options)
        if row is None:
            raise RuntimeError('Assembly rejected; inspect preserved assembly_audit receipt')
        save('asset.json', row)
    else:
        from tools.train.combined_data import combine
        def read(path):
            return json.loads(Path(path).read_text())
        parents = [(p['namespace'], read(p['prepared']), read(p['split']),
                    read(p['index']), p['curation_root']) for p in contract['parents']]
        prepared, adopted, split = combine(parents, read(contract['canonical_split']))
        for name, value in [('prepared.json', prepared), ('adoption.json', adopted), ('split.json', split)]:
            save(name, value)


if __name__ == '__main__':
    main()
