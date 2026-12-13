"""Build VAE caches from authenticated six-stage adoption, preserving supplied splits."""
import argparse
from pathlib import Path

from tools.train.normal_vae_v1_data import cache_asset, read, save, sha
from tools.validation.curation_adoption import verify_adopted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    contract = read(args.contract)
    for key in ('manifest', 'adoption', 'split'):
        if sha(contract[key]['path']) != contract[key]['sha256']:
            raise ValueError('Input checksum mismatch: ' + key)
    manifest, adoption, split = (read(contract[key]['path']) for key in ('manifest', 'adoption', 'split'))
    records = adoption['assets']
    ids = [r['uid'] for r in records]
    train, test = split['train'], split['test']
    if (not ids or len(ids) != len(set(ids)) or set(train) & set(test)
            or len(train) != len(set(train)) or len(test) != len(set(test))
            or set(train) | set(test) != set(ids)):
        raise ValueError('Duplicate, incomplete or leaking frozen split')
    if adoption['dataset_contract_sha256'] != contract['manifest']['sha256']:
        raise ValueError('Adoption belongs to a different assignment manifest')
    if args.output.exists():
        raise FileExistsError(args.output)
    # Verify every original stage and artifact before materializing derived caches.
    for record in records:
        verify_adopted(Path(contract['curation_root']), manifest, contract['manifest']['sha256'], record)
    args.output.mkdir(parents=True)
    (args.output / 'cache').mkdir()
    prepared = [cache_asset((contract['curation_root'], args.output, record)) for record in records]
    save(args.output / 'prepared.json', dict(schema='normal-vae-prepared-v1', assets=prepared))
    save(args.output / 'split.json', split)
    save(args.output / 'adopted_inputs.json', adoption)
    save(args.output / 'input_contract.json', contract)
    if 'max_active_voxels' in contract:
        from tools.train.normal_vae_v1_policy import freeze_eligibility
        freeze_eligibility(args.output, contract['max_active_voxels'])


if __name__ == '__main__':
    main()
