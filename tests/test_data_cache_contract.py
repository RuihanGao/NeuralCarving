"""Invalid frozen membership must fail before any cache output is created."""
import hashlib
import json
import sys

import pytest

from neuralcarving.data.cache import main


@pytest.mark.parametrize('split', [dict(train=['a'], test=['a']), dict(train=['a'], test=[]),
                                    dict(train=['a', 'a'], test=['b'])])
def test_rejects_leaking_missing_or_duplicate_membership(tmp_path, monkeypatch, split):
    def item(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = item('manifest.json', dict(assets=[dict(uid='a'), dict(uid='b')]))
    contract = dict(manifest=manifest, adoption=item('adoption.json',
                    dict(dataset_contract_sha256=manifest['sha256'], assets=[dict(uid='a'), dict(uid='b')])),
                    split=item('split.json', split), curation_root=str(tmp_path))
    path = tmp_path / 'contract.json'
    path.write_text(json.dumps(contract))
    output = tmp_path / 'derived'
    monkeypatch.setattr(sys, 'argv', ['cache', '--contract', str(path), '--output', str(output)])
    with pytest.raises(ValueError, match='frozen split'):
        main()
    assert not output.exists()
