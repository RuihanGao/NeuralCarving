import numpy as np
import pytest

from tools.train.normal_dit_v2_data import encode_role, pack_latent, population_moments, split_mapping


def test_normal_uses_distinct_encoder_and_all_roles_use_mean():
    calls = []
    def encoder(role):
        def forward(value, *, sample_posterior):
            calls.append((role, value, sample_posterior))
            return role
        return forward
    encoders = {role: encoder(role) for role in ('normal', 'shape', 'tex')}
    for role in encoders:
        assert encode_role(encoders, role, 3) == role
    assert calls == [(role, 3, False) for role in encoders]
    encoders['normal'] = encoders['tex']
    with pytest.raises(ValueError, match='distinct'):
        encode_role(encoders, 'normal', 3)


def test_latent_support_and_finite_contract():
    c = np.array([[3, 2, 1], [0, 0, 0]])
    f = np.arange(64).reshape(2, 32)
    p = pack_latent(c, f)
    np.testing.assert_array_equal(p['feats'][0], f[1])
    for invalid in (np.array([[0, 0, 0], [0, 0, 0]]), c+64, c.astype(float)):
        with pytest.raises(ValueError):
            pack_latent(invalid, f)
    with pytest.raises(ValueError):
        pack_latent(c, f*np.nan)


def test_geometry_split_is_complete_without_vae_cap_filter():
    assets = [dict(uid=u, synthetic_sha='key_'+u) for u in ('small', 'cap_excluded', 'val')]
    split = dict(train=['small', 'cap_excluded'], test=['val'])
    result = split_mapping(assets, split)
    assert result['train'] == ['key_cap_excluded', 'key_small']
    for bad in (dict(train=['small'], test=['val']), dict(train=['small', 'val'], test=['val'])):
        with pytest.raises(ValueError):
            split_mapping(assets, bad)


def test_stable_train_only_token_moments(tmp_path):
    paths = [tmp_path/f'{i}.npz' for i in range(2)]
    np.savez(paths[0], feats=np.full((1, 32), 1e12+1))
    np.savez(paths[1], feats=np.full((3, 32), 1e12+3))
    np.savez(tmp_path/'validation.npz', feats=np.full((500, 32), -1e15))
    result = population_moments(paths)
    assert result['tokens'] == 4
    np.testing.assert_allclose(result['normalization']['mean'], 1e12+2.5)
    np.testing.assert_allclose(result['normalization']['std'], np.sqrt(.75))
    with pytest.raises(ValueError, match='variance'):
        population_moments(paths[:1])
