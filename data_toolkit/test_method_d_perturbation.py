import numpy as np
import pytest

from data_toolkit.method_d_perturbation import decoder_residual, encoder_features
from data_toolkit.ws_perturbation import BYTE_CODEC, ENCODING, KEY, decode_byte, encode_byte


def test_all_valid_bytes_roundtrip_and_zero_is_zero():
    q = np.repeat(np.arange(1, 256, dtype=np.uint8)[:, None], 3, axis=1)
    meta = dict(schema=ENCODING, codec=BYTE_CODEC, identity=dict(normal_encoding=ENCODING))
    f = encoder_features({KEY: q, "alpha": np.full((255, 1), 255, np.uint8)}, meta)
    r = decoder_residual(f)
    np.testing.assert_array_equal(r, decode_byte(q))
    np.testing.assert_array_equal(encode_byte(r)[0], q)
    np.testing.assert_array_equal(f[127, :5], 0)
    assert f[127, 5] == 1
    assert np.linalg.norm(r[0]) > 1  # residual magnitudes must survive


@pytest.mark.parametrize("codec", [None, "absolute-ws-v1", "ws-perturbation-f32-v1"])
def test_reject_ambiguous_or_wrong_codec(codec):
    with pytest.raises(ValueError, match="explicit"):
        encoder_features({}, dict(schema=ENCODING, codec=codec))


def test_decoder_does_not_clip_or_normalize_predictions():
    f = np.array([[1.2, -.2, 0, 0, 0, 1]], np.float32)
    np.testing.assert_array_equal(decoder_residual(f), f[:, :3] * 2)
