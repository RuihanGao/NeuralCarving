"""Method D target v1: reversible curation residual bytes ↔ six-channel VAE.

The first three encoder features are r/2 = (q-128)/127, not RGB bytes/255
and never a unit vector. Decoder features f map back to r=2*f BEFORE sparse
interpolation. The unused metallic/roughness slots are zero; alpha is 2*a/255-1.
The pretrained VAE is lossy; the adapter itself is reversible for all valid bytes.
"""
from __future__ import annotations

import numpy as np

from data_toolkit.ws_perturbation import BYTE_CODEC, ENCODING, KEY, decode_byte

ADAPTER = "method-d-ws-perturbation-as-color-v1"
PBR_ATTRIBUTES = ("base_color", "metallic", "roughness", "alpha")


def encoder_features(attributes, metadata):
    if (metadata.get("schema") != ENCODING or metadata.get("codec") != BYTE_CODEC
            or metadata.get("identity", {}).get("normal_encoding") != ENCODING):
        raise ValueError("Method D residual target requires the explicit r2/RNE codec")
    if "normal" in attributes:
        raise ValueError("ambiguous absolute-normal attribute in residual target")
    residual = decode_byte(np.asarray(attributes[KEY]))
    alpha = np.asarray(attributes["alpha"])
    if alpha.dtype != np.uint8 or alpha.shape != (len(residual), 1):
        raise ValueError("alpha requires N,1 uint8 on residual support")
    return np.concatenate((residual / 2, np.zeros((len(residual), 2), np.float32),
                           alpha.astype(np.float32) * (2 / 255) - 1), axis=1)


def decoder_residual(features):
    """Works on NumPy or torch; retains gradients and does not clamp/normalize."""
    if features.shape[-1] != 6:
        raise ValueError("expected original six-channel texture decoder features")
    return features[..., :3] * 2


def describe():
    return dict(adapter=ADAPTER, normal_encoding=ENCODING, residual_codec=BYTE_CODEC,
                input_feature="(q-128)/127 = residual/2", inverse="residual = 2*f",
                pbr_attributes=list(PBR_ATTRIBUTES), auxiliary_features="[0,0,2*alpha/255-1]",
                frame="blender-z-up", residual_normalized=False,
                interpolation="decode first; existing valid-neighbor normalization",
                composition="normalize(exact_destination_base_normal + residual)",
                conditioning="absolute world normals, Raw/linear, Blender Z-up")
