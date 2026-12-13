"""Opt-in Method D GPU OIDN instrument; stock conditioning renderer is unchanged.

Execute inside the pinned Blender with its usual render_cond arguments. Both the
effective GPU-denoising flag and this wrapper's hash enter every pass's strict
provenance. The override is restricted to this new training preparation path.
"""
from pathlib import Path
import runpy
import sys

import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'eval/blender'))
import conditioning_provenance as provenance

stock_render_state = provenance.render_state
stock_request = provenance.request


def render_state(scene):
    state = stock_render_state(scene)
    state['cycles']['denoising_use_gpu'] = scene.cycles.denoising_use_gpu
    assert state['cycles']['denoising_use_gpu'] is True
    return state


def request(bpy, args, renderer):
    result = stock_request(bpy, args, renderer)
    result['code_sha256'][str(Path(__file__).relative_to(ROOT))] = provenance.digest(__file__)
    return result


if __name__ == '__main__':
    bpy.context.scene.cycles.denoising_use_gpu = True
    provenance.render_state = render_state
    provenance.request = request
    runpy.run_path(str(ROOT / 'data_toolkit/blender_script/render_cond.py'), run_name='__main__')
