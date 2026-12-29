"""The operators the host render passes compute, launched on the Sim's device (2026-12-28), with every launch on the
NeuronCore: the simulator cases of ``tests.render.wiring.test_host_passes_on_device`` (raster_clip,
render_msaa_resolve, the lighting inserts light_profile, material_layer_blend, surface_decal with render_instances
and two_sided_material, the texture lookups material_atlas, texture_anisotropic, texture_sequence,
texture_tile_set and texture_triplanar, the cascade fits shadow_stable_cascades and shadow_camera_union, and
environment_lighting for the environment_light term: the kernel builds, no NumPy reference call, the result matches
the reference within the operator's kernel-test bound).
"""

import pytest

from tests.support.chip_rerun import rerun

pytestmark = pytest.mark.chip

globals().update(rerun('tests.render.wiring.test_host_passes_on_device', exclude={
    'test_host_pass_operator_on_simulator_inside_a_trainium_block':
        "the simulator cases inside using('trn') on the simulated trainium: this module runs them so on the core",
}))
