"""Shadow maps in the shadow step on the simulator at the default shadow_size: the maps are kernels.

The step's local plan renders the maps with shadow_depth_pass's band form and reads them with the lookups' taps form
(``render.wiring.shadow_taps``; 2026-12-28: the whole-map kernels did not fit on-chip memory at the default 256-texel
maps, and the maps ran as NumPy references on the host). The published shadow fields agree with cpu's.
"""

import numpy as np
import pytest

from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim
from tests.render.wiring.test_shadow_depth_pass import LAMP, SCENE, SPOT, SUN

pytestmark = pytest.mark.simulator

CASES = {
    'filter': (dict(shadow_map='filter', shadow_bias=(.002, 0., 0.)), (SUN, SPOT)),
    'receiver': (dict(shadow_map='filter', shadow_bias=(.002, .01, .5)), (SUN, SPOT)),
    'soft': (dict(shadow_map='soft', shadow_bias=(.002, 0., 0.), light_size=2.), (SUN, SPOT)),
    'point': (dict(shadow_map='point', shadow_bias=(.01, 0., 0.)), (LAMP,)),
    'cascade': (dict(shadow_map='cascade', shadow_bias=(.002, 0., 0.), cascade={'splits': (.5, 3., 8.)}), (SUN,)),
}
AGREE = .98


def _sim(device, options, nenv=2):
    sim = Sim(SCENE, nenv=nenv, device=device)
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(shadows=True, **options))
    return sim


@pytest.mark.parametrize('case', sorted(CASES))
def test_default_size_maps_on_the_simulator(case):
    options, slots = CASES[case]
    assert Options(shadows=True, **options).shadow_size == 256
    device, reference = _sim('sim', options), _sim('cpu', options)
    for _ in range(2):
        device.step()
        reference.step()
        got = device.solver('render').read('shadow_visibility', 'shadow_ray_geomid')
        want = reference.solver('render').read('shadow_visibility', 'shadow_ray_geomid')
        for name in ('shadow_visibility', 'shadow_ray_geomid'):
            assert got[name].shape == want[name].shape
        lit = want['shadow_visibility'][..., list(slots)]
        assert lit.any()
        assert np.mean(got['shadow_visibility'] == want['shadow_visibility']) >= AGREE
        assert np.mean(got['shadow_ray_geomid'] == want['shadow_ray_geomid']) >= AGREE
