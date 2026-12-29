"""Trainium: shadow maps (every ``shadow_map``, the cascade fits, clip next to shadows), spotlight='shadow_map' and
the projector_light term on a NeuronCore, with the state resident.

The cases of tests/render/wiring/test_shadow_maps_trainium.py step on device "trainium": the shadow step with a map
runs on the host between the resident segments, the band depth pass and the taps lookups launch on the core.

- At the simulated-trainium size (16 x 8 images, shadow_size 256) against the simulator (``compare`` with
  ``exact=False``: within 16 float32 eps relative to 1 + |simulator|, integer fields equal).
- At sizes the simulator is too slow for (64 x 48 images, shadow_size 256 and 1024) against cpu (``against_cpu``:
  the agreement of tests/render/lighting/test_step_shadow_maps.py).

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from tests.render.wiring.test_shadow_maps_trainium import CASES, SCENE, against_cpu, compare, uv

pytestmark = pytest.mark.chip

LARGE = SCENE.replace('resolution="16 8"', 'resolution="64 48"')


@pytest.mark.parametrize('case', sorted(CASES))
def test_shadow_maps_on_trainium(case):
    compare(case, exact=False)


@pytest.mark.parametrize('size', [256, 1024])
@pytest.mark.parametrize('case', sorted(CASES))
def test_shadow_maps_on_trainium_at_full_size(case, size):
    texture = {'texture': uv(48, 64)} if 'texture' in CASES[case] else {}
    against_cpu(case, LARGE, shadow_size=size, **texture)
