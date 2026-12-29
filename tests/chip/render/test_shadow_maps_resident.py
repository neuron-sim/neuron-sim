"""Trainium: shadow maps (every ``shadow_map``, the cascade fits, clip next to shadows), spotlight='shadow_map' and
the projector_light term on a NeuronCore, with the state resident.

The cases of tests/render/wiring/test_shadow_maps_trainium.py step on device "trainium": the shadow step with a map
runs on the host between the resident segments, the band depth pass and the taps lookups launch on the core.

- At the simulated-trainium size (16 x 8 images, shadow_size 256) against the simulator (``compare`` with
  ``exact=False``: within 16 float32 eps relative to 1 + |simulator|, integer fields equal).
- At sizes the simulator is too slow for (64 x 48 images, shadow_size 256 and 1024) against cpu (``against_cpu``:
  the agreement of tests/render/lighting/test_step_shadow_maps.py). ``shadow_size`` sizes a depth map, so a case
  that renders none ('clip': clip planes next to ray-traced shadows) runs once on the 64 x 48 images, at the
  default shadow_size (Options refuses another one without a map).

Written before a chip run: none of these cases has run on a NeuronCore yet.
"""

import pytest

from neuron_sim.render.solver import Options
from neuron_sim.render.wiring.statics import maps_lit
from tests.render.wiring.test_shadow_maps_trainium import CASES, SCENE, against_cpu, compare, uv

pytestmark = pytest.mark.chip

LARGE = SCENE.replace('resolution="16 8"', 'resolution="64 48"')


def _mapped(case):
    """True when ``case`` renders a depth map, the one thing ``shadow_size`` sizes."""
    options = Options(**CASES[case])
    return options.shadow_map != 'ray' or maps_lit(options)


FULL_SIZE = [pytest.param(case, size, id=f'{case}-{size}') if _mapped(case) else pytest.param(case, None, id=case)
             for case in sorted(CASES) for size in ((256, 1024) if _mapped(case) else (None,))]


def full_size(case, size):
    """The Options changes of ``case`` on the 64 x 48 images: a texture of that size for a textured case,
    ``shadow_size`` (None: the default) for a case with a map."""
    texture = {'texture': uv(48, 64)} if 'texture' in CASES[case] else {}
    return {**texture, **({} if size is None else {'shadow_size': size})}


@pytest.mark.parametrize('case', sorted(CASES))
def test_shadow_maps_on_trainium(case):
    compare(case, exact=False)


@pytest.mark.parametrize('case, size', FULL_SIZE)
def test_shadow_maps_on_trainium_at_full_size(case, size):
    against_cpu(case, LARGE, **full_size(case, size))
