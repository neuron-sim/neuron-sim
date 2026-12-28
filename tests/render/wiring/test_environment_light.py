"""Latitude-longitude environment light switched on as a render term: its RGB is added to the frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim
from tests.render.wiring.test_area_lighting import check, lit
from tests.render.wiring.test_camera_distortion import SOURCE, attached, state

_RNG = np.random.default_rng(5)
MAP = dict(levels=(_RNG.uniform(0, 2, (8, 16, 3)).astype(np.float32),
                   _RNG.uniform(0, 2, (4, 8, 3)).astype(np.float32)),
           env_xmat=np.eye(3, dtype=np.float32), roughness=np.array((.2, .7), np.float32))


def kernel_check(sim, light, images):
    """The frame is the published RGB plus the environment_lighting kernel's light: within the bound of its kernel
    tests (16 float32 eps relative to 1 + |reference|) of the reference ``light``, plus one float32 rounding of the
    sum on each side (eps / 2 of |frame| each); depth and ids are the published ones."""
    actual = state(sim, 'render_rgb', 'render_depth', 'render_geomid')
    expected = images['raster_rgb'].astype(np.float64) + light
    eps = np.finfo(np.float32).eps
    bound = 16 * eps * (1 + np.abs(light.astype(np.float64))) + eps * np.abs(expected)
    assert np.any(light > 0)
    assert np.all(np.abs(actual['render_rgb'] - expected) <= bound)
    equal(actual['render_depth'], images['raster_depth'])
    equal(actual['render_geomid'], images['raster_geomid'])


def stepped(sim, check=check):
    """Step twice; after each step the frame is the published RGB plus the operator's light on its surface."""
    for _ in range(2):
        sim.step()
        images, hit = lit(sim)
        roughness = np.append(MAP['roughness'], np.float32(0))[images['raster_geomid']]
        _, _, light, _ = ops.reference('environment_light')(
            images['raster_normal'], hit.view, hit.valid, hit.base_rgb, hit.specular, roughness, MAP['env_xmat'],
            MAP['levels'])
        check(sim, light, images)


def test_environment_light_term():
    stepped(attached(ops.Use('environment_light', **MAP)))


@pytest.mark.simulator
def test_environment_light_on_the_simulator():
    sim = Sim(SOURCE, nenv=2, device='sim')
    sim.write(qvel=np.tile(np.linspace(.4, 1.2, sim._model.nv, dtype=np.float32), (2, 1)))
    sim.attach(Options(lighting=True, terms=(ops.Use('environment_light', **MAP),)))
    stepped(sim, kernel_check)
