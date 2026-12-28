"""``_joined.fluid_density``: the stored step density, recomputed only for a row that has not been stepped.

A valid particle the SPH step leaves out (a non-finite position, or a mass that is not finite and positive) has
zero stored density after every step. It must not make its row look unstepped.
"""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.coupling.wiring import _carried
from neuron_sim.coupling.wiring._joined import fluid_density


def _fluid():
    pos = np.zeros((2, 4, 3), np.float32)
    pos[..., 0] = [0., .125, .25, .375]
    mass = np.ones((2, 4), np.float32)
    valid = np.ones((2, 4), bool)
    density = np.full((2, 4), 1000., np.float32)
    density[:, 1] = 990.
    return dict(pos=pos, mass=mass, valid=valid, density=density)


def test_stray_particle_keeps_the_stored_density():
    fluid = _fluid()
    fluid['pos'][0, 2] = np.nan
    fluid['density'][0, 2] = 0
    assert_array_equal(fluid_density(fluid, .5, 'reference'), fluid['density'])


def test_bad_mass_particle_keeps_the_stored_density():
    fluid = _fluid()
    fluid['mass'][1, 0] = 0
    fluid['mass'][1, 3] = np.nan
    fluid['density'][1, [0, 3]] = 0
    assert_array_equal(fluid_density(fluid, .5, 'reference'), fluid['density'])


def test_unstepped_row_is_recomputed_without_its_stray_particle():
    fluid = _fluid()
    fluid['density'][1] = 0
    fluid['pos'][1, 2] = np.nan
    actual = fluid_density(fluid, .5, 'reference')
    assert_array_equal(actual[0], fluid['density'][0])
    present = fluid['valid'][1:].copy()
    present[0, 2] = False
    pos = np.where(present[..., None], fluid['pos'][1:], 0).astype(np.float32)
    expected = _carried.fluid_density(pos, fluid['mass'][1:], present, .5, device='reference')
    assert_array_equal(actual[1], expected[0])
    assert (actual[1][present[0]] > 0).all()
