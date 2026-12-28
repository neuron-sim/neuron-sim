"""sph_mpm_drag on the joined mpm-sph link: one call of the row changes the SPH velocities by the particle impulses
and adds the grid velocity changes, gathered by the MPM transfer, to the MPM particle velocities; then the Sim
steps."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE
from tests.coupling.wiring.test_mpm_fem_heat_exchange import against_reference
from tests.coupling.wiring.test_mpm_sph_heat import joined, mpm_options
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

USE = ops.Use('sph_mpm_drag', drag=8.)


@pytest.mark.simulator
def test_sph_mpm_drag_on_simulator():
    against_reference(lambda: (mpm_options(), ns.sph.Options(CONFIG, state(nenv=NENV))), USE,
                      {'mpm': ('particle_velocity',), 'sph': ('vel', 'pos')})


def test_sph_mpm_drag():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil
    from neuron_sim.mpm.wiring import _thermal

    sim = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'), terms=(USE,))
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_velocity', 'particle_valid',
                                   'grid_position')
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'valid')
    origin, spacing = _thermal.geometry(frame['grid_position'], GRID_SHAPE, 0)
    other = _thermal.geometry(frame['grid_position'], GRID_SHAPE, 1)
    assert np.array_equal(other[0], origin) and np.array_equal(other[1], spacing)
    call(sim, USE)
    mass, momentum = ops.reference('mpm_particle_grid')(frame['particle_position'], frame['particle_mass'],
                                                        frame['particle_velocity'], frame['particle_valid'], origin,
                                                        spacing, GRID_SHAPE)
    mass, momentum = mass.reshape(NENV, -1), momentum.reshape(NENV, -1, 3)
    valid = fluid['valid']
    node, weight, _, _ = _stencil(fluid['pos'], valid, origin, spacing, GRID_SHAPE)
    expected = ops.reference('sph_mpm_drag')(
        fluid['mass'], np.where(valid[..., None], fluid['mass'][..., None] * fluid['vel'], 0).astype(np.float32),
        mass[..., None], momentum[:, :, None], node.astype(np.int32), weight, valid, weight > 0,
        np.ones(valid.shape, bool), mass[..., None] > 0, 8., DT)
    assert np.any(expected.particle_impulse != 0)
    moving = valid & (fluid['mass'] > 0)
    scale = np.divide(1, fluid['mass'], out=np.zeros_like(fluid['mass']), where=moving)
    assert_allclose(sim.solver('sph').read('vel')['vel'], fluid['vel'] + scale[..., None] * expected.particle_impulse,
                    atol=1e-6)
    change = np.divide(expected.grid_impulse[:, :, 0], mass[..., None], out=np.zeros_like(momentum),
                       where=mass[..., None] > 0)
    points = frame['particle_valid']
    node, weight, _, _ = _stencil(frame['particle_position'], points, origin, spacing, GRID_SHAPE)
    gathered = ops.reference('mpm_grid_to_particle')(change, node.astype(np.int32), weight, points, weight > 0)
    supported = points & (weight > 0).any(axis=-1)
    assert_allclose(sim.solver('mpm').read('particle_velocity')['particle_velocity'],
                    frame['particle_velocity'] + np.where(supported[..., None], gathered, 0), atol=1e-6)
    sim.step()
