"""mpm_fem_coupling on the joined mpm-fem link: one call of the row replaces the FEM velocities and adds the
gathered grid velocity changes to the MPM particles with grid support; then the Sim steps."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.coupling.wiring.test_mpm_fem_heat_exchange import FACES, against_reference, fem_options
from tests.coupling.wiring.test_mpm_sph_heat import joined, mpm_options
from tests.fem.core.test_fem_step_state import _case as fem_case

NODES = int(np.prod(GRID_SHAPE))
FACE_INDEX = np.where(np.arange(NODES) < 6, 0, -1)
USE = ops.Use('mpm_fem_coupling', faces=FACES, face_index=FACE_INDEX,
              barycentric=np.full((NODES, 3), 1 / 3, np.float32), friction=.5, distance=10.)


@pytest.mark.simulator
def test_mpm_fem_coupling_on_simulator():
    against_reference(lambda: (mpm_options(), fem_options()), USE,
                      {'mpm': ('particle_velocity',), 'fem': ('velocity', 'position')})


def test_mpm_fem_coupling():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    sim = joined(fem_options(), link=('mpm', 'fem'), terms=(USE,))
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_velocity', 'particle_valid',
                                   'grid_position')
    solid = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed')
    call(sim, USE)
    origin, spacing = grid(frame)
    valid = frame['particle_valid']
    mass, momentum = ops.reference('mpm_particle_grid')(frame['particle_position'], frame['particle_mass'],
                                                        frame['particle_velocity'], valid, origin, spacing, GRID_SHAPE)
    mass, momentum = mass.reshape(NENV, -1), momentum.reshape(NENV, -1, 3)
    velocity = np.divide(momentum, mass[..., None], out=np.zeros_like(momentum), where=mass[..., None] > 0)
    node, weight, _, _ = _stencil(frame['particle_position'], valid, origin, spacing, GRID_SHAPE)
    shape = (NENV, NODES)
    expected = ops.reference('mpm_fem_coupling')(
        frame['grid_position'], mass, velocity, FACES, np.broadcast_to(FACE_INDEX, shape).copy(),
        np.full((*shape, 3), 1 / 3, np.float32), solid['position'].astype(np.float32),
        solid['velocity'].astype(np.float32), solid['inv_mass'].astype(np.float32), solid['fixed'],
        np.full(shape, .5, np.float32), np.full(shape, 10, np.float32), frame['particle_position'],
        node.astype(np.int32), weight, valid, weight > 0, DT)
    change = np.divide(expected.grid_impulse, mass[..., None], out=np.zeros_like(momentum),
                       where=mass[..., None] > 0)
    gathered = ops.reference('mpm_grid_to_particle')(change, node.astype(np.int32), weight, valid, weight > 0)
    supported = valid & (weight > 0).any(axis=-1)
    assert_array_equal(sim.solver('mpm').read('particle_velocity')['particle_velocity'],
                       frame['particle_velocity'] + np.where(supported[..., None], gathered, 0))
    assert_array_equal(sim.solver('fem').read('velocity')['velocity'],
                       expected.fem_velocity.astype(solid['velocity'].dtype))
    sim.step()


def test_fem_dt_other_than_the_timestep_is_refused_at_the_first_step():
    """The impulses are formed over the model timestep, by which MPM advances; the FEM moves by its dt."""
    mesh, data = fem_case(NENV)
    data.dt.fill(DT / 2)
    sim = joined(ns.fem.Options(mesh, data), link=('mpm', 'fem'), terms=(USE,))
    with pytest.raises(ValueError, match='FEM dt must be the model timestep'):
        sim.step()
