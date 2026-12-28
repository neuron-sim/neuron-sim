"""mpm_pbd_exchange on the joined mpm-pbd link: one call of the row replaces the PBD velocities and adds the
gathered grid velocity changes to the MPM particles with grid support; then the Sim steps."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_cloth_pbd_heat import pbd_options
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.coupling.wiring.test_mpm_fem_heat_exchange import against_reference
from tests.coupling.wiring.test_mpm_pbd_heat import BINDINGS, WEIGHTS
from tests.coupling.wiring.test_mpm_sph_heat import joined, mpm_options

COMPLIANCE = np.zeros((NENV, 1), np.float32)
USE = ops.Use('mpm_pbd_exchange', bindings=BINDINGS, weights=WEIGHTS, compliance=COMPLIANCE)


@pytest.mark.simulator
def test_mpm_pbd_exchange_on_simulator():
    """One coupled step: from the second step on, the PBD unit scene departs from cpu on the simulator by itself
    (the same two topics joined without the term: PBD velocity 93 bounds off after step 2, 312 after step 3), so a
    later step would measure the PBD advance, not the term."""
    against_reference(lambda: (mpm_options(), pbd_options(NENV)), USE,
                      {'mpm': ('particle_velocity',), 'pbd': ('velocity', 'position')}, steps=1)


def test_mpm_pbd_exchange():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    sim = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(USE,))
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_velocity', 'particle_valid',
                                   'grid_position')
    pbd = sim.solver('pbd').read('position', 'velocity', 'inv_mass', 'fixed', 'valid')
    call(sim, USE)
    origin, spacing = grid(frame)
    valid = frame['particle_valid']
    mass, momentum = ops.reference('mpm_particle_grid')(frame['particle_position'], frame['particle_mass'],
                                                        frame['particle_velocity'], valid, origin, spacing, GRID_SHAPE)
    mass, momentum = mass.reshape(NENV, -1), momentum.reshape(NENV, -1, 3)
    inverse = np.where(pbd['valid'] & ~pbd['fixed'], pbd['inv_mass'], 0).astype(np.float32)
    position = pbd['position'].astype(np.float32)
    point = (WEIGHTS[..., None] * position[:, BINDINGS]).sum(axis=2)
    points = np.ones((NENV, 1), bool)
    point_node, point_weight, _, _ = _stencil(point, points, origin, spacing, GRID_SHAPE)
    expected = ops.reference('mpm_pbd_exchange')(
        DT, mass, momentum, np.ones(mass.shape, bool), position, pbd['velocity'].astype(np.float32), inverse,
        pbd['valid'], point_node.astype(np.int32), point_weight, point_weight > 0, BINDINGS, WEIGHTS, COMPLIANCE,
        points)
    assert np.any(expected.impulse != 0)
    node, weight, _, _ = _stencil(frame['particle_position'], valid, origin, spacing, GRID_SHAPE)
    change = np.divide(expected.grid_impulse, mass[..., None], out=np.zeros_like(momentum),
                       where=mass[..., None] > 0)
    gathered = ops.reference('mpm_grid_to_particle')(change, node.astype(np.int32), weight, valid, weight > 0)
    supported = valid & (weight > 0).any(axis=-1)
    assert_array_equal(sim.solver('mpm').read('particle_velocity')['particle_velocity'],
                       frame['particle_velocity'] + np.where(supported[..., None], gathered, 0))
    dynamic = pbd['valid'] & (inverse > 0)
    assert_array_equal(sim.solver('pbd').read('velocity')['velocity'],
                       np.where(dynamic[..., None], expected.velocity, pbd['velocity']).astype(pbd['velocity'].dtype))
    sim.step()


def test_mpm_pbd_exchange_without_points_keeps_particles():
    """With no valid material point no impulse is exchanged, so the MPM particle velocities stay as they were."""
    use = ops.Use('mpm_pbd_exchange', bindings=BINDINGS, weights=WEIGHTS, compliance=COMPLIANCE,
                  point_valid=np.zeros((NENV, 1), bool))
    sim = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(use,))
    before = sim.solver('mpm').read('particle_velocity')['particle_velocity'].copy()
    call(sim, use)
    assert_array_equal(sim.solver('mpm').read('particle_velocity')['particle_velocity'], before)


def test_pbd_environment_switched_off_keeps_its_velocities():
    """PBD ``enabled`` false in environment 1: its PBD nodes take inverse mass zero and keep their velocity."""
    sim = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(USE,))
    enabled = np.ones(NENV, bool)
    enabled[1] = False
    sim.solver('pbd').write(enabled=enabled)
    before = sim.solver('pbd').read('velocity')['velocity'].copy()
    call(sim, USE)
    assert_array_equal(sim.solver('pbd').read('velocity')['velocity'][1], before[1])


@pytest.mark.parametrize('field', ['pbd_velocity', 'pbd_position', 'particle_velocity'])
def test_diverged_row_does_not_exchange(field):
    """A NaN in environment 1 (the velocity or position of a bound PBD node, or the velocity of an active MPM
    particle) neither spreads to the other topic nor stops the batch: both topics of that row keep their
    velocities, and environment 0 exchanges as in the run without the NaN."""
    from neuron_sim.runtime import attach

    clean = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(USE,))
    held = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(USE,))
    if field == 'particle_velocity':
        frame = held.solver('mpm').read('particle_velocity', 'particle_valid')
        value = frame['particle_velocity'].copy()
        value[1, int(np.flatnonzero(frame['particle_valid'][1])[0])] = np.nan
        held.solver('mpm').write(particle_velocity=value)
    else:
        name = field.partition('_')[2]
        value = held.solver('pbd').read(name)[name].copy()
        value[1, int(BINDINGS[0, 0])] = np.nan
        attach.write_state(held, **{field: value})
    before = {'mpm': held.solver('mpm').read('particle_velocity')['particle_velocity'].copy(),
              'pbd': held.solver('pbd').read('velocity')['velocity'].copy()}
    call(clean, USE)
    call(held, USE)
    for topic, name in (('mpm', 'particle_velocity'), ('pbd', 'velocity')):
        actual = held.solver(topic).read(name)[name]
        assert_array_equal(actual[0], clean.solver(topic).read(name)[name][0], err_msg=name)
        assert_array_equal(actual[1], before[topic][1], err_msg=name)
