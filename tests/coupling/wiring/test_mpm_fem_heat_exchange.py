"""mpm_fem_heat_exchange on the joined mpm-fem link, against the operator on the state both topics just advanced to.

``fem_options`` gives the FEM unit case; the other tests of the mpm-fem link import it. ``against_reference`` runs
a joined scene on the simulator next to the same scene on cpu; the simulator tests of the other joined terms import
it.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.coupling.wiring.test_mpm_sph_heat import XML, joined, mpm_options
from tests.fem.core.test_fem_step_state import _case as fem_case

FACES = np.array([[0, 1, 2]])
BARYCENTRIC = np.array([[1 / 3, 1 / 3, 1 / 3]], np.float32)
CONSTANTS = dict(specific_heat=2., faces=FACES, face_index=np.array([0]), barycentric=BARYCENTRIC,
                 fem_capacity=2., conductance=3.)


def fem_options(nenv=NENV):
    mesh, data = fem_case(nenv)
    return ns.fem.Options(mesh, data)


def against_reference(options, use, fields, xml=XML, steps=2):
    """Attach ``options()`` (the topics' Options) with the joined link of ``use`` on the simulator and on cpu, call
    the row once, then take ``steps`` coupled steps (the row runs inside each). After the call and after every step
    each of ``fields`` ({topic: names}) on the simulator is the cpu value within the operators' kernel bound, 16
    float32 eps times (1 + |value|); the call changes at least one of them, so the row did act, and on the simulator
    it builds the operator's kernel (the device entry ran, not the reference)."""
    from unittest import mock

    from neuron_sim.coupling.solver import _TERMS
    from neuron_sim.sim import Sim

    kernel = ops.locate(use.name, 'kernel')
    sims = []
    for device in ('sim', 'reference'):
        sim = Sim(xml, NENV, device)
        sim.attach(*options(), ns.coupling.Options(ns.coupling.Link(*_TERMS[use.name][0]), terms=(use,)))
        sims.append(sim)

    def state(sim):
        return {(topic, name): sim.solver(topic).read(name)[name].copy() for topic, names in fields.items()
                for name in names}

    before = state(sims[1])
    for stage in range(steps + 1):
        for sim in sims:
            with mock.patch.object(kernel, 'build', wraps=kernel.build) as build:
                if stage:
                    sim.step()
                else:
                    call(sim, use)
            assert build.called == (sim is sims[0]), (stage, sim._device)
        actual, expected = map(state, sims)
        if stage == 0:
            assert any(not np.array_equal(expected[key], before[key]) for key in before), 'the row changed nothing'
        for key, value in expected.items():
            value = value.astype(np.float64)
            error = np.abs(actual[key] - value) / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
            assert actual[key].shape == value.shape and np.isfinite(actual[key]).all(), (stage, key)
            assert error.max() <= 1, (stage, key, float(error.max()))


@pytest.mark.simulator
def test_mpm_fem_heat_exchange_on_simulator():
    against_reference(lambda: (mpm_options(), fem_options()), ops.Use('mpm_fem_heat_exchange', **CONSTANTS),
                      {'mpm': ('temperature',), 'fem': ('temperature',)})


def test_mpm_fem_heat_exchange():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    plain = joined(fem_options(), link=('mpm', 'fem'))
    heated = joined(fem_options(), link=('mpm', 'fem'), terms=(ops.Use('mpm_fem_heat_exchange', **CONSTANTS),))
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                     'temperature')
    solid = plain.solver('fem').read('position', 'temperature')
    mass = frame['particle_mass']
    origin, spacing = grid(frame)
    node, weight, _, _ = _stencil(frame['particle_position'], frame['particle_valid'], origin, spacing, GRID_SHAPE)
    held = solid['temperature']
    expected = ops.reference('mpm_fem_heat_exchange')(
        mass, np.full(mass.shape, 2, np.float32), frame['temperature'], frame['particle_valid'],
        node.astype(np.int32), weight, weight > 0, frame['grid_position'], FACES, np.zeros((NENV, 1), np.int64),
        np.broadcast_to(BARYCENTRIC, (NENV, 1, 3)).copy(), solid['position'].astype(np.float32),
        np.full(held.shape, 2, np.float32), held.astype(np.float32), spacing, np.full((NENV, 1), 3, np.float32), DT,
        fixed=np.zeros(held.shape, bool))
    assert_array_equal(heated.solver('mpm').read('temperature')['temperature'], expected.particle_temperature)
    assert_array_equal(heated.solver('fem').read('temperature')['temperature'],
                       expected.fem_temperature.astype(held.dtype))


@pytest.mark.parametrize('field', ['position', 'temperature'])
def test_diverged_fem_row_keeps_its_temperatures(field):
    """A NaN FEM position or temperature on a node of the bound triangle in environment 1 neither spreads into
    the MPM temperatures nor exchanges: both sides of that row keep the temperatures of the run without the term,
    and environment 0 exchanges as in the run without the NaN."""
    from neuron_sim.runtime import attach

    use = ops.Use('mpm_fem_heat_exchange', **CONSTANTS)
    clean = joined(fem_options(), link=('mpm', 'fem'), terms=(use,))
    held = joined(fem_options(), link=('mpm', 'fem'), terms=(use,))
    plain = joined(fem_options(), link=('mpm', 'fem'))
    for sim in (held, plain):
        value = sim.solver('fem').read(field)[field]
        value[1, FACES[0, 0]] = np.nan
        attach.write_state(sim, **attach.qualified(sim, 'fem', {field: value}))
    for sim in (clean, held, plain):
        sim.step()
    for topic in ('mpm', 'fem'):
        actual = held.solver(topic).read('temperature')['temperature']
        assert_array_equal(actual[0], clean.solver(topic).read('temperature')['temperature'][0], err_msg=topic)
        assert_array_equal(actual[1], plain.solver(topic).read('temperature')['temperature'][1], err_msg=topic)
    assert np.isfinite(held.solver('mpm').read('temperature')['temperature']).all()


def test_nan_mpm_temperature_leaves_only_that_particle_out():
    """A valid MPM particle of environment 1 with a NaN temperature neither stops the batch nor spreads: it keeps
    its NaN, and the other particles and the FEM exchange as the operator gives with that particle not valid."""
    from neuron_sim.coupling.wiring import mpm_fem_heat_exchange as wiring
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    sim = joined(fem_options(), link=('mpm', 'fem'))
    sim.step()
    # particles 0 and 1 of the frame are valid, particle 2 is not; particle 0, the one inside the grid, goes on
    # exchanging in environment 1
    slot = (1, 1)
    temperature = sim.solver('mpm').read('temperature')['temperature']
    temperature[slot] = np.nan
    sim.solver('mpm').write(temperature=temperature)
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                   'temperature')
    solid = sim.solver('fem').read('position', 'temperature')
    valid = frame['particle_valid'].copy()
    assert valid[slot]
    valid[slot] = False
    # the wiring zeroes the values of the particle it takes out; a particle that is not valid passes as it is
    mass = frame['particle_mass'].copy()
    mass[slot] = 0
    taken = frame['temperature'].copy()
    taken[slot] = 0
    origin, spacing = grid(frame)
    node, weight, _, _ = _stencil(frame['particle_position'], valid, origin, spacing, GRID_SHAPE)
    held = solid['temperature']
    expected = ops.reference('mpm_fem_heat_exchange')(
        mass.astype(np.float32), np.full(mass.shape, 2, np.float32),
        taken.astype(np.float32), valid, node.astype(np.int32), weight,
        weight > 0, frame['grid_position'], FACES, np.zeros((NENV, 1), np.int64),
        np.broadcast_to(BARYCENTRIC, (NENV, 1, 3)).copy(), solid['position'].astype(np.float32),
        np.full(held.shape, 2, np.float32), held.astype(np.float32), spacing, np.full((NENV, 1), 3, np.float32), DT,
        fixed=np.zeros(held.shape, bool))
    wiring.entry(sim, 'reference', **CONSTANTS)
    particle = expected.particle_temperature.copy()
    particle[slot] = np.nan
    assert_array_equal(sim.solver('mpm').read('temperature')['temperature'], particle)
    assert_array_equal(sim.solver('fem').read('temperature')['temperature'],
                       expected.fem_temperature.astype(held.dtype))
