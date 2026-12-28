"""sph_mpm_heat_exchange on the joined mpm-sph link, against the operator on the grid the MPM particles form after
the step, with the node heat gathered back to the MPM particles."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.coupling.wiring.test_mpm_fem_heat_exchange import against_reference
from tests.coupling.wiring.test_mpm_sph_heat import joined, mpm_options
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

CONSTANTS = dict(specific_heat=2., heat_capacity=4., conductance=3.)


@pytest.mark.simulator
def test_sph_mpm_heat_exchange_on_simulator():
    against_reference(lambda: (mpm_options(), ns.sph.Options(CONFIG, state(nenv=NENV))),
                      ops.Use('sph_mpm_heat_exchange', **CONSTANTS), {'mpm': ('temperature',), 'sph': ('temperature',)})


@pytest.mark.simulator
def test_sph_mpm_heat_exchange_grid_on_simulator():
    """On the simulator the row forms the node capacity and temperature and gathers the node heat with the kernel of
    mpm_heat_transfer (two builds per set of environments sharing a grid), never with its NumPy reference, so no part
    of the row runs on the host; the temperatures it writes are those of the cpu row within 16 float32 eps of
    1 + |value|, the bound of against_reference."""
    from unittest import mock

    from neuron_sim.coupling.wiring import _joined
    from neuron_sim.sim import Sim
    from tests.coupling.wiring.test_cloth_cable_coupling import call
    from tests.coupling.wiring.test_mpm_sph_heat import XML

    use = ops.Use('sph_mpm_heat_exchange', **CONSTANTS)
    kernel, reference = ops.locate('mpm_heat_transfer', 'kernel'), ops.locate('mpm_heat_transfer', 'reference')
    written = []
    for device in ('sim', 'reference'):
        sim = Sim(XML, NENV, device)
        sim.attach(mpm_options(), ns.sph.Options(CONFIG, state(nenv=NENV)),
                   ns.coupling.Options(ns.coupling.Link('mpm', 'sph'), terms=(use,)))
        sim.step()
        _, groups = _joined.mpm_grids(sim, sim.solver('mpm').read('grid_position')['grid_position'])
        with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
              mock.patch.object(reference, 'run', wraps=reference.run) as numpy):
            call(sim, use)
        if device == 'sim':
            assert build.call_count == 2 * len(groups) and not numpy.called, (build.call_count, numpy.call_count)
        else:
            assert numpy.call_count == 2 * len(groups) and not build.called
        written.append([sim.solver(topic).read('temperature')['temperature'] for topic in ('mpm', 'sph')])
    for actual, expected in zip(*written, strict=True):
        expected = expected.astype(np.float64)
        error = np.abs(actual - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
        assert np.isfinite(actual).all() and error.max() <= 1, float(error.max())


def test_sph_mpm_heat_exchange():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    use = ops.Use('sph_mpm_heat_exchange', **CONSTANTS)
    plain = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'))
    heated = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'), terms=(use,))
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                     'temperature')
    fluid = plain.solver('sph').read('pos', 'temperature', 'valid')
    mass, valid = frame['particle_mass'], frame['particle_valid']
    heat = np.full(mass.shape, 2, np.float32)
    origin, spacing = grid(frame)
    node, weight, _, _ = _stencil(frame['particle_position'], valid, origin, spacing, GRID_SHAPE)
    nodes = ops.reference('mpm_heat_transfer')(mass, heat, frame['temperature'], valid, node.astype(np.int32),
                                               weight, weight > 0, np.asarray(GRID_SHAPE), 0, np.float32(0))
    sph_node, sph_weight, _, _ = _stencil(fluid['pos'].astype(np.float32), fluid['valid'], origin, spacing,
                                          GRID_SHAPE)
    shape = fluid['temperature'].shape
    expected = ops.reference('sph_mpm_heat_exchange')(
        fluid['temperature'].astype(np.float32), nodes.grid_temperature, np.full(shape, 4, np.float32),
        nodes.grid_capacity, sph_node.astype(np.int32), 3 * sph_weight, DT, fluid['valid'], nodes.grid_capacity > 0,
        sph_weight > 0)
    gathered = ops.reference('mpm_heat_transfer')(mass, heat, frame['temperature'], valid, node.astype(np.int32),
                                                  weight, weight > 0, np.asarray(GRID_SHAPE), 0, np.float32(1),
                                                  boundary_power=expected.grid_heat)
    assert np.any(expected.heat != 0)
    assert_allclose(heated.solver('sph').read('temperature')['temperature'],
                    expected.particle_temperature.astype(fluid['temperature'].dtype))
    assert_allclose(heated.solver('mpm').read('temperature')['temperature'], gathered.particle_temperature)
    before = (4 * fluid['temperature']).sum() + (mass * heat * frame['temperature']).sum()
    after = (4 * expected.particle_temperature).sum() + (mass * heat * gathered.particle_temperature).sum()
    assert_allclose(after, before, rtol=1e-6)


def test_nan_mpm_temperature_does_not_spread():
    """A valid MPM particle of environment 1 with a NaN temperature neither stops the batch nor spreads to the
    particles that share its nodes: it keeps its NaN, and every other particle of both topics takes the result of
    the operator with that particle not valid."""
    from neuron_sim.coupling.wiring import sph_mpm_heat_exchange as wiring
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    sim = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'))
    sim.step()
    # particles 0 and 1 of the frame are valid, particle 2 is not; particle 0, the one inside the grid, goes on
    # exchanging in environment 1
    slot = (1, 1)
    temperature = sim.solver('mpm').read('temperature')['temperature']
    temperature[slot] = np.nan
    sim.solver('mpm').write(temperature=temperature)
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                   'temperature')
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    valid = frame['particle_valid'].copy()
    assert valid[slot]
    valid[slot] = False
    # the wiring zeroes the values of the particle it takes out; a particle that is not valid passes as it is
    mass = frame['particle_mass'].astype(np.float32)
    mass[slot] = 0
    held = frame['temperature'].astype(np.float32)
    held[slot] = 0
    heat = np.full(mass.shape, 2, np.float32)
    origin, spacing = grid(frame)
    node, weight, _, _ = _stencil(frame['particle_position'], valid, origin, spacing, GRID_SHAPE)
    nodes = ops.reference('mpm_heat_transfer')(mass, heat, held, valid, node.astype(np.int32), weight, weight > 0,
                                               np.asarray(GRID_SHAPE), 0, np.float32(0))
    sph_node, sph_weight, _, _ = _stencil(fluid['pos'].astype(np.float32), fluid['valid'], origin, spacing,
                                          GRID_SHAPE)
    shape = fluid['temperature'].shape
    expected = ops.reference('sph_mpm_heat_exchange')(
        fluid['temperature'].astype(np.float32), nodes.grid_temperature, np.full(shape, 4, np.float32),
        nodes.grid_capacity, sph_node.astype(np.int32), 3 * sph_weight, DT, fluid['valid'], nodes.grid_capacity > 0,
        sph_weight > 0)
    gathered = ops.reference('mpm_heat_transfer')(mass, heat, held, valid, node.astype(np.int32), weight,
                                                  weight > 0, np.asarray(GRID_SHAPE), 0, np.float32(1),
                                                  boundary_power=expected.grid_heat)
    wiring.entry(sim, 'reference', **CONSTANTS)
    particle = gathered.particle_temperature.copy()
    particle[slot] = np.nan
    actual = sim.solver('mpm').read('temperature')['temperature']
    assert_allclose(actual, particle)
    assert np.isfinite(np.delete(actual[1], slot[1])).all()
    assert_allclose(sim.solver('sph').read('temperature')['temperature'],
                    expected.particle_temperature.astype(fluid['temperature'].dtype))
