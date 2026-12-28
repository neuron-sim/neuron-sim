"""sph_fem_heat_exchange on the joined sph-fem link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_fem_heat_exchange import against_reference
from tests.fem.core.test_fem_step_state import _case as fem_case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

CONSTANTS = dict(heat_capacity=4., node_capacity=1., faces=np.array([[3, 1, 5]]),
                 weights=np.array([[.25, .25, .5]], np.float32), smoothing_length=.5, conductance=2.)


def joined(*terms, device='reference'):
    """A Sim with the SPH and FEM unit cases attached together and, with ``terms``, the joined sph-fem link."""
    mesh, data = fem_case(NENV)
    options = (ns.sph.Options(CONFIG, state(nenv=NENV)), ns.fem.Options(mesh, data))
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('sph', 'fem'), terms=terms),)
    sim = Sim(XML, NENV, device)
    sim.attach(*options)
    return sim


def test_sph_fem_heat_exchange():
    plain, heated = joined(), joined(ops.Use('sph_fem_heat_exchange', **CONSTANTS))
    plain.step()
    heated.step()
    fluid = plain.solver('sph').read('pos', 'temperature', 'valid')
    solid = plain.solver('fem').read('position', 'temperature')
    mesh, _ = fem_case(NENV)
    expected = ops.reference('sph_fem_heat_exchange')(
        pos=fluid['pos'], temperature=fluid['temperature'], valid=fluid['valid'], reference=mesh.reference,
        tets=mesh.tets, position=solid['position'], node_temperature=solid['temperature'], dt=DT, **CONSTANTS)
    assert np.any(expected['sample_heat'] != 0)
    assert_array_equal(heated.solver('sph').read('temperature')['temperature'], expected['temperature'])
    assert_array_equal(heated.solver('fem').read('temperature')['temperature'], expected['node_temperature'])


@pytest.mark.simulator
def test_sph_fem_heat_exchange_on_simulator():
    against_reference(lambda: (ns.sph.Options(CONFIG, state(nenv=NENV)), ns.fem.Options(*fem_case(NENV))),
                      ops.Use('sph_fem_heat_exchange', **CONSTANTS), {'sph': ('temperature',), 'fem': ('temperature',)},
                      xml=XML)


def _poison(sim, field, node, env=1):
    """Write a NaN into the FEM ``field`` (``position`` or ``temperature``) of ``node`` in row ``env``."""
    from neuron_sim.runtime import attach

    value = sim.solver('fem').read(field)[field]
    value[env, node] = np.nan
    attach.write_state(sim, **attach.qualified(sim, 'fem', {field: value}))


@pytest.mark.parametrize(('field', 'node'), [('position', 0), ('temperature', 3)])
def test_diverged_fem_row_keeps_its_temperatures(field, node):
    """A NaN FEM position (any node) or temperature (a node a sample weights) in environment 1 neither stops the
    batch nor exchanges: both sides of that row keep the temperatures of the run without the term, and
    environment 0 exchanges as in the run without the NaN."""
    use = ops.Use('sph_fem_heat_exchange', **CONSTANTS)
    clean, held, plain = joined(use), joined(use), joined()
    _poison(held, field, node)
    _poison(plain, field, node)
    for sim in (clean, held, plain):
        sim.step()
    for topic in ('sph', 'fem'):
        actual = held.solver(topic).read('temperature')['temperature']
        assert_array_equal(actual[0], clean.solver(topic).read('temperature')['temperature'][0], err_msg=topic)
        assert_array_equal(actual[1], plain.solver(topic).read('temperature')['temperature'][1], err_msg=topic)
    assert not np.array_equal(clean.solver('fem').read('temperature')['temperature'][1],
                              plain.solver('fem').read('temperature')['temperature'][1])


def test_every_fem_row_diverged_leaves_the_temperatures():
    """With every environment's FEM diverged the term does not run: both temperatures are those of the run
    without the term."""
    use = ops.Use('sph_fem_heat_exchange', **CONSTANTS)
    held, plain = joined(use), joined()
    for sim in (held, plain):
        for env in range(NENV):
            _poison(sim, 'position', 0, env)
        sim.step()
    for topic in ('sph', 'fem'):
        assert_array_equal(held.solver(topic).read('temperature')['temperature'],
                           plain.solver(topic).read('temperature')['temperature'], err_msg=topic)
