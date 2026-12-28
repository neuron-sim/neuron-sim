"""pbd_fem_interface on the joined pbd-fem link, against the operator on the positions both topics had at the start
of the step and the ones they just advanced to."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV, joined

CONSTANTS = dict(pbd_nodes=np.array([[1, 3], [2, 3]]), pbd_weights=np.array([[.5, .5], [.25, .75]], np.float32),
                 fem_nodes=np.array([[3, 1, 5], [0, 2, 1]]),
                 fem_weights=np.array([[.25, .25, .5], [1 / 3, 1 / 3, 1 / 3]], np.float32),
                 compliance=np.zeros((NENV, 2), np.float32), interface_valid=np.ones((NENV, 2), bool), iterations=2)


def test_pbd_fem_interface():
    plain, tied = joined(), joined(ops.Use('pbd_fem_interface', **CONSTANTS))
    start = plain.solver('fem').read('position')['position']
    plain.step()
    tied.step()
    fem = plain.solver('fem').read('position', 'inv_mass', 'fixed')
    pbd = plain.solver('pbd').read('original_position', 'position', 'inv_mass', 'fixed', 'valid')
    assert_array_equal(tied.solver('coupling').read('fem_start_position')['fem_start_position'], start)
    expected = ops.reference('pbd_fem_interface')(
        DT, pbd['original_position'], pbd['position'],
        np.where(pbd['valid'] & ~pbd['fixed'], pbd['inv_mass'], 0).astype(np.float32), pbd['valid'],
        CONSTANTS['pbd_nodes'], CONSTANTS['pbd_weights'], start, fem['position'],
        np.where(fem['fixed'], 0, fem['inv_mass']).astype(np.float32), np.ones(fem['fixed'].shape, bool),
        CONSTANTS['fem_nodes'], CONSTANTS['fem_weights'], CONSTANTS['compliance'], CONSTANTS['interface_valid'], 2)
    assert not np.array_equal(expected.pbd_position, pbd['position'])
    actual = tied.solver('fem').read('position', 'velocity')
    assert_array_equal(actual['position'], expected.fem_position)
    assert_array_equal(actual['velocity'], expected.fem_velocity)
    actual = tied.solver('pbd').read('position', 'velocity')
    assert_array_equal(actual['position'], expected.pbd_position)
    assert_array_equal(actual['velocity'], expected.pbd_velocity)
    kept = tied.solver('coupling').read('interface_multiplier', 'interface_history_valid')
    assert_array_equal(kept['interface_multiplier'], expected.multiplier)
    assert_array_equal(kept['interface_history_valid'], expected.history_valid)


def test_start_follows_the_qualified_fem_position():
    """Cloth attached too: FEM ``position`` is stored as ``fem_position``, and the start stage reads it there."""
    from neuron_sim.runtime import attach
    from neuron_sim.sim import Sim
    from tests.cloth.wiring.case import panel
    from tests.coupling.wiring.test_fem_pbd_binding import XML, topics

    model, snapshot = panel(NENV)
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*topics(), ns.cloth.Options(model, snapshot, dt=DT),
               ns.coupling.Options(ns.coupling.Link('fem', 'pbd'),
                                   terms=(ops.Use('pbd_fem_interface', **CONSTANTS),)))
    assert attach.field(sim, 'fem', 'position') == 'fem_position'
    start = sim.solver('fem').read('position')['position']
    sim.step()
    assert_array_equal(sim.solver('coupling').read('fem_start_position')['fem_start_position'], start)


def test_pbd_environment_switched_off_keeps_its_pbd_state():
    """PBD ``enabled`` false in environment 1: its PBD state does not change across a step, environment 0 runs as
    with every environment switched on."""
    every, frozen = (joined(ops.Use('pbd_fem_interface', **CONSTANTS)) for _ in range(2))
    frozen.solver('pbd').write(enabled=np.array([True, False]))
    before = frozen.solver('pbd').read('position', 'velocity')
    every.step()
    frozen.step()
    after = frozen.solver('pbd').read('position', 'velocity')
    expected = every.solver('pbd').read('position', 'velocity')
    for name in before:
        assert_array_equal(after[name][1], before[name][1])
        assert_array_equal(after[name][0], expected[name][0])
    assert np.all(np.isfinite(frozen.solver('fem').read('position', 'velocity')['velocity']))


def test_a_diverged_pbd_row_keeps_both_sides_and_the_other_row_ties_on():
    """A NaN on a tied PBD node of environment 0: the link holds that row (no tie, FEM and PBD as their advances
    left them, multipliers kept), ``diverged()`` names it, environment 1 matches a clean run, and ``sim.reset`` of
    the row recovers it."""
    from neuron_sim.runtime import attach

    bad, good = 0, 1

    def poisoned(*terms):
        # attached clean, so the reset table stays finite; the NaN is written after attach
        sim = joined(*terms)
        value = sim.solver('pbd').read('position')['position'].copy()
        value[bad, 1] = np.nan
        # the pbd step extension declares its fields as pbd_<field>
        attach.write_state(sim, **attach.qualified(sim, 'pbd', {'pbd_position': value}))
        return sim

    held, clean, plain = poisoned(ops.Use('pbd_fem_interface', **CONSTANTS)), \
        joined(ops.Use('pbd_fem_interface', **CONSTANTS)), poisoned()
    before = held.solver('coupling').read('interface_multiplier', 'interface_history_valid')
    for sim in (held, clean, plain):
        sim.step()
    assert_array_equal(held.solver('coupling').diverged(), [True, False])
    for topic in ('fem', 'pbd'):
        actual = held.solver(topic).read('position', 'velocity')
        expected = clean.solver(topic).read('position', 'velocity')
        alone = plain.solver(topic).read('position', 'velocity')
        for name in actual:
            assert_array_equal(actual[name][good], expected[name][good])
            assert_array_equal(actual[name][bad], alone[name][bad])
    assert np.isfinite(held.solver('fem').read('position')['position'][bad]).all()
    kept = held.solver('coupling').read('interface_multiplier', 'interface_history_valid')
    expected = clean.solver('coupling').read('interface_multiplier', 'interface_history_valid')
    for name in kept:
        assert_array_equal(kept[name][bad], before[name][bad])
        assert_array_equal(kept[name][good], expected[name][good])
    held.reset([bad])
    assert not held.solver('coupling').diverged().any()


def test_a_nan_kept_multiplier_holds_its_row():
    """A non-finite multiplier kept with ``interface_history_valid`` used to be dropped without notice by the warm
    start; now its row holds and ``diverged()`` names it."""
    constants = dict(CONSTANTS, warm_start=True)
    held, clean = joined(ops.Use('pbd_fem_interface', **constants)), joined(ops.Use('pbd_fem_interface', **constants))
    for sim in (held, clean):
        sim.step()
    handle = held.solver('coupling')
    kept = handle.read('interface_multiplier', 'interface_history_valid')
    kept['interface_history_valid'][0, 0] = True
    kept['interface_multiplier'][0, 0, 0] = np.nan
    handle.write(**kept)
    assert_array_equal(handle.diverged(), [True, False])
    for sim in (held, clean):
        sim.step()
    after = handle.read('interface_multiplier', 'interface_history_valid')
    expected = clean.solver('coupling').read('interface_multiplier', 'interface_history_valid')
    for name in after:
        assert_array_equal(after[name][0], kept[name][0])
        assert_array_equal(after[name][1], expected[name][1])
    assert np.isfinite(held.solver('fem').read('position')['position']).all()


@pytest.mark.simulator
def test_start_stage_kernel_on_the_simulator():
    """On the simulator (as on trainium) the start stage launches its one-copy kernel inside the step: the link's
    ``fem_start_position`` is the FEM position the step started from, bit for bit."""
    from unittest import mock

    from neuron_sim.coupling.wiring import pbd_fem_interface
    from neuron_sim.sim import Sim
    from tests.coupling.wiring.test_fem_pbd_binding import XML, topics

    with mock.patch.object(pbd_fem_interface, 'start_kernel', wraps=pbd_fem_interface.start_kernel) as built:
        sim = Sim(XML, NENV, 'sim')
        sim.attach(*topics(), ns.coupling.Options(ns.coupling.Link('fem', 'pbd'),
                                                  terms=(ops.Use('pbd_fem_interface', **CONSTANTS),)))
        for _ in range(2):
            start = sim.solver('fem').read('position')['position']
            sim.step()
            assert_array_equal(sim.solver('coupling').read('fem_start_position')['fem_start_position'], start)
    assert built.called
