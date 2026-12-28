"""The resident cable program of trainium over many steps, next to the simulator's cable step.

On trainium the cable steps with the resident program (``cable_resident``): its commit (``restored``, the payout
in ``diagnostics``, ``old_ids``, ``masks``) stays in device memory and is the next step's previous state, and a
frame bind writes only the frame inputs. On the simulator the host binds each frame with the last commit as the
previous state (``step_cable.Cable.prepare``). ``trajectory`` steps the cable of the step entry cases (seven
environments: every row kind of ``initial``) for ``STEPS`` steps, the next frame bound after each step
(``sim.solver('cable').write()``, what ``Scene.step`` does), and gives the committed snapshot after each step.
``check`` compares two trajectories with the bound of the cable unit tests (``cases.check``: 16 float32 eps of
1 + |value|, three rounds for tension and reaction, the fixed and empty nodes bit for bit).

The simulator tests run trainium code whose launches run in the NKI simulator (tests/support/simulated_trainium.py);
tests/chip/cable/test_cable_resident_steps.py runs the same trajectories on a NeuronCore.

``sim.step`` without a bind goes on from the last commit on both devices (``test_unbound_steps``): the resident
program reads its last commit as the next step's previous state, and on the simulator ``sim.step`` binds the next
frame from the last commit first (``Solver.before_step``), what ``write()`` with no change does.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.cable.core import cable_step_state as schema
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_step_cable_behaviour import XML

COUNT = 7
STEPS = 20


def options(frame, count=COUNT, terms=()):
    """The cable Options of frame ``frame`` of the step entry cases: frame 0 is ``initial``; frames 1 and 2 are
    built on the commit of one simulator step (a moved and moving end, a new grid on some rows)."""
    from neuron_sim.sim import Sim

    target, controls = cases.inputs(count, 0, None)
    if frame:
        sim = Sim(XML, count, 'sim')
        sim.attach(ns.cable.Options(target, cases.MATERIALS, controls))
        sim.step()
        target, controls = cases.inputs(count, frame, sim.solver('cable').read())
    return ns.cable.Options(target, cases.MATERIALS, controls, terms=terms)


def trajectory(device, frame, steps=STEPS, bind=True, terms=()):
    """The committed cable snapshot after each of ``steps`` steps on ``device``, and the Sim's time after each;
    with ``bind`` the next frame is bound after every step. ``terms`` are the cable ``Options.terms``."""
    from neuron_sim.sim import Sim

    sim = Sim(XML, COUNT, device)
    sim.attach(options(frame, terms=terms))
    handle = sim.solver('cable')
    snapshots, times = [], []
    for _ in range(steps):
        sim.step()
        snapshots.append(handle.committed())
        times.append(sim.read('time')['time'].copy())
        if bind:
            handle.write()
    return snapshots, times


def check(actual, expected):
    """Every step of ``actual`` within the cable bound of ``expected`` (``cases.check``), every field, and the
    same time."""
    for step, (got, want) in enumerate(zip(actual[0], expected[0], strict=True)):
        try:
            cases.check(got, want, tuple(schema.AXES))
        except AssertionError as error:
            raise AssertionError(f'step {step + 1}: {error}') from error
    for got, want in zip(actual[1], expected[1], strict=True):
        np.testing.assert_array_equal(got, want)


def moved(snapshots):
    """The largest change of a node position over the trajectory (the cable is not frozen)."""
    first, last = (np.nan_to_num(snapshot['position']) for snapshot in (snapshots[0], snapshots[-1]))
    return float(np.abs(last - first).max())


@pytest.mark.simulator
@pytest.mark.parametrize('frame', [0, 1, 2])
def test_bound_steps_as_on_the_simulator(frame):
    """Twenty steps with a frame bound after each: the resident program (trainium code, launches in the NKI
    simulator) gives the simulator's commit after every step, and it launches its two leaves every step."""
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        actual = trajectory('trn', frame)
    expected = trajectory('sim', frame)
    check(actual, expected)
    assert moved(expected[0]) > .1
    assert runtime.executed.count('cable_handoff') == runtime.executed.count('cable_step_entry') == STEPS


def assert_same(actual, expected):
    """Two trajectories equal bit for bit: every field after every step, and the time."""
    for step, (got, want) in enumerate(zip(actual[0], expected[0], strict=True)):
        for name, value in want.items():
            np.testing.assert_array_equal(got[name], value, err_msg=f'step {step + 1}: {name}')
    for got, want in zip(actual[1], expected[1], strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.simulator
@pytest.mark.parametrize('frame', [0, 2])
def test_unbound_steps_on_the_simulator(frame):
    """``sim.step`` with no bind in between, on the simulator: each step binds the next frame from the last commit
    first, so the cable goes on as with ``write()`` after every step, bit for bit, and it moves."""
    steps = 5
    unbound = trajectory('sim', frame, steps, bind=False)
    assert_same(unbound, trajectory('sim', frame, steps))
    assert moved(unbound[0]) > 0
    assert not any(np.array_equal(np.nan_to_num(unbound[0][0]['position']), np.nan_to_num(snapshot['position']))
                   for snapshot in unbound[0][1:])


@pytest.mark.simulator
def test_unbound_steps():
    """``sim.step`` with no bind in between gives the same cable on both devices: the resident program (trainium
    code, launches in the NKI simulator) steps from its last commit, as the simulator does."""
    from tests.support.simulated_trainium import trainium

    steps = 5
    with trainium():
        unbound = trajectory('trn', 0, steps, bind=False)
    check(unbound, trajectory('sim', 0, steps, bind=False))
    assert moved(unbound[0]) > 0


@pytest.mark.simulator
def test_unbound_steps_with_a_load_term():
    """A ``before`` term that loads the bound frame (``cable_buoyancy``, ``Solver.load``) loads the coming step
    only: with no bind in between the next step binds its frame from the last commit first on both devices, so the
    loads do not pile up. The simulator gives what ``write()`` after every step gives, bit for bit, and the
    resident program (launches in the NKI simulator) gives the simulator's commit."""
    from tests.cable.wiring.test_cable_buoyancy import WATER
    from tests.support.simulated_trainium import trainium

    steps = 4
    terms = (ns.ops.Use('cable_buoyancy', **WATER),)
    unbound = trajectory('sim', 0, steps, bind=False, terms=terms)
    assert_same(unbound, trajectory('sim', 0, steps, terms=terms))
    with trainium():
        check(trajectory('trn', 0, steps, bind=False, terms=terms), unbound)
