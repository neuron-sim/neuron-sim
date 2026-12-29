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

from contextlib import contextmanager, nullcontext
from unittest import mock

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


def trajectory(device, frame, steps=STEPS, bind=True, terms=(), after=None):
    """The committed cable snapshot after each of ``steps`` steps on ``device``, and the Sim's time after each;
    with ``bind`` the next frame is bound after every step. ``terms`` are the cable ``Options.terms``; ``after``
    (optional) is called with the Sim after each step is recorded, before the bind (``follow``)."""
    from neuron_sim.sim import Sim

    sim = Sim(XML, COUNT, device)
    sim.attach(options(frame, terms=terms))
    handle = sim.solver('cable')
    snapshots, times = [], []
    for _ in range(steps):
        sim.step()
        snapshots.append(handle.committed())
        times.append(sim.read('time')['time'].copy())
        if after is not None:
            after(sim)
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


def _host_copy(tensors):
    return [None if tensor is None else tensor.numpy() for tensor in tensors]


@contextmanager
def _launch_inputs(records):
    """Within the block every resident program launch of device "trainium" first appends the host copy of each of
    its input tensors (``{name: [batch arrays]}``) to ``records``."""
    from neuron_sim.runtime import device as _device

    original = _device._resident_launch

    def launch(program, data, launches, transfers):
        names = sorted(program.specs.keys() - program.slots.keys())
        records.append({name: _host_copy(data.tensors[name]) for name in names})
        return original(program, data, launches, transfers)

    with mock.patch.object(_device, '_resident_launch', launch):
        yield records


def _resident_state(sim):
    """The host copy of every tensor of the resident batch of a trainium Sim."""
    return {name: _host_copy(tensors) for name, tensors in sim._data.tensors.items()}


def _load(sim, state):
    """Write ``state`` (:func:`_resident_state` of another Sim built alike) into the resident batch of ``sim``."""
    assert sim._data.tensors.keys() == state.keys()
    for name, values in state.items():
        for tensor, value in zip(sim._data.tensors[name], values, strict=True):
            assert (tensor is None) == (value is None), name
            if tensor is not None:
                tensor.write_from_numpy(value)


def follow(run, device=None):
    """Run ``run`` (``run(device, after)``: a schedule that calls ``after(sim)`` after each step, returning
    ``(snapshots, times)``) on device "trainium" and again on the in-memory trainium of
    tests/support/simulated_trainium.py (the trainium code, its launches in the NKI simulator), which is the
    simulator's cable step bit for bit (``test_bound_steps_as_on_the_simulator``). The second run follows the first:
    after each step the whole resident batch of the first is written into it, before anything else the schedule
    does (a bind, a write, a reset, a save, a restore). So each of its steps is the simulator's step from the state
    the first run had reached, and goes through the same host path from there.

    ``device`` is a context manager factory the first run is made in (default: none, a NeuronCore).

    Returns ``(actual, stepped, launched, replayed)``: the records of both runs and, for each resident launch of
    each, the host copy of its inputs (:func:`check_followed`)."""
    from tests.support.simulated_trainium import trainium

    states, launched, replayed = [], [], []
    with (device or nullcontext)(), _launch_inputs(launched):
        actual = run('trn', lambda sim: states.append(_resident_state(sim)))
    pending = iter(states)
    with trainium(), _launch_inputs(replayed):
        stepped = run('trn', lambda sim: _load(sim, next(pending)))
    return actual, stepped, launched, replayed


def check_followed(actual, stepped, launched, replayed, expected):
    """The chip check of the cable over many steps, with a bound that carries the float32 error of earlier steps.

    The cable step is a constraint solve over a long timestep (dt = 0.75): a difference in the state a step starts
    from reaches its outputs scaled by the step's own response, and a coordinate the step moves by a lot and leaves
    near 0 keeps the rounding of the large values it cancelled (row 3 of the reset schedule: 0.14, then -0.0004,
    then -0.38). So the 16 eps (1 + |value|) of one kernel step holds for one step from the same inputs, and two
    devices whose roundings differ part by more as the steps go on: a chip whose reciprocal is one ulp off the
    NKI simulator stays within 0.1 of the kernel bound step for step and parts from the simulator's trajectory by
    1.05 of it at the sixth step of the reset schedule and 1.45 at the twentieth of frame 0
    (tests/cable/test_solver_reset_controls.py ``chip_like``). The difference after step n is split as
    ``x_dev(n) - x_sim(n) = [K_dev(s_dev) - K_sim(s_dev)] + [K_sim(s_dev) - K_sim(s_sim)]``, ``s`` the state each
    device stepped from:

    1. Every resident launch of the device has the inputs of the followed run (``stepped``, :func:`follow`) bit for
       bit: the state the device reached, with the frames, controls and resets the host gave it. A launch that
       read a stale row, an old control or a reset that did not land differs here.
    2. ``K_dev(s_dev) - K_sim(s_dev)``: every step of the device is the followed run's step (the simulator's step
       from the same state) within the kernel bound, 16 eps (1 + |value|) (``cases.check``).
    3. Every step of the device is the simulator's (``expected``) within the kernel bound plus
       ``|K_sim(s_dev) - K_sim(s_sim)|``, the simulator's step from the device's state minus the simulator's own:
       the difference the step propagates from the earlier steps, computed, not assumed. The times are equal.
    """
    assert len(launched) == len(replayed) > 0
    for index, (got, want) in enumerate(zip(launched, replayed, strict=True)):
        assert got.keys() == want.keys(), index
        for name, values in want.items():
            for batch, (value, other) in enumerate(zip(got[name], values, strict=True)):
                same = (value is None and other is None) or (
                    value is not None and other is not None and value.shape == other.shape
                    and value.dtype == other.dtype and value.tobytes() == other.tobytes())
                assert same, f'launch {index + 1}: input {name} (batch {batch}) is not that of the followed run'
    check(actual, stepped)
    names = tuple(schema.AXES)
    for step, (got, want, near) in enumerate(zip(actual[0], expected[0], stepped[0], strict=True)):
        propagated = {name: np.abs(near[name].astype(np.float64) - want[name]) for name in names
                      if want[name].dtype == np.float32}
        try:
            cases.check(got, want, names, propagated)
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
