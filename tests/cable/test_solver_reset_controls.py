"""A reset cable environment steps with the controls of its Sim, on every device.

``Sim.reset`` puts a row's bound frame back to the target of ``Options``, packed with the controls of that first bind.
The controls themselves are not row state: the cable keeps them on the host (``Options(controls=...)`` and those given
to ``write``), as it does across a restore. So the rule is the restore rule of
tests/cable/test_solver_restore_controls.py: the first step after a reset binds the reset rows with the Sim's current
controls, on every device, and a reset row steps as the same row of a fresh Sim whose ``Options`` carry those
controls.

Before, the simulator stepped a reset row once with the attach-time controls (the row kept its reset frame) and bound
the current ones from its second step on, while the resident program of trainium went on with the attach-time
controls until the next ``write`` (position 0.18 apart after two steps here).

``schedule`` runs a reset pattern on a device and records the committed snapshot (and, with
``transport='material'``, the added fields) and the time after every step. Trainium (trainium code, every launch in
the NKI simulator, tests/support/simulated_trainium.py) gives the simulator's record bit for bit.
tests/chip/cable/test_solver_reset_controls.py runs the trainium cases on a NeuronCore. There is no cpu cable: attach
refuses the reference device (tests/cable/test_solver.py).
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_step_cable_behaviour import XML
from tests.cable.wiring.test_cable_material_transport_trainium import ADDED, FEED

COUNT = 4
# Controls other than those of the step entry cases (stiffness 0.125, speed -0.125).
OTHER = dict(stiffness=np.float32(4.0), speed=np.float32(-0.625))
PATTERNS = ('one', 'all', 'reset_then_restore', 'restore_then_reset', 'reset_then_write', 'twice')
STEPS = 6


def attached(device, transport='batch', controls=None):
    """A Sim on ``device`` with the first frame of the step entry cases, its controls updated by ``controls``."""
    from neuron_sim.sim import Sim

    target, given = cases.inputs(COUNT, 0, None)
    extra = {}
    if transport == 'material':
        marker = np.zeros((COUNT, 1, 5, 2), np.float32)
        marker[..., 0] = 1
        extra = dict(parameters={'cable_material_transport': FEED}, state={'cable_marker': marker})
    sim = Sim(XML, COUNT, device)
    sim.attach(ns.cable.Options(target, cases.MATERIALS, given | (controls or {}), transport=transport, **extra))
    return sim


def schedule(device, pattern, folder, transport='batch', after=None):
    """The records of ``pattern`` on ``device`` (``folder`` holds saved states): two steps with the attach-time
    controls, a write of ``OTHER``, two steps, the pattern, then ``STEPS`` steps; after each step the committed
    snapshot, the added fields of the transport and the time. ``after`` (optional) is called with the Sim after
    each step is recorded (tests/cable/core/test_cable_resident_steps.py ``follow``)."""
    sim = attached(device, transport)
    handle = sim.solver('cable')
    path = str(folder / f'{device}-{pattern}-{transport}.npz')
    records = []

    def step(count=1):
        for _ in range(count):
            sim.step()
            values = handle.committed()
            if transport == 'material':
                values.update(handle.read(*ADDED))
            values['time'] = sim.read('time')['time'].copy()
            records.append(values)
            if after is not None:
                after(sim)

    step(2)
    handle.write(**OTHER)
    step(2)
    if pattern == 'one':
        sim.reset([1])
    elif pattern == 'all':
        sim.reset()
    elif pattern == 'reset_then_restore':
        sim.save(path)                     # every row stepped, bound with OTHER
        sim.reset([0, 2])
        step()
        sim.restore(path)
    elif pattern == 'restore_then_reset':
        sim.save(path)
        step()
        sim.restore(path)
        sim.reset([3])
    elif pattern == 'reset_then_write':
        sim.reset([1])
        handle.write(speed=np.float32(-0.25))
    elif pattern == 'twice':
        sim.reset([2])
        step()
        sim.reset([2, 0])
    step(STEPS)
    return records


def fresh(device, transport='batch', controls=OTHER):
    """The committed snapshot after the first step of a Sim whose ``Options`` carry ``controls``."""
    sim = attached(device, transport, controls)
    sim.step()
    return sim.solver('cable').committed()


def assert_same(actual, expected):
    """Two records equal bit for bit, every field after every step (NaN where the other has NaN)."""
    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.keys() == want.keys()
        for name, value in want.items():
            equal(got[name], value, err_msg=f'record {index + 1}: {name}')


def assert_rows(actual, expected, rows):
    for name, value in expected.items():
        equal(actual[name][rows], value[rows], err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('transport', ['batch', 'material'])
def test_reset_row_steps_as_a_fresh_sim_with_the_current_controls(transport, tmp_path):
    """On the simulator the first step after ``Sim.reset([1])`` gives row 1 of a fresh Sim attached with the
    controls written since (``OTHER``) bit for bit, and the other rows go on as without the reset. The controls
    matter: the fresh Sim with the attach-time controls differs."""
    records = schedule('sim', 'one', tmp_path, transport)
    after = records[4]
    assert_rows(after, fresh('sim', transport), [1])
    plain = attached('sim', transport)
    handle = plain.solver('cable')
    plain.step(2)
    handle.write(**OTHER)
    plain.step(3)
    assert_rows(after, handle.committed(), [0, 2, 3])
    first = fresh('sim', transport, {})
    assert not np.array_equal(np.nan_to_num(after['position'][1]), np.nan_to_num(first['position'][1]))


@pytest.mark.simulator
def test_reset_of_every_row_is_a_fresh_sim_with_the_current_controls(tmp_path):
    """``Sim.reset()`` of the whole batch after a write: the next steps are those of a fresh Sim with ``OTHER``."""
    records = schedule('sim', 'all', tmp_path)
    sim = attached('sim', controls=OTHER)
    for step in range(STEPS):
        sim.step()
        want = sim.solver('cable').committed()
        assert_rows(records[4 + step], want, slice(None))


@pytest.mark.simulator
@pytest.mark.parametrize('pattern', PATTERNS)
def test_trainium_reset_as_on_the_simulator(pattern, tmp_path):
    """Each reset pattern on trainium (launches in the NKI simulator) gives the simulator's record bit for bit, every
    field after every step; before, ``one`` parted at the second step after the reset."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        actual = schedule('trn', pattern, tmp_path)
    assert_same(actual, schedule('sim', pattern, tmp_path))


@pytest.mark.simulator
@pytest.mark.parametrize('pattern', ['one', 'reset_then_restore'])
def test_trainium_reset_with_material_transport_as_on_the_simulator(pattern, tmp_path):
    """``transport='material'`` binds before every step on both devices; a reset row there is kept by that bind
    (it has not stepped) and takes the current controls first, as on the simulator, bit for bit with the
    transported mass, momentum, markers and scalar."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        actual = schedule('trn', pattern, tmp_path, 'material')
    assert_same(actual, schedule('sim', pattern, tmp_path, 'material'))


@pytest.mark.simulator
@pytest.mark.parametrize('pattern', PATTERNS)
def test_trainium_step_after_a_reset_reads_nothing_back(pattern, tmp_path):
    """A resident step reads nothing back from the device and writes nothing to it, after a reset or a restore
    too: the reset and the restore bind their rows with the current controls when they happen
    (``step_cable.Cable.reset_rows``, ``restored_rows``), not in the step (tests/chip/cable/test_cable_resident.py
    measures a step after ``Sim.reset`` with every transfer refused; chip day r2 found the bind reading the frame
    back there). Every step after the first, which allocates the step's storage, runs with the host reads and
    writes of the in-memory runtime refused, and the records are those of the simulator bit for bit."""
    from unittest import mock

    from neuron_sim.sim import Sim
    from tests.support import simulated_trainium

    step, count = Sim.step, []

    def refuse(*args, **kwargs):
        raise AssertionError('a transfer during a resident step')

    def stepping(self, *args, **kwargs):
        count.append(1)
        if len(count) == 1:
            return step(self, *args, **kwargs)
        with mock.patch.object(simulated_trainium.Tensor, 'numpy', refuse), \
                mock.patch.object(simulated_trainium.Tensor, 'write_from_numpy', refuse), \
                mock.patch.object(simulated_trainium.Runtime, 'tensor_write_from_pybuffer', refuse):
            return step(self, *args, **kwargs)

    with simulated_trainium.trainium(), mock.patch.object(Sim, 'step', stepping):
        actual = schedule('trn', pattern, tmp_path)
    assert len(count) == 4 + STEPS + (pattern in ('reset_then_restore', 'restore_then_reset', 'twice'))
    assert_same(actual, schedule('sim', pattern, tmp_path))


def low_level(device, reset, after=None):
    """``step_cable.enable``: a step, ``prepare(**OTHER)``, a step, ``Sim.reset(reset)``, three steps; the snapshot
    after the last four. ``after`` (optional) is called with the Sim after every step (tests/cable/core/
    test_cable_resident_steps.py ``follow``)."""
    from neuron_sim.cable.core import step_cable
    from neuron_sim.sim import Sim

    sim = Sim(XML, COUNT, device)
    target, controls = cases.inputs(COUNT, 0, None)
    cable = step_cable.enable(sim, target, cases.MATERIALS, **controls)
    sim.step()
    if after is not None:
        after(sim)
    cable.prepare(**OTHER)
    snapshots = []
    for step in range(4):
        if step == 1:
            sim.reset(reset)
        sim.step()
        snapshots.append(cable.read())
        if after is not None:
            after(sim)
    return snapshots


@pytest.mark.simulator
def test_enable_reset_rows_take_the_current_controls():
    """The frame owner of ``step_cable.enable`` hears ``Sim.reset`` too: its reset row steps as a fresh owner whose
    controls are ``OTHER``, on the simulator and on trainium (launches in the NKI simulator) bit for bit."""
    from neuron_sim.cable.core import step_cable
    from neuron_sim.sim import Sim
    from tests.support.simulated_trainium import trainium

    expected = low_level('sim', [1])
    sim = Sim(XML, COUNT, 'sim')
    target, controls = cases.inputs(COUNT, 0, None)
    cable = step_cable.enable(sim, target, cases.MATERIALS, **(controls | OTHER))
    sim.step()
    assert_rows(expected[1], cable.read(), [1])
    with trainium():
        actual = low_level('trn', [1])
    for got, want in zip(actual, expected, strict=True):
        assert_rows(got, want, slice(None))


def _split(records):
    """``(snapshots, times)`` of the records of ``schedule``, as ``check`` and ``check_followed`` take them."""
    snapshots = [{name: value for name, value in record.items() if name != 'time'} for record in records]
    return snapshots, [record['time'] for record in records]


def chip_like(fault=None, ulps=1):
    """A context manager factory: the in-memory trainium standing in for a NeuronCore whose rounding differs from
    the NKI simulator's, its exact reciprocal (``nisa.reciprocal``, the cable step's ``recip_exact``) ``ulps`` ulp
    high, and with ``fault`` a chip that computes something else:

    - ``'kernel'``: the reciprocal 2**-12 high, a kernel that is wrong on its own inputs;
    - ``'lost_reset'``: the device writes of ``Sim.reset`` do not land (stale rows);
    - ``'lost_controls'``: a reset does not bind the frames again with the current controls
      (``step_cable.Cable.rebind`` does nothing), so the reset row goes on with the controls of ``Options`` (the
      trainium behaviour before 95ae8767).
    """
    from contextlib import contextmanager
    from unittest import mock

    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.cable.core import step_cable
    from neuron_sim.sim import Sim
    from tests.support import simulated_trainium

    scale = 1 + (2.0 ** -12 if fault == 'kernel' else ulps * 2.0 ** -23)

    @contextmanager
    def chip():
        exact = nisa.reciprocal
        write = simulated_trainium.Runtime.tensor_write_from_pybuffer
        reset, rebind = Sim.reset, step_cable.Cable.rebind
        dropping = []

        def reciprocal(dst, data, **kwargs):
            exact(dst=dst, data=data, **kwargs)
            nisa.tensor_scalar(dst=dst, data=dst, op0=nl.multiply, operand0=scale, engine=nisa.vector_engine)

        def written(self, ref, array, offset):
            return None if dropping else write(self, ref, array, offset)

        def resetting(self, *args, **kwargs):
            if fault == 'lost_reset':
                dropping.append(True)
            try:
                return reset(self, *args, **kwargs)
            finally:
                dropping.clear()

        with simulated_trainium.trainium(), mock.patch.object(nisa, 'reciprocal', reciprocal), \
                mock.patch.object(simulated_trainium.Runtime, 'tensor_write_from_pybuffer', written), \
                mock.patch.object(Sim, 'reset', resetting), \
                mock.patch.object(step_cable.Cable, 'rebind',
                                  (lambda self, rows: None) if fault == 'lost_controls' else rebind):
            yield

    return chip


@pytest.mark.simulator
def test_chip_rounding_propagates_past_the_single_step_bound(tmp_path):
    """Why tests/chip/cable checks with ``check_followed``: a chip whose reciprocal is one ulp off the NKI
    simulator's (``chip_like``) steps each time within 0.1 of the kernel bound from the same state, yet its records
    part from the simulator's by more than that bound by the sixth step of the ``one`` pattern, on row 3, which the
    pattern does not reset (chip day r2 failed there with 1.44). The carried bound holds it."""
    from tests.cable.core.test_cable_resident_steps import check, check_followed, follow

    expected = _split(schedule('sim', 'one', tmp_path))
    run = lambda device, after: _split(schedule(device, 'one', tmp_path, after=after))  # noqa: E731
    followed = follow(run, chip_like())
    with pytest.raises(AssertionError, match=r"step [1-9]\d*: \('(predicted_)?position'"):
        check(followed[0], expected)
    check_followed(*followed, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('fault, message', [('kernel', r"step 1: \("), ('lost_reset', 'launch 5: input'),
                                            ('lost_controls', 'launch 5: input controls')])
def test_carried_bound_still_fails_a_chip_that_computes_otherwise(fault, message, tmp_path):
    """The carried bound is no blanket: a kernel that is wrong on its own inputs fails the step-for-step check, and
    a reset or a control bind that does not land on the chip fails the launch inputs check at the first launch after
    the reset."""
    from tests.cable.core.test_cable_resident_steps import check_followed, follow

    expected = _split(schedule('sim', 'one', tmp_path))
    run = lambda device, after: _split(schedule(device, 'one', tmp_path, after=after))  # noqa: E731
    with pytest.raises(AssertionError, match=message):
        check_followed(*follow(run, chip_like(fault)), expected)
