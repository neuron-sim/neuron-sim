"""drive_tracking_view as a query: command tracking against the drives' lengths of a stepped pendula batch."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import stepped

BAND, HOLD = 0.1, 0.02
NUMERIC = ('time', 'actual', 'duration', 'absolute_error', 'squared_error', 'overshoot')


def samples(sim):
    """One sample per actuator at the current time: the stream the query builds."""
    DriveEvents = ops.reference('drive_tracking_view', 'DriveEvents')
    state = sim.read('time', 'actuator_length')
    nenv, nu = state['actuator_length'].shape
    return DriveEvents(np.tile(np.arange(nu, dtype=np.int32), (nenv, 1)),
                       np.repeat(state['time'][:, None], nu, axis=1), state['actuator_length'])


def test_drive_tracking_view_query():
    sim = stepped()
    DriveEvents = ops.reference('drive_tracking_view', 'DriveEvents')
    reference = ops.reference('drive_tracking_view')
    first = samples(sim)
    commands = DriveEvents(first.drive_id, first.time.copy(), first.value + 0.05)
    result = sim.query('drive_tracking_view', band=BAND, hold=HOLD, commands=commands)
    expected = reference(commands, first, first.value.shape[1], band=BAND, hold=HOLD)
    for name in NUMERIC:
        assert_array_equal(getattr(result.state, name), getattr(expected.state, name), err_msg=name)
    sim.step()
    sim.forward()
    second = samples(sim)
    later = sim.query('drive_tracking_view', band=BAND, hold=HOLD, state=result.state)
    expected = reference(DriveEvents(*(np.zeros((len(second.time), 0), field.dtype) for field in second)), second,
                         second.value.shape[1], band=BAND, hold=HOLD, state=expected.state)
    for name in NUMERIC:
        assert_array_equal(getattr(later.state, name), getattr(expected.state, name), err_msg=name)
    assert np.all(later.state.duration > 0)


@pytest.mark.simulator
def test_drive_tracking_view_query_on_simulator():
    """On a simulator Sim the query builds the operator's kernel and launches it, never the NumPy reference; on cpu
    it runs the reference and builds nothing. Three frames, the state carried, a command pending past the first
    sample on one drive: the numeric state is the reference's within 16 float32 eps of 1 + |value| (non-finite
    values equal), the bound of the kernel test (tests/sensors/observation/test_drive_tracking_view.py, _compare),
    and the pending queues are equal."""
    from neuron_sim.sensors.wiring import drive_tracking_view as glue
    from tests.sensors.wiring.test_actuator_work_view import counted

    DriveEvents = ops.reference('drive_tracking_view', 'DriveEvents')
    bound = 16 * np.finfo(np.float32).eps
    for device in ('sim', 'reference'):
        glue._kernel.cache_clear()
        sim = stepped(nenv=2, steps=0, device=device, dtype=np.float32)
        sim.forward()
        dt = np.float32(sim._model.opt.timestep)
        build, numpy = counted('drive_tracking_view', 'drive_tracking_view')
        frames, state = [], None
        with build as built, numpy as called:
            for frame in range(3):
                observed = samples(sim)
                commands = None
                if frame == 0:
                    # a target now on every drive and one more 1.5 steps later on drive 0, pending after this sample
                    later = observed.time[:, :1] + np.float32(1.5) * dt
                    commands = DriveEvents(np.concatenate((observed.drive_id, observed.drive_id[:, :1]), axis=1),
                                           np.concatenate((observed.time, later), axis=1),
                                           np.concatenate((observed.value + np.float32(0.05),
                                                           observed.value[:, :1] - np.float32(0.05)), axis=1))
                result = sim.query('drive_tracking_view', band=BAND, hold=HOLD, commands=commands, state=state)
                frames.append((commands, observed, result))
                state = result.state
                sim.step()
                sim.forward()
        counts = built.call_count, called.call_count
        assert counts == ((2, 0) if device == 'sim' else (0, 3)), (device, counts)
        expected = None
        for commands, observed, result in frames:
            if commands is None:
                commands = DriveEvents(*(np.zeros((len(observed.time), 0), field.dtype) for field in observed))
            expected = ops.reference('drive_tracking_view')(commands, observed, observed.value.shape[1], band=BAND,
                                                            hold=HOLD, state=None if expected is None else
                                                            expected.state)
            for name in NUMERIC:
                actual, want = getattr(result.state, name), getattr(expected.state, name)
                assert actual.dtype == want.dtype == np.float32, name
                finite = np.isfinite(want)
                assert_array_equal(actual[~finite], want[~finite], err_msg=name)
                ratio = np.abs(actual[finite].astype(float) - want[finite]) / (bound * (1 + np.abs(want[finite])))
                assert ratio.max(initial=0) <= 1, (name, float(ratio.max()))
            for index in np.ndindex(expected.state.time.shape):
                assert result.state.pending[index] == expected.state.pending[index], index
                assert (result.state.current[index] is None) == (expected.state.current[index] is None), index
        assert any(len(queue) for queue in np.ravel(frames[0][2].state.pending))
        assert np.all(expected.state.duration > 0)
