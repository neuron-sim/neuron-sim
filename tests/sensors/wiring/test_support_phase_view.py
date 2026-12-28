"""support_phase_view as a query: foot support phases of a standing quadruped batch, frame by frame."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches
from tests.sensors.wiring.test_contact_report import standing
from tests.sensors.wiring.test_view_support_wrench import foot_groups

HIGH, LOW, DWELL = 1.0, 0.5, 0.004


def test_support_phase_view_query():
    mjm, sim = standing(steps=20)
    groups = foot_groups(mjm)
    reference = ops.reference('support_phase_view')
    state = expected = None
    for _ in range(4):
        load = sim.query('view_support_wrench', geom_group=groups).normal_load
        time = sim.read('time')['time']
        result = sim.query('support_phase_view', geom_group=groups, high=HIGH, low=LOW, min_duration=DWELL,
                           state=state)
        expected = reference(load, time, HIGH, LOW, DWELL, state=expected)
        matches(result, expected)
        given = sim.query('support_phase_view', normal_load=load, high=HIGH, low=LOW, min_duration=DWELL,
                          state=state)
        matches(given, expected)
        state = result
        sim.step(5)
        sim.forward()
    assert np.all(state.initialized)


@pytest.mark.simulator
def test_support_phase_view_query_on_simulator():
    """On a simulator Sim the phase update builds the operator's kernel once per end count and launches it, never
    the NumPy reference; on cpu it runs the reference and builds nothing. Ten frames of loads that touch down,
    lift off and touch down again (with a dwell of half a step, an unsampled end and a reset of environment 1 at the
    sixth), the state carried: every field is the reference's within 16 float32 eps of 1 + |value|, the bound of
    the kernel test (tests/sensors/observation/test_support_phase_view.py), the flags equal."""
    from neuron_sim.sensors.wiring import support_phase_view as glue
    from tests.sensors.wiring.test_actuator_work_view import counted, within

    on, off = 2.0, 0.0
    pattern = [(on, off, on, off), (on, off, on, off), (off, on, off, off), (off, on, off, off),
               (on, on, off, on), (on, off, on, on), (off, off, on, on), (off, on, off, on), (on, on, on, off),
               (on, off, on, off)]
    for device in ('sim', 'reference'):
        glue._kernel.cache_clear()
        _, sim = standing(device=device, nenv=2, steps=0, dtype=np.float32)
        dwell = np.float32(0.5 * sim._model.opt.timestep)
        build, numpy = counted('support_phase_view', 'support_phase_view')
        frames, state = [], None
        with build as built, numpy as called:
            for frame, row in enumerate(pattern):
                load = np.array([row, row[::-1]], np.float32)
                sampled = np.ones(load.shape, bool)
                sampled[0, 3] = frame % 3 != 2
                reset_ids = [1] if frame == 5 else []
                time = sim.read('time')['time']
                state = sim.query('support_phase_view', normal_load=load, high=HIGH, low=LOW, min_duration=dwell,
                                  state=state, sampled=sampled, reset_ids=reset_ids)
                frames.append((load, time, sampled, reset_ids, state))
                sim.step()
        counts = built.call_count, called.call_count
        assert counts == ((1, 0) if device == 'sim' else (0, len(pattern))), (device, counts)
        expected, events = None, 0
        for load, time, sampled, reset_ids, result in frames:
            expected = ops.reference('support_phase_view')(load, time, HIGH, LOW, dwell, state=expected,
                                                           sampled=sampled, reset_ids=np.asarray(reset_ids, np.intp))
            within(result, expected)
            events += int(expected.touchdown.sum() + expected.liftoff.sum())
        assert events and np.any(expected.cycle_valid) and expected.last_time.dtype == np.float32
