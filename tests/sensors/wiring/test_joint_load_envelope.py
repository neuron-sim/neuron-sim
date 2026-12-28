"""joint_load_envelope as a query: actuator loads of a stepped pendula batch against two-sided ratings."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped


def test_joint_load_envelope_query():
    sim = stepped()
    model = sim._model
    positive, negative = np.full(model.nv, 0.5), np.full(model.nv, 0.25)
    reference = ops.reference('joint_load_envelope')
    state = expected = None
    for frame in range(3):
        load = sim.read('qfrc_actuator')['qfrc_actuator']
        reset_ids = [0] if frame == 2 else []
        state = sim.query('joint_load_envelope', positive=positive, negative=negative, reset_ids=reset_ids,
                          state=state)
        expected = reference(load, positive, negative, model.jnt_dofadr, model.opt.timestep,
                             reset_ids=np.asarray(reset_ids, np.intp), state=expected)
        matches(state, expected)
        sim.step()
        sim.forward()
    assert np.any(state.dof.utilization != 0)


@pytest.mark.simulator
def test_joint_load_envelope_query_on_simulator():
    """On a simulator Sim the query builds the operator's kernel once per DOF count and joint layout and launches
    it, never the NumPy reference; on cpu it runs the reference and builds nothing. Three frames, the state
    carried, a reset of environment 0 at the last and a NaN load in environment 1 at the second: the episode
    clock, durations and excesses equal the reference's and the other fields are within 16 float32 eps of
    1 + |value|, the bounds of the kernel test (tests/sensors/observation/test_joint_load_envelope.py, _trace)."""
    from neuron_sim.sensors.wiring import joint_load_envelope as glue
    from tests.sensors.wiring.test_actuator_work_view import counted, within

    for device in ('sim', 'reference'):
        glue._kernel.cache_clear()
        sim = stepped(nenv=2, steps=0, device=device, dtype=np.float32)
        sim.forward()
        model = sim._model
        positive, negative = np.full(model.nv, 0.5, np.float32), np.full(model.nv, 0.25, np.float32)
        build, numpy = counted('joint_load_envelope', 'joint_load_envelope')
        frames, state = [], None
        with build as built, numpy as called:
            for frame in range(3):
                load = sim.read('qfrc_actuator')['qfrc_actuator'].copy()
                if frame == 1:
                    load[1, 0] = np.nan
                reset_ids = [0] if frame == 2 else []
                state = sim.query('joint_load_envelope', positive=positive, negative=negative, load=load,
                                  reset_ids=reset_ids, state=state)
                frames.append((load, reset_ids, state))
                sim.step()
                sim.forward()
        counts = built.call_count, called.call_count
        assert counts == ((1, 0) if device == 'sim' else (0, 3)), (device, counts)
        expected = None
        for load, reset_ids, result in frames:
            expected = ops.reference('joint_load_envelope')(
                load, positive, negative, model.jnt_dofadr, model.opt.timestep, valid=np.isfinite(load),
                reset_ids=np.asarray(reset_ids, np.intp), state=expected)
            within(result, expected)
            assert_array_equal(result.time, expected.time)
            for level in ('dof', 'joint'):
                for name in ('duration', 'excess'):
                    assert_array_equal(getattr(getattr(result, level), name), getattr(getattr(expected, level), name))
        assert np.any(expected.dof.utilization != 0) and expected.time.dtype == np.float32


def test_joint_load_envelope_query_skips_a_nan_load_in_its_own_row():
    """A NaN load in one environment counts as an invalid axis there (zero use, streak broken); the other
    environments match the operator and nothing raises. An explicit valid over a NaN load still raises."""
    sim = stepped()
    model = sim._model
    positive, negative = np.full(model.nv, 0.5), np.full(model.nv, 0.25)
    load = sim.read('qfrc_actuator')['qfrc_actuator'].copy()
    load[1, 0] = np.nan
    result = sim.query('joint_load_envelope', positive=positive, negative=negative, load=load)
    expected = ops.reference('joint_load_envelope')(load, positive, negative, model.jnt_dofadr, model.opt.timestep,
                                                    valid=np.isfinite(load), reset_ids=np.zeros(0, np.intp))
    matches(result, expected)
    assert result.dof.utilization[1, 0] == 0 and result.dof.duration[1, 0] == 0
    with pytest.raises(ValueError, match='finite'):
        sim.query('joint_load_envelope', positive=positive, negative=negative, load=load, valid=True)
