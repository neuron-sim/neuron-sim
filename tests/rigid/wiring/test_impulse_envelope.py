"""impulse_envelope as a load term of the rigid step."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.errors import OptionsError
from neuron_sim.rigid.solver import OPERATORS
from neuron_sim.runtime import attach
from tests.rigid.wiring.test_disturbance_event import (check_load_term, check_term_on_simulator, entry_state, rows,
                                                       term_sim)


CONSTANTS = dict(start=np.array([0, .01], np.float32), stop=np.array([.05, .1], np.float32),
                 body_id=np.array([1, 2]), impulse=np.array([[0, 0, .2], [.1, 0, 0]], np.float32),
                 local_pos=np.array([[.1, 0, 0], [0, .2, 0]], np.float32),
                 knots=np.array([[0, .5, 1], [0, .25, 1]], np.float32),
                 heights=np.array([[1, 2, 0], [1, 1, 0]], np.float32))


def reference_load(state, dt, constants):
    """The operator's result on the entry state, and the load the term adds: the operator's load times the
    step's width in the Sim dtype over the timestep in the Sim dtype."""
    start = state['time']
    stop = start + np.float32(dt)
    result = ops.reference('impulse_envelope')(
        start, stop, rows(constants['start']), rows(constants['stop']),
        rows(constants['body_id']), rows(constants['impulse']), rows(constants['local_pos']),
        rows(constants['knots']), rows(constants['heights']), state['xpos'], state['xquat'], state['xipos'])
    scale = (stop - start).astype(np.float64) / np.float64(np.float32(dt))
    return result, (result.xfrc_applied.astype(np.float64) * scale[:, None, None]).astype(np.float32)


def test_impulse_envelope_term():
    constants = CONSTANTS
    expected = {}

    def load_of(state, dt):
        result, load = reference_load(state, dt, constants)
        expected.update(result.history._asdict())
        return load

    sim = check_load_term('impulse_envelope', constants, load_of)
    solver = sim.solver('rigid')
    for field, value in expected.items():
        assert_array_equal(solver.read(f'impulse_envelope_{field}')[f'impulse_envelope_{field}'], value)
    seed = sim.read('xfrc_applied')['xfrc_applied'] - solver.read('impulse_envelope_load')['impulse_envelope_load']
    attach.call(sim, 'rigid', 'impulse_envelope', OPERATORS['impulse_envelope'], constants)
    assert not np.any(solver.read('impulse_envelope_load')['impulse_envelope_load'])
    assert_allclose(sim.read('xfrc_applied')['xfrc_applied'], seed, atol=1e-6)


@pytest.mark.simulator
def test_impulse_envelope_term_on_simulator():
    """On a simulator Sim the term builds the operator's kernel once and launches it every step, never the NumPy
    reference; four steps, the history carried, match cpu (check_term_on_simulator's bounds). On the entry state
    the term's history is the reference's: ``end``, ``cancelled`` and ``missed`` equal, ``fraction`` and the load
    within 16 float32 eps of 1 + |value| (the load of the scale of the summed per-event loads), the bounds of the
    kernel test (tests/rigid/loads/test_impulse_envelope.py, kernel_check)."""
    from neuron_sim.rigid.wiring import impulse_envelope as glue

    check_term_on_simulator('impulse_envelope', CONSTANTS, ('end', 'fraction', 'cancelled', 'missed', 'load'),
                            kernel=(glue, 'impulse_envelope'), steps=4)
    sim = term_sim('impulse_envelope', CONSTANTS, 'sim')
    state = entry_state(sim)
    attach.call(sim, 'rigid', 'impulse_envelope', OPERATORS['impulse_envelope'], CONSTANTS)
    expected, load = reference_load(state, sim._model.opt.timestep, CONSTANTS)
    stored = sim.solver('rigid').read(*(f'impulse_envelope_{name}' for name in ('end', 'fraction', 'cancelled',
                                                                                 'missed', 'load')))
    for name in ('end', 'cancelled', 'missed'):
        assert_array_equal(stored[f'impulse_envelope_{name}'], getattr(expected.history, name), err_msg=name)
    magnitude = 0
    for slot in range(len(CONSTANTS['body_id'])):
        ids = np.zeros_like(CONSTANTS['body_id'])
        ids[slot] = CONSTANTS['body_id'][slot]
        magnitude = magnitude + np.abs(reference_load(state, sim._model.opt.timestep, dict(CONSTANTS, body_id=ids))[1])
    bound = 16 * np.finfo(np.float32).eps
    for actual, target, scale in ((stored['impulse_envelope_fraction'], expected.history.fraction, None),
                                  (stored['impulse_envelope_load'], load, magnitude)):
        scale = np.abs(target.astype(float)) if scale is None else scale.astype(float)
        assert actual.dtype == np.float32
        ratio = np.abs(actual.astype(float) - target) / (bound * (scale + 1))
        assert ratio.max() <= 1, float(ratio.max())
    assert np.any(load != 0) and np.any(expected.history.fraction > 0)


def late(time):
    """The term's constants shifted to start at ``time``, and a Sim at that time."""
    constants = dict(CONSTANTS, start=CONSTANTS['start'] + np.float32(time), stop=CONSTANTS['stop'] + np.float32(time))
    sim = term_sim('impulse_envelope', constants)
    sim.write(time=np.full_like(sim.read('time')['time'], time))
    return sim, constants


def test_impulse_envelope_late_in_a_float32_run():
    """At time 1000 a float32 step is not 0.02 s wide; each step still delivers its share of the impulse."""
    sim, constants = late(1000.)
    state = entry_state(sim)
    dt = sim._model.opt.timestep
    assert state['time'].dtype == np.float32
    assert np.float32(state['time'][0] + np.float32(dt)) - state['time'][0] != np.float32(dt)
    result, load = reference_load(state, dt, constants)
    attach.call(sim, 'rigid', 'impulse_envelope', OPERATORS['impulse_envelope'], constants)
    stored = sim.solver('rigid').read('impulse_envelope_load')['impulse_envelope_load']
    assert_array_equal(stored, load)
    delivered = stored[:, 1:3, :3] * np.float32(dt)
    share = result.history.fraction[..., None] * rows(constants['impulse'])
    assert np.any(share != 0)
    assert_allclose(delivered, share, rtol=1e-5, atol=1e-9)


def test_impulse_envelope_refuses_a_time_that_no_longer_advances():
    sim, constants = late(2.**20)
    with pytest.raises(ValueError, match='no longer advances the time'):
        attach.call(sim, 'rigid', 'impulse_envelope', OPERATORS['impulse_envelope'], constants)


def test_configure_refuses_a_new_event_count():
    """The impulse history holds one entry per event, sized at attach; sim.configure refuses a table with
    another event count and accepts one with the same count."""
    sim = term_sim('impulse_envelope', CONSTANTS)
    three = {name: np.concatenate([value, value[:1]]) for name, value in CONSTANTS.items()}
    with pytest.raises(OptionsError, match='body_id gives 3 events, attached with 2'):
        sim.configure('impulse_envelope', **three)
    sim.configure('impulse_envelope', body_id=np.array([2, 1]))
    sim.configure('impulse_envelope', impulse=CONSTANTS['impulse'] * 2)
