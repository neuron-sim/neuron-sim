"""disturbance_envelope as a load term of the rigid step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.rigid.solver import OPERATORS
from neuron_sim.runtime import attach
from tests.rigid.wiring.test_disturbance_event import check_load_term, rows, term_sim


def _constants(**shape):
    return dict(start=np.array([0, .01], np.float32), stop=np.array([.03, .05], np.float32),
                body_id=np.array([1, 2]), local_pos=np.array([[.1, 0, 0], [0, .2, 0]], np.float32),
                local_end=np.array([[.1, .1, 0], [0, .2, .1]], np.float32),
                force=np.array([[0, 0, 2], [1, 0, 0]], np.float32),
                torque=np.array([[0, .5, 0], [0, 0, 0]], np.float32), **shape)


def _load_of(constants):
    def load_of(state, dt):
        knots, values = constants['knots'], constants['values']
        _, _, history = ops.reference('disturbance_envelope')(
            state['time'], dt, rows(constants['start']), rows(constants['stop']), rows(constants['body_id']),
            rows(constants['local_pos']), rows(constants['local_end']), rows(constants['force']),
            rows(constants['torque']), state['xpos'], state['xquat'], state['xipos'], state['xfrc_applied'],
            knots=None if knots is None else rows(knots), values=None if values is None else rows(values))
        return history.disturbance

    return load_of


def test_disturbance_envelope_term():
    constants = _constants(knots=None, values=None)
    sim = check_load_term('disturbance_envelope', constants, _load_of(constants))
    total = sim.read('xfrc_applied')['xfrc_applied']
    attach.call(sim, 'rigid', 'disturbance_envelope', OPERATORS['disturbance_envelope'], constants)
    assert_array_equal(sim.read('xfrc_applied')['xfrc_applied'], total)


def test_disturbance_envelope_shaped_term():
    constants = _constants(knots=np.array([[0, .5, 1], [0, .25, 1]], np.float32),
                           values=np.array([[1, 2, 0], [0, 1, -1]], np.float32))
    check_load_term('disturbance_envelope', constants, _load_of(constants))


@pytest.mark.simulator
def test_disturbance_envelope_term_on_simulator():
    """On the simulator the term runs the kernel entry with the kernel's own history container: the reference
    function and the reference's ``DisturbanceHistory`` are never used, and the load matches the cpu term within
    16 float32 eps of 1 + |value|, the bound of the operator's simulator tests (tests/rigid/loads)."""
    from unittest import mock

    constants = _constants(knots=np.array([[0, .5, 1], [0, .25, 1]], np.float32),
                           values=np.array([[1, 2, 0], [0, 1, -1]], np.float32))
    kernel = ops.locate('disturbance_envelope', 'kernel')
    reference = ops.locate('disturbance_envelope', 'reference')
    container = ops.locate('disturbance_event', 'reference')
    totals = {}
    for device in ('sim', 'reference'):
        sim = term_sim('disturbance_envelope', constants, device)
        with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
              mock.patch.object(reference, 'disturbance_envelope', wraps=reference.disturbance_envelope) as numpy,
              mock.patch.object(container, 'DisturbanceHistory', wraps=container.DisturbanceHistory) as history):
            attach.call(sim, 'rigid', 'disturbance_envelope', OPERATORS['disturbance_envelope'], constants)
        counts = build.call_count, numpy.call_count, history.call_count
        # on cpu the wiring builds the reference's container and the reference returns another one
        assert counts == ((1, 0, 0) if device == 'sim' else (0, 1, 2)), (device, counts)
        totals[device] = sim.read('xfrc_applied')['xfrc_applied']
    expected = totals['reference'].astype(float)
    assert np.any(totals['reference'] != 0)
    ratio = np.abs(totals['sim'] - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1, float(ratio.max())
