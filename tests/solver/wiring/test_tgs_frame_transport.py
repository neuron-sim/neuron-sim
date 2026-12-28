"""tgs_frame_transport with Options(method="tgs", tgs_friction="frame_transport"): step and history against it."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped


def test_tgs_frame_transport_first_frame():
    sim = stepped(Options(method='tgs', tgs_friction='frame_transport', **SETTINGS))
    state, args = entry()
    slots = args['valid'].shape[1]
    assert args['valid'].any()
    history = ops.reference('tgs_frame_transport', 'FrameHistory')
    kept = [history(np.zeros((1, slots), bool), np.zeros((1, slots, 3, 3)), np.zeros((1, slots, 3)),
                    np.zeros((1, slots, 3)))]

    def tangential(linear, angular, xquat, arm, contacts, mass, inertia, frame, response, impulse, friction, valid,
                   duration):
        parts = []
        for slot in range(slots):
            row = np.s_[:, slot:slot + 1]
            index = np.arange(len(valid))[:, None], contacts[:, slot]
            result = ops.reference('tgs_frame_transport')(
                frame[row][..., 0, :], args['anchor'][row], xquat[index][:, None], linear[index][:, None],
                angular[index][:, None], mass[row], inertia[row], impulse[row][..., 0], friction[row], duration,
                valid[row], history(*(field[row] for field in kept[0])))
            linear[index], angular[index] = result.linear[:, 0], result.angular[:, 0]
            impulse[:, slot, 1:] = np.einsum('eij,ej->ei', frame[:, slot, 1:], result.history.impulse[:, 0])
            parts.append(result.history)
        kept[0] = history(*(np.concatenate(field, axis=1) for field in zip(*parts, strict=True)))

    trace = tgs_contact_joint(**args, tangential=tangential)
    check_commit(sim, *committed(state, trace))
    stored = sim.solver('solver').read('tgs_transport_valid', 'tgs_transport_impulse', 'tgs_transport_offset')
    assert_array_equal(stored['tgs_transport_valid'], kept[0].valid)
    assert_allclose(stored['tgs_transport_impulse'], kept[0].impulse, rtol=1e-6, atol=1e-12)
    assert_allclose(stored['tgs_transport_offset'], kept[0].offset, rtol=1e-6, atol=1e-12)
    sim.step()


@pytest.mark.simulator
def test_tgs_frame_transport_on_simulator():
    """On the simulator tgs_frame_transport (tgs_friction="frame_transport") launches its kernel (built at least
    once per run, never its NumPy reference); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's
    within 16 float32 eps of 1 + |value|, the bound of its kernel tests, and the steps moved qvel by more than that
    bound."""
    from tests.solver.wiring._tgs_device import check_device
    from tests.solver.wiring.test_tgs_active_rows import QPOS, QVEL, XML

    check_device(XML, [Options(method='tgs', tgs_friction='frame_transport', **SETTINGS)], ['tgs_frame_transport'],
                 qpos=QPOS, qvel=QVEL)
