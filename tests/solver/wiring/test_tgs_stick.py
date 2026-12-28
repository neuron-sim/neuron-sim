"""tgs_stick with Options(method="tgs", tgs_friction="stick"): the step and the anchors against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, contact_ids, entry, stepped


def test_tgs_stick_first_frame():
    sim = stepped(Options(method='tgs', tgs_friction='stick', **SETTINGS))
    state, args = entry()
    slots = args['valid'].shape[1]
    assert args['valid'].any()
    history = ops.reference('tgs_stick', 'StickHistory')
    kept = [history(np.zeros((1, slots), np.int32), np.zeros((1, slots), bool), np.zeros((1, slots, 2, 3)),
                    np.zeros((1, slots, 2)))]
    ids = contact_ids(state)

    def tangential(linear, angular, xquat, arm, contacts, mass, inertia, frame, response, impulse, friction, valid,
                   duration):
        parts = []
        for slot in range(slots):
            index = np.arange(len(valid))[:, None], contacts[:, slot]
            velocity, spin = linear[index], angular[index]
            point = velocity + np.cross(spin, arm[:, slot])
            tangent = frame[:, slot:slot + 1, 1:]
            result = ops.reference('tgs_stick')(
                ids[:, slot:slot + 1], valid[:, slot:slot + 1], tangent, (point[:, 1] - point[:, 0])[:, None],
                response[:, slot:slot + 1], np.zeros((len(valid), 1, 2)), impulse[:, slot:slot + 1, 0],
                friction[:, slot:slot + 1], duration, kept[0])
            linear[index], angular[index], _ = ops.reference('tgs_apply_tangent')(
                velocity, spin, mass[:, slot], inertia[:, slot], arm[:, slot], tangent[:, 0], result.delta[:, 0],
                valid[:, slot])
            impulse[:, slot, 1:] = result.impulse[:, 0]
            parts.append(result.history)
        kept[0] = history(*(np.concatenate(field, axis=1) for field in zip(*parts, strict=True)))

    trace = tgs_contact_joint(**args, tangential=tangential)
    check_commit(sim, *committed(state, trace))
    stored = sim.solver('solver').read('tgs_stick_valid', 'tgs_stick_offset')
    assert_array_equal(stored['tgs_stick_valid'], kept[0].valid)
    assert_allclose(stored['tgs_stick_offset'], kept[0].offset, rtol=1e-6, atol=1e-12)
    assert np.any(trace.contact_impulse[..., 1:] != 0)
    sim.step()


@pytest.mark.simulator
def test_tgs_stick_on_simulator():
    """On the simulator tgs_stick and tgs_apply_tangent (tgs_friction="stick") launch their kernels (built at least
    once per run, never their NumPy references); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's
    within 16 float32 eps of 1 + |value|, the bound of their kernel tests, and the steps moved qvel by more than
    that bound."""
    from neuron_sim.solver.wiring import tgs_stick
    from tests.solver.wiring._tgs_device import check_device
    from tests.solver.wiring.test_tgs_active_rows import QPOS, QVEL, XML

    check_device(XML, [Options(method='tgs', tgs_friction='stick', **SETTINGS)], ['tgs_stick', 'tgs_apply_tangent'],
                 qpos=QPOS, qvel=QVEL, clear=(tgs_stick._kernel,))
