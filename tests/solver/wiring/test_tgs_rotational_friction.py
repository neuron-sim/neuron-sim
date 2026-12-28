"""tgs_rotational_friction with Options(method="tgs", rotational_friction=True): the step against the operator."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import QPOS, SETTINGS, XML, check_commit, committed, entry, stepped

SPIN = XML.replace('mass="2"', 'mass="2" condim="6" friction="1 .5 .5"')
QVEL = np.array([[0, 0, -1, 0, 0, 2]], np.float64)


def test_tgs_rotational_friction_spin():
    sim = stepped(Options(method='tgs', rotational_friction=True, **SETTINGS), SPIN, QPOS, QVEL)
    state, args = entry(SPIN, QPOS, QVEL)
    assert args['valid'].any()
    friction = state.rigid(SETTINGS['iterations'])['friction'][..., 1:]
    assert np.any(friction[args['valid']] > 0)
    body = np.where(args['valid'][..., None], args['body'], 0)

    def insert(linear, angular, position, xquat, impulse, duration):
        identity = np.zeros((*angular.shape[:2], 4))
        identity[..., 0] = 1
        trace = ops.reference('tgs_rotational_friction')(
            identity, angular.copy(), args['inv_inertia'], body, args['frame'][:, :, None],
            impulse[:, :, None, 0].copy(), friction, args['valid'], duration, SETTINGS['iterations'])
        angular[...] = trace.angular[:, :, -1]

    trace = tgs_contact_joint(**args, inserts=(('exit', insert),))
    qpos, qvel = committed(state, trace)
    check_commit(sim, qpos, qvel)
    plain = committed(state, tgs_contact_joint(**args))[1]
    assert abs(qvel[0, 5]) < abs(plain[0, 5])


@pytest.mark.simulator
def test_tgs_rotational_friction_on_simulator():
    """On the simulator tgs_rotational_friction (rotational_friction=True) launches its kernel (built at least once
    per run, never its NumPy reference); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's within
    16 float32 eps of 1 + |value|, the bound of its kernel tests, and the steps moved qvel by more than that bound."""
    from tests.solver.wiring._tgs_device import check_device

    check_device(SPIN, [Options(method='tgs', rotational_friction=True, **SETTINGS)], ['tgs_rotational_friction'],
                 qpos=QPOS, qvel=QVEL)
