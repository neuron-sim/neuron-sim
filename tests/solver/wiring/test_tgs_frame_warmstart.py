"""tgs_frame_warmstart with Options(method="tgs", tgs_warmstart=True): history and seeded frame against it."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import XML, SETTINGS, check_commit, committed, contact_ids, entry, stepped

TOLERANCE = .05
# The contacts must persist into the second frame for a warm start: without gravity the box of XML leaves the
# plane after one frame, so its only contact there has a candidate id whose anchors are .4 from that id's old
# ones, and the documented match (same id, anchors within tgs_anchor_tol) finds nothing. Under gravity, slowly
# sliding and spinning, all four corners stay.
GRAVITY = 9.81
RESTING = XML.replace('gravity="0 0 0"', f'gravity="0 0 -{GRAVITY}"')
QPOS = np.array([[0, 0, .1999, 1, 0, 0, 0]])
QVEL = np.array([[.05, .02, 0, 0, 0, .1]])


def resting_entry(qpos=QPOS, qvel=QVEL):
    """entry() of RESTING with the frame's smooth kick: gravity * dt on the box's COM velocity (a cube spinning
    about z has no gyroscopic term)."""
    state, args = entry(RESTING, qpos, qvel)
    args['linear'][:, 1, 2] -= GRAVITY * state.dt
    return state, args


def saved(state, args, trace):
    save = ops.reference('tgs_frame_warmstart', 'save_frame_history')
    return save(contact_ids(state), args['body'], args['anchor'], args['valid'], args['frame'],
                trace.contact_impulse.sum(axis=2), state.dt)


def test_tgs_frame_warmstart_two_frames():
    sim = stepped(Options(method='tgs', tgs_warmstart=True, tgs_anchor_tol=TOLERANCE, **SETTINGS), RESTING, QPOS,
                  QVEL)
    state, args = resting_entry()
    assert args['valid'].any()
    trace = tgs_contact_joint(**args)
    check_commit(sim, *committed(state, trace))
    history = saved(state, args, trace)
    solver = sim.solver('solver')
    kept = solver.read('tgs_frame_valid', 'tgs_frame_contact_id', 'tgs_frame_impulse')
    assert_array_equal(kept['tgs_frame_valid'], history.valid)
    assert_array_equal(kept['tgs_frame_contact_id'][history.valid], history.contact_id[history.valid])
    assert_allclose(kept['tgs_frame_impulse'], history.impulse, rtol=1e-6, atol=1e-9)

    current = sim.read('qpos', 'qvel')
    state, args = resting_entry(current['qpos'], current['qvel'])
    previous = history._replace(timestep=state.dt)

    def seed(linear, angular, arm):
        result = ops.reference('tgs_frame_warmstart')(
            contact_ids(state), args['body'], args['anchor'], args['valid'], args['frame'], args['friction'], arm,
            linear, angular, args['inv_mass'], args['inv_inertia'], state.dt, 0, previous, anchor_tol=TOLERANCE)
        assert (result.source >= 0).any()
        linear[...], angular[...] = result.linear, result.angular
        return result.impulse

    sim.step()
    check_commit(sim, *committed(state, tgs_contact_joint(**args, seed=seed)))


@pytest.mark.simulator
def test_tgs_frame_warmstart_on_simulator():
    """On the simulator tgs_frame_warmstart (tgs_warmstart=True) and its save_frame_history entry launch their
    kernels (built at least once per run, never their NumPy references); on cpu the reverse. After two steps qpos
    and qvel are the cpu Sim's within 16 float32 eps of 1 + |value|, the bound of their kernel tests, and the steps
    moved qvel by more than that bound."""
    from tests.solver.wiring._tgs_device import check_device

    check_device(RESTING, [Options(method='tgs', tgs_warmstart=True, tgs_anchor_tol=TOLERANCE, **SETTINGS)],
                 ['tgs_frame_warmstart', ('tgs_frame_warmstart', 'save_frame_history')], qpos=QPOS, qvel=QVEL)
