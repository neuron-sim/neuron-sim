"""tgs_active_rows with Options(method="tgs", tgs_contact="active_rows"): the step against the operator."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.com_vel import reference as com_vel
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as integrated
from neuron_sim.solver.tgs.tgs_integrated_solve.static import joint_groups

XML = '''<mujoco><option timestep=".125" gravity="0 0 0" cone="elliptic"/>
  <worldbody><geom type="plane" size="4 4 1"/>
    <body pos="0 0 .19"><freejoint/><geom type="box" size=".2 .2 .2" mass="2"/></body>
  </worldbody></mujoco>'''
QPOS = np.array([[0, 0, .19, 1, 0, 0, 0]])
QVEL = np.array([[1, .5, -1, 0, 0, .25]])
SETTINGS = dict(substeps=2, iterations=3)


def stepped(options, xml=XML, qpos=QPOS, qvel=QVEL, steps=1):
    sim = Sim(xml, len(qpos), 'reference', np.float64, options=(options,))
    sim.reset(qpos=qpos, qvel=qvel)
    sim.step(steps)
    return sim


def entry(xml=XML, qpos=QPOS, qvel=QVEL):
    """The assembled state the TGS solve starts from and its contact and joint arguments."""
    source = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(source)
    snapshots = []
    for position, speed in zip(np.atleast_2d(qpos), np.atleast_2d(qvel), strict=True):
        snapshot = mujoco.MjData(source)
        snapshot.qpos[:] = position
        snapshot.qvel[:] = speed
        mujoco.mj_forward(source, snapshot)
        snapshots.append(snapshot)
    data = loader.put_data(source, snapshots, model, np.float64)
    for stage in (kinematics, com_pos, com_vel, contact_assemble, constraint_assemble):
        data = stage.run(model, data)
    state = IterativeStepState(model, data)
    return state, state.temporal(SETTINGS['substeps'], SETTINGS['iterations'], joints=True)


def committed(state, trace):
    """qpos and qvel the TGS solve commits from a trace of post-substep body states."""
    exit_state = state.temporal_exit(trace)
    return integrated._generalized(state.model, state.data, joint_groups(state.model), exit_state)


def contact_ids(state):
    return np.where(state.valid, state.data.contact_cand, -1)


def check_commit(sim, qpos, qvel):
    final = sim.read('qpos', 'qvel')
    assert_allclose(final['qpos'], qpos, rtol=1e-6, atol=1e-9)
    assert_allclose(final['qvel'], qvel, rtol=1e-6, atol=1e-9)


def test_tgs_active_rows_step():
    sim = stepped(Options(method='tgs', tgs_contact='active_rows', **SETTINGS))
    state, args = entry()
    assert args['valid'].any()
    trace = ops.reference('tgs_active_rows')(
        args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'], args['inv_inertia'],
        args['body'], args['anchor'], args['frame'][..., 0, :], args['gap0'], args['valid'], args['timestep'],
        args['substeps'], args['iterations'])
    check_commit(sim, *committed(state, trace))


def test_tgs_contact_refusals():
    with pytest.raises(ValueError, match='method="tgs"'):
        Options(tgs_contact='active_rows')
    with pytest.raises(ValueError, match='restitution'):
        Options(method='tgs', tgs_contact='active_rows', restitution=.5)
    with pytest.raises(ValueError, match='at most one'):
        Options(method='tgs', tgs_contact='active_rows', tgs_friction='stick')
    with pytest.raises(ValueError, match='expected one of'):
        Options(method='tgs', tgs_contact='time_partition')
    with pytest.raises(NotImplementedError, match='slide-limit'):
        Sim('''<mujoco><worldbody><geom type="plane" size="4 4 1"/><body pos="0 0 .3">
              <joint type="slide" axis="0 0 1" range="-.1 .1"/><geom size=".25" mass="1"/></body>
              </worldbody></mujoco>''', 1, 'reference', options=(Options(method='tgs', tgs_contact='active_rows'),))


@pytest.mark.simulator
def test_tgs_active_rows_on_simulator():
    """On the simulator tgs_active_rows (tgs_contact="active_rows") launches its kernel (built at least once per
    run, never its NumPy reference); on cpu the reverse. After two steps qpos and qvel are the cpu Sim's within 16
    float32 eps of 1 + |value|, the bound of its kernel tests, and the steps moved qvel by more than that bound."""
    from tests.solver.wiring._tgs_device import check_device

    check_device(XML, [Options(method='tgs', tgs_contact='active_rows', **SETTINGS)], ['tgs_active_rows'],
                 qpos=QPOS, qvel=QVEL)
