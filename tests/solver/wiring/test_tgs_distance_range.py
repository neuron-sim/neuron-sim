"""tgs_distance_range with Options(method="tgs", distance_pairs=...): the step and the pair impulse against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import DistancePairs, Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, entry, stepped

ROPE = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><body pos="1 0 0"><freejoint/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
QPOS = np.array([[1, 0, 0, 1, 0, 0, 0]], np.float64)
QVEL = np.array([[1, .5, 0, 0, 0, .25]])
PAIRS = DistancePairs(bodies=[[0, 1]], anchors=np.zeros((1, 2, 3)), lower=0, upper=1)


def test_tgs_distance_range_rope():
    sim = stepped(Options(method='tgs', distance_pairs=PAIRS, **SETTINGS), ROPE, QPOS, QVEL)
    state, args = entry(ROPE, QPOS, QVEL)
    total = np.zeros((1, 1))
    accumulated = np.zeros((1, 1))
    index = np.arange(1)[:, None], np.array([[0, 1]])

    def insert(linear, angular, position, xquat, impulse, duration, sweep):
        if not sweep:
            total[...] += accumulated
            accumulated[...] = 0
        trace = ops.reference('tgs_distance_range')(
            position[index][:, None], xquat[index][:, None], linear[index][:, None], angular[index][:, None],
            args['inv_mass'][index][:, None], args['inv_inertia'][index][:, None], np.zeros((1, 1, 2, 3)),
            np.zeros((1, 1)), np.ones((1, 1)), np.ones((1, 1), bool), duration, 1, 1, accumulated=accumulated)
        linear[index], angular[index] = trace.linear[:, 0, -1], trace.angular[:, 0, -1]
        accumulated[:, 0] = trace.impulse[:, 0, -1]

    trace = tgs_contact_joint(**args, inserts=(('sweep', insert),))
    total += accumulated
    check_commit(sim, *committed(state, trace))
    kept = sim.solver('solver').read('tgs_distance_impulse', 'tgs_distance_range')
    assert_allclose(kept['tgs_distance_impulse'], total, rtol=1e-6, atol=1e-12)
    assert_allclose(kept['tgs_distance_range'], [[[0, 1]]])
    assert total[0, 0] < 0
    sim.step()


def test_tgs_distance_range_options_are_checked():
    with pytest.raises(ValueError, match='method="tgs"'):
        Options(distance_pairs=PAIRS)
    with pytest.raises(ValueError, match='set only one'):
        Options(method='tgs', distance_pairs=PAIRS, tgs_contact='active_rows')
    with pytest.raises(ValueError, match='lower <= upper'):
        DistancePairs(bodies=[[0, 1]], anchors=np.zeros((1, 2, 3)), lower=2, upper=1)


CHAIN = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody>
    <body pos="1 0 0"><freejoint/><geom type="box" size=".1 .2 .3" mass="1"/></body>
    <body pos="2 0 0"><freejoint/><geom type="box" size=".3 .1 .2" mass="2"/></body>
  </worldbody></mujoco>'''
CHAIN_PAIRS = DistancePairs(bodies=[[0, 1], [1, 2]], anchors=[[[0, 0, 0], [.1, .05, 0]], [[-.1, 0, .05], [.2, 0, 0]]],
                            lower=0, upper=[.5, .4])
CHAIN_QPOS = np.array([1.2, 0, 0, 1, 0, 0, 0, 2.1, .1, 0, 1, 0, 0, 0])
CHAIN_QVEL = np.array([.5, .25, 0, 0, .5, 0, -.25, 0, .5, 1, 0, 0])


def test_tgs_distance_range_follows_each_environment_record():
    """Per-environment centres of mass: each environment of a batch steps as a one-environment Sim with its record."""
    import neuron_sim as ns
    from neuron_sim.sim import Sim

    ipos = np.zeros((3, 3, 3))
    ipos[:, 1] = [[0, 0, 0], [.05, -.03, .02], [-.04, .02, 0]]
    ipos[:, 2] = [[.02, 0, -.01], [0, 0, 0], [.03, .03, .03]]
    options = Options(method='tgs', distance_pairs=CHAIN_PAIRS, **SETTINGS)

    def run(records):
        count = len(records)
        sim = Sim(CHAIN, count, 'reference', np.float64,
                  options=(options, ns.rigid.Options(body_override={'body_ipos': records})))
        sim.reset(qpos=np.tile(CHAIN_QPOS, (count, 1)), qvel=np.tile(CHAIN_QVEL, (count, 1)))
        sim.step(2)
        return {**sim.read('qpos', 'qvel'), **sim.solver('solver').read('tgs_distance_impulse')}

    batch = run(ipos)
    for env in range(len(ipos)):
        alone = run(ipos[env:env + 1])
        for name, value in alone.items():
            assert_allclose(batch[name][env], value[0], rtol=1e-9, atol=1e-12, err_msg=f'{name} env {env}')
    assert not np.allclose(batch['qvel'][0], batch['qvel'][1])


def test_tgs_distance_range_written_bodies_are_checked():
    """A written tgs_distance_body is checked: ids in [0, nbody), two distinct ends per pair."""
    sim = stepped(Options(method='tgs', distance_pairs=PAIRS, **SETTINGS), ROPE, QPOS, QVEL)
    handle = sim.solver('solver')
    kept = handle.read('tgs_distance_body')['tgs_distance_body']
    nbody = sim._model.nbody
    for bad in ([[[0, -1]]], [[[0, nbody]]], [[[1, 1]]]):
        with pytest.raises(ValueError, match='tgs_distance_body'):
            handle.write(tgs_distance_body=np.array(bad, kept.dtype))
    assert_allclose(handle.read('tgs_distance_body')['tgs_distance_body'], kept)
    handle.write(tgs_distance_body=np.array([[[1, 0]]], kept.dtype))
    sim.step()


@pytest.mark.simulator
def test_tgs_distance_range_on_simulator():
    """On the simulator the distance_pairs insert launches the tgs_distance_range kernel (built at least once, its
    NumPy reference never called); on cpu the reverse. Each sweep after the first starts from the pair's impulse of
    the substep's earlier sweeps on both devices (``accumulated``), and after two steps qpos, qvel and the pair
    impulse are the cpu Sim's within 16 float32 eps of 1 + |value|, the bound of the kernel tests."""
    from tests.solver.wiring._tgs_device import check_device

    qpos = np.repeat(QPOS, 2, axis=0)
    qvel = np.array([[1, .5, 0, 0, 0, .25], [-.5, 2, 0, 0, .5, 0]])
    check_device(ROPE, [Options(method='tgs', distance_pairs=PAIRS, **SETTINGS)], ['tgs_distance_range'], qpos=qpos,
                 qvel=qvel, fields=('qpos', 'qvel', 'tgs_distance_impulse'))
