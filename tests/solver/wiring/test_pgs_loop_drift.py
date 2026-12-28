"""pgs_loop_drift as an after term: two free spheres held by a connect equality, against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from tests.solver.wiring._kernel_route import counted, counts, within

XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody>
    <body name="a" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
    <body name="b" pos=".5 0 1"><freejoint/><geom type="sphere" size=".1" mass="2"/></body>
  </worldbody>
  <equality><connect body1="a" body2="b" anchor=".25 0 0"/></equality></mujoco>'''
CONSTANTS = dict(beta=1 / 2, max_speed=1, iterations=4)


def _sims(device='reference'):
    plain = Sim(XML, 2, device)
    termed = Sim(XML, 2, device, options=(Options(terms=(ops.Use('pgs_loop_drift', **CONSTANTS),)),))
    qpos = np.broadcast_to(plain._model.qpos0.astype(np.float32), (2, 14)).copy()
    qpos[0, 7] += 1 / 8
    qpos[1, 9] -= 1 / 16
    for sim in (plain, termed):
        sim.reset(qpos=qpos)
    return plain, termed


def test_pgs_loop_drift_term():
    plain, termed = _sims()
    plain.step()
    termed.step()
    expected, final, state = _expected(plain, termed)
    corrected = np.concatenate((expected.xpos[:, 1:], expected.xquat[:, 1:]), axis=-1).reshape(2, 14)
    assert_allclose(final['qpos'], corrected, rtol=1e-6, atol=1e-7)
    assert_array_equal(final['qvel'], state['qvel'], strict=True)
    assert np.all(np.linalg.norm(expected.residual, axis=-1) <= np.linalg.norm(expected.error, axis=-1))


def _expected(plain, termed):
    """The operator's NumPy reference on the stepped state of ``plain``, the final state of ``termed`` and
    the stepped state."""
    model = plain._model.cast(np.float32)
    assert_array_equal(model.body_ipos, 0)
    state = plain.read('qpos', 'qvel', 'eq_active', 'xipos', 'xquat')
    free = state['qpos'].reshape(2, 2, 7)
    position, rotation = state['xipos'].copy(), state['xquat'].copy()
    position[:, 1:] = free[..., :3]
    rotation[:, 1:] = _math.normalize(free[..., 3:])
    inv_inertia = np.zeros((3, 3, 3), np.float32)
    inv_inertia[1:] = np.eye(3, dtype=np.float32) / model.body_inertia[1:, None, :]
    still = np.zeros((2, 3, 3), np.float32)
    anchors = np.stack((model.eq_data[:, :3], model.eq_data[:, 3:6]), axis=1)
    expected = ops.reference('pgs_loop_drift')(
        position, rotation, still, still.copy(), np.array([0, 1, 1 / 2], np.float32), inv_inertia,
        np.array([[1, 2]]), anchors, np.float32(.125), CONSTANTS['beta'], CONSTANTS['max_speed'],
        CONSTANTS['iterations'], valid=state['eq_active'])
    return expected, termed.read('qpos', 'qvel'), state


@pytest.mark.simulator
def test_pgs_loop_drift_term_on_simulator():
    """On the simulator the after term builds and launches the pgs_loop_drift kernel and never runs its NumPy
    reference; on cpu it runs the reference and builds no kernel. The corrected qpos is the reference's on the
    same stepped state within 16 float32 eps of 1 + |value| (the bound of the kernel tests,
    tests/solver/pgs/test_pgs_loop_drift.py::_check), qvel is unchanged and the drift shrinks."""
    for device in ('sim', 'reference'):
        plain, termed = _sims(device)
        plain.step()
        with counted('pgs_loop_drift') as (build, numpy):
            termed.step()
        counts(device, build, numpy)
        expected, final, state = _expected(plain, termed)
        corrected = np.concatenate((expected.xpos[:, 1:], expected.xquat[:, 1:]), axis=-1).reshape(2, 14)
        within('qpos', final['qpos'], corrected)
        assert_array_equal(final['qvel'], state['qvel'], strict=True)
        assert np.any(final['qpos'] != state['qpos'])
        assert np.all(np.linalg.norm(expected.residual, axis=-1) < np.linalg.norm(expected.error, axis=-1))
