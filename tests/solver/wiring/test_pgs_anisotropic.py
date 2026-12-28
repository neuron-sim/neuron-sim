"""pgs_anisotropic as the contact solve of method="pgs": the stepped history against the operator on the same state."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.primitives.support import reference as support
from neuron_sim.sim import Sim
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import pgs_anisotropic
from tests.solver.pgs.test_pgs_solve import BALL, FLOOR, assemble, scene

BOX = '<body pos="0 0 .19"><freejoint/><geom type="box" size=".2 .2 .2" mass="2"/></body>'
QPOS = np.array([[0, 0, .19, 1, 0, 0, 0]])
QVEL = np.array([[1, .5, -1, 0, 0, .25]])


def stepped(options, bodies=FLOOR + BOX, qpos=QPOS, qvel=QVEL, steps=1, **settings):
    source, _ = scene(bodies, **settings)
    sim = Sim(source, len(qpos), 'reference', np.float64, options=(options,))
    sim.reset(qpos=qpos, qvel=qvel)
    sim.step(steps)
    return sim


def free_inputs(bodies=FLOOR + BOX, qpos=QPOS, qvel=QVEL, **settings):
    """The assembled state the PGS solve starts from, its contact arguments and the COM Jacobians."""
    models = scene(bodies, **settings)
    model = models[1]
    data = assemble(models, qpos, qvel, np.float64)
    state = IterativeStepState(model, data)
    args = state.rigid(model.opt.iterations)
    linear, angular = support.jac(model, data, data.xipos, np.arange(model.nbody))
    delta = state.dt * data.qacc_smooth
    args['cvel'][..., :3] += np.einsum('ebvi,ev->ebi', angular, delta)
    args['cvel'][..., 3:] += np.einsum('ebvi,ev->ebi', linear, delta)
    return state, args, linear, angular


def generalized(args, linear, angular, point):
    """Generalized impulse of world point impulses (E,C,3) applied at the contacts."""
    env = np.arange(len(point))[:, None]
    impulse = 0
    for side, sign in enumerate((-1, 1)):
        index = env, args['body_id'][..., side]
        moment = np.cross(args['arm'][:, :, side], point)
        impulse = impulse + sign * (np.einsum('ecvi,eci->ev', linear[index], point)
                                    + np.einsum('ecvi,eci->ev', angular[index], moment))
    return impulse


def test_pgs_anisotropic_contact_solve():
    sim = stepped(Options(method='pgs', pgs_contact='anisotropic'))
    state, args, linear, angular = free_inputs()
    data, valid, frame = state.data, args['valid'], args['frame']
    friction = np.where((valid & (data.contact_dim > 1))[..., None], data.contact_friction[..., :2], 0)
    expected = ops.reference('pgs_anisotropic')(
        args['cvel'], args['inv_mass'], args['inv_inertia'], args['body_id'], args['arm'], frame[..., 0, :],
        frame[..., 1, :], args['contact_id'], valid, friction, args['iterations'])
    written = sim.solver('solver').read('pgs_contact_valid', 'pgs_contact_impulse')
    assert valid.any()
    assert_array_equal(written['pgs_contact_valid'], expected.history.valid)
    assert_allclose(written['pgs_contact_impulse'][..., :3], expected.history.impulse, rtol=1e-9, atol=1e-12)
    assert_array_equal(written['pgs_contact_impulse'][..., 3:], 0)
    point = np.einsum('eci,ecij->ecj', expected.impulse, expected.history.frame)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'],
                    generalized(args, linear, angular, point) / state.dt, rtol=1e-9, atol=1e-9)


def test_pgs_variant_options_are_checked():
    with pytest.raises(ValueError, match='needs method="pgs"'):
        Options(pgs_contact='anisotropic')
    with pytest.raises(ValueError, match='expected one of'):
        Options(method='pgs', pgs_contact='other')
    with pytest.raises(ValueError, match='set at most one'):
        Options(method='pgs', pgs_contact='patch', pgs_warmstart='patch_transfer')
    source, _ = scene(FLOOR + BALL)
    with pytest.raises(ValueError, match='one free'):
        Sim(source, 1, 'reference', options=(Options(method='pgs', pgs_solve='island_step'),))


@pytest.mark.simulator
def test_pgs_anisotropic_on_simulator():
    """On a simulator Sim the variant builds and launches the kernels of pgs_anisotropic and never runs their NumPy
    references; on cpu the reverse. Every launch of two steps matches the references on the same inputs: the contact
    impulses and history (16 eps of 1 + |value| for floats, ids and validity exact:
    tests/solver/pgs/test_pgs_anisotropic.py _check). The stepped qvel is the cpu Sim's within the bound of
    tests/solver/wiring/test_simulator_variants.py."""
    from tests.solver.wiring import _pgs_device

    assert _pgs_device.check(dict(pgs_contact='anisotropic'), pgs_anisotropic, ('pgs_anisotropic',)) >= 2
