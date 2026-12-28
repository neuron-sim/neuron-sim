"""noslip_sweep in place of noslip_step with Options(noslip="sweep"): the stepped force against the operator."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.primitives.support import reference as support
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import assemble
from tests.solver.wiring.test_noslip_restart import XML

QPOS = np.array([[-1, 0, .12, 1, 0, 0, 0, 1, 0, .12, 1, 0, 0, 0]])
QVEL = np.array([[1., 0, 0, 0, 0, 4, -.5, .5, 0, 3, 0, 0]])
ITERATIONS = 2
BOUND = 16 * np.finfo(np.float32).eps


def stepped(options, xml=XML, qpos=QPOS, qvel=QVEL):
    sim = Sim(xml, len(qpos), 'reference', np.float64, options=(options,))
    sim.reset(qpos=qpos, qvel=qvel)
    sim.step()
    return sim


def solved(xml=XML, qpos=QPOS, qvel=QVEL, noslip=False):
    """The Newton solve the NoSlip variants start from (after noslip_step when ``noslip``), in body space.

    Returns the model, the solved data, the ``IterativeStepState.rigid`` arguments with the bodies'
    post-solve velocities, the COM Jacobians (E,B,V,3), the contact-frame impulses (E,C,6) and the
    contacts with tangent rows.
    """
    source = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(source)
    model = replace(model, opt=replace(model.opt, noslip_iterations=ITERATIONS))
    data = solve_newton.run(model, assemble((source, model), qpos, qvel, np.float64))
    if noslip:
        data = noslip_step.run(model, data)
    state = IterativeStepState(model, data)
    args = state.rigid(model.opt.iterations)
    linear, angular = support.jac(model, data, data.xipos, np.arange(model.nbody))
    delta = state.dt * data.qacc
    args['cvel'][..., :3] += np.einsum('ebvi,ev->ebi', angular, delta)
    args['cvel'][..., 3:] += np.einsum('ebvi,ev->ebi', linear, delta)
    load = state.dt * contact_force(model, data)
    return model, data, args, linear, angular, load, args['valid'] & (data.contact_dim >= 3)


def torque_impulse(args, angular, torque):
    """Generalized impulse (E,V) of pure moments (E,C,3) on side 1 of each contact, opposite on side 0."""
    env = np.arange(len(torque))[:, None]
    return sum(sign * np.einsum('ecvi,eci->ev', angular[env, args['body_id'][..., side]], torque)
               for side, sign in enumerate((-1, 1)))


def test_noslip_sweep_correction():
    sim = stepped(Options(method='newton', noslip_iterations=ITERATIONS, noslip='sweep'))
    model, data, args, _, _, load, valid = solved()
    assert valid.sum() == 2
    pos, bodies, frame = data.contact_pos[0], args['body_id'][0], args['frame']
    point = [support.jac(model, data, pos[None], bodies[:, side])[0] for side in (0, 1)]
    jacobian = np.einsum('ecvi,ecki->eckv', point[1] - point[0], frame[..., 1:3, :])
    nenv, ncon = valid.shape
    response = solve_m.solve(model, data.qLD, data.qLDiagInv, jacobian.reshape(nenv, 2 * ncon, -1))
    response = response.reshape(jacobian.shape).swapaxes(-1, -2)
    dt = model.opt.timestep
    change, _, _, _ = ops.reference('noslip_sweep')(
        data.qvel + dt * data.qacc, load[..., 0], jacobian, response, data.contact_friction[..., 0], load[..., 1:3],
        valid, ITERATIONS)
    assert np.abs(change).max() > 0
    expected = data.qfrc_constraint + np.einsum('eckv,eck->ev', jacobian, change) / dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-6, atol=1e-8)
    slots = np.flatnonzero(valid[0])
    rows = make_constraint_layout(model).contact_efc_address[slots] + 1
    assert_allclose(sim.read('efc_force')['efc_force'][:, rows], data.efc_force[:, rows] + change[:, slots, 0] / dt,
                    rtol=1e-6, atol=1e-8)


def test_noslip_variant_options_are_checked():
    with pytest.raises(ValueError, match='needs noslip_iterations'):
        Options(method='newton', noslip='sweep')
    with pytest.raises(ValueError, match='expected one of'):
        Options(method='newton', noslip_iterations=1, noslip='other')
    with pytest.raises(ValueError, match='needs noslip_iterations'):
        Options(method='newton', conveyor=np.zeros((3, 3)))
    with pytest.raises(ValueError, match='geoms'):
        Sim(XML, 1, 'reference', options=(Options(method='newton', noslip_iterations=1, conveyor=np.zeros((2, 3))),))


def _close(name, actual, expected):
    """Every float output within 16 float32 eps of 1 + |reference| (the bound of the NoSlip kernel tests), every
    integer and boolean output equal; named tuples and tuples field by field."""
    if isinstance(expected, tuple):
        assert len(actual) == len(expected), name
        for index, (part, target) in enumerate(zip(actual, expected, strict=True)):
            _close(f'{name}.{getattr(expected, "_fields", range(len(expected)))[index]}', part, target)
        return
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    if expected.dtype.kind != 'f':
        assert_array_equal(actual, expected, err_msg=name)
        return
    error = np.abs(actual.astype(np.float64) - expected) / (BOUND * (1 + np.abs(expected.astype(np.float64))))
    assert np.isfinite(actual).all() and error.max(initial=0) <= 1, (name, float(error.max(initial=0)))


def on_device(name, options, xml=XML, qpos=QPOS, qvel=QVEL, fields=('qfrc_constraint', 'qacc')):
    """One step with ``options`` on the simulator and on cpu (float32): on the simulator the operator's kernel
    entry runs and builds its kernel, never the NumPy reference; on cpu the reference runs and no kernel is
    built. Each kernel call returns the reference's outputs on the same inputs within 16 float32 eps of
    1 + |value| (the bound of the operator's kernel tests, tests/solver/noslip/test_<name>.py), and the stepped
    ``fields`` of both devices agree. Returns the simulator Sim."""
    from unittest import mock

    operator = ops.get(name)
    kernel, reference = ops.locate(name, 'kernel'), ops.locate(name, 'reference')
    entry, numpy_entry = operator.device_entry, operator.default_reference
    original, numpy_original = getattr(kernel, entry), getattr(reference, numpy_entry)
    sims = {}
    for device in ('sim', 'reference'):
        calls = []

        def record(*args, calls=calls, **kwargs):
            result = original(*args, **kwargs)
            calls.append((args, kwargs, result))
            return result

        sim = Sim(xml, len(qpos), device, np.float32, options=(options,))
        sim.reset(qpos=qpos.astype(np.float32), qvel=qvel.astype(np.float32))
        with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
              mock.patch.object(kernel, entry, side_effect=record),
              mock.patch.object(reference, numpy_entry, wraps=numpy_original) as numpy):
            sim.step()
        if device == 'sim':
            assert calls and build.call_count >= 1 and numpy.call_count == 0, (len(calls), build.call_count,
                                                                                numpy.call_count)
        else:
            assert not calls and build.call_count == 0 and numpy.call_count >= 1, (len(calls), build.call_count)
        for args, kwargs, result in calls:
            _close(name, result, numpy_original(*args, **kwargs))
        sims[device] = sim
    for field in fields:
        actual, expected = sims['sim'].read(field)[field], sims['reference'].read(field)[field]
        assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, err_msg=field)
    return sims['sim']


@pytest.mark.simulator
def test_noslip_sweep_on_simulator():
    on_device('noslip_sweep', Options(method='newton', noslip_iterations=ITERATIONS, noslip='sweep'))
