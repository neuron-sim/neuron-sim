"""actuator_work_view as a query: actuator power and work ledgers of a stepped pendula batch."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.support import fixtures

FORCES = ('ctrl', 'qfrc_applied', 'xfrc_applied')


def stepped(nenv=3, steps=2, device='reference', dtype=np.float64):
    """The pendula scene (free, ball, slide and hinge joints, springs, dampers, actuators, tendons) from
    seeded states with controls and applied loads, stepped and recomputed into one consistent frame."""
    model = fixtures.model('pendula')
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    sources = fixtures.states(model, nenv, seed=31)
    sim = Sim(model, nenv, device, dtype)
    sim.reset(**{name: np.array([getattr(row, name) for row in sources], dtype) for name in ('qpos', 'qvel')})
    sim.write(**{name: np.array([getattr(row, name) for row in sources], dtype) for name in FORCES})
    if steps:
        sim.step(steps)
        sim.forward()
    return sim


def matches(actual, expected):
    """Two results are equal field by field, nested tuples included."""
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for got, want in zip(actual, expected, strict=True):
            matches(got, want)
    else:
        assert_array_equal(actual, expected)


def test_actuator_work_view_query():
    sim = stepped()
    model = sim._model
    nu = model.nu
    ids = np.arange(nu) % 2
    reference = ops.reference('actuator_work_view')
    old = None
    for _ in range(2):
        state = sim.read('actuator_moment', 'qvel', 'actuator_force')
        result = sim.query('actuator_work_view', group_ids=ids, old_work=old)
        expected = reference(state['actuator_moment'], state['qvel'], state['actuator_force'], ids, 2,
                             model.opt.timestep, old)
        matches(result, expected)
        assert np.any(result.actuator_power.net != 0)
        old = result.next_work
        sim.step()
        sim.forward()


def counted(name, function='run'):
    """Patches that count the builds of the kernel of ``name`` and the calls of its NumPy reference ``function``."""
    from unittest import mock

    kernel, reference = ops.locate(name, 'kernel'), ops.locate(name, 'reference')
    return (mock.patch.object(kernel, 'build', wraps=kernel.build),
            mock.patch.object(reference, function, wraps=getattr(reference, function)))


BOUND = 16 * np.finfo(np.float32).eps


def within(actual, expected, bound=BOUND, name=''):
    """Float32 ``actual`` within ``bound`` of 1 + |expected| (the kernel tests' bound); nested tuples included."""
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected), name
        for field, got, want in zip(getattr(expected, '_fields', range(len(expected))), actual, expected, strict=True):
            within(got, want, bound, f'{name}.{field}')
        return
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (name, actual.dtype, expected.dtype)
    if expected.dtype.kind in 'biu':
        assert_array_equal(actual, expected, err_msg=name)
        return
    assert np.isfinite(actual).all(), name
    ratio = np.abs(actual.astype(float) - expected) / (bound * (1 + np.abs(expected.astype(float))))
    assert ratio.max(initial=0) <= 1, (name, float(ratio.max()))


@pytest.mark.simulator
def test_actuator_work_view_query_on_simulator():
    """On a simulator Sim the query builds the operator's kernel once per DOF count and group mapping and launches
    it, never the NumPy reference; on cpu it runs the reference and builds nothing. Two frames, the ledger carried:
    every field is the reference's on the same frame within 16 float32 eps of 1 + |value|, the bound of the
    kernel test (tests/sensors/observation/test_actuator_work_view.py, _kernel_check)."""
    from neuron_sim.sensors.wiring import actuator_work_view as glue

    for device in ('sim', 'reference'):
        glue._kernel.cache_clear()
        sim = stepped(nenv=2, steps=0, device=device, dtype=np.float32)
        sim.forward()
        model = sim._model
        ids = np.arange(model.nu) % 2
        build, numpy = counted('actuator_work_view', 'actuator_work_view')
        frames, old = [], None
        with build as built, numpy as called:
            for frame in range(2):
                state = sim.read('actuator_moment', 'qvel', 'actuator_force')
                reset = np.array([frame == 1, False])
                result = sim.query('actuator_work_view', group_ids=ids, old_work=old, reset=reset)
                frames.append((state, reset, result))
                old = result.next_work
                sim.step()
                sim.forward()
        counts = built.call_count, called.call_count
        assert counts == ((1, 0) if device == 'sim' else (0, 2)), (device, counts)
        old = None
        for state, reset, result in frames:
            expected = ops.reference('actuator_work_view')(
                state['actuator_moment'], state['qvel'], state['actuator_force'], ids, 2, model.opt.timestep, old,
                reset=reset)
            within(result, expected)
            old = expected.next_work
        assert np.any(result.actuator_power.net != 0) and result.actuator_power.net.dtype == np.float32
