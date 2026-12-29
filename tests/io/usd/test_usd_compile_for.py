"""compile_for: the compile_usd model with joint ranges clamped for the simulation dtype, as load_usd uses it."""

import math

import numpy as np
import pytest

from neuron_sim.io.usd.usd_step_extension import compile_for, compile_usd, load_usd
from neuron_sim.sim import Sim

HEADER = '#usda 1.0\n'
APIS = '(prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"])'
BODY = f'def Sphere "Ball" {APIS} {{ double radius = 25 float physics:mass = 2 }}'
SCENE = '''def PhysicsScene "Physics" {
    vector3f physics:gravityDirection = (0,0,-2)
    float physics:gravityMagnitude = 800
    int physics:timeStepsPerSecond = 128
}'''
BASE = HEADER + '(upAxis="Z")' + SCENE + BODY
# One side open on rotX and transY, a fixed value on transZ: ranges [[-.04, inf], [.02, .02], [-inf, pi/2]].
ONE_SIDED = BASE + '''def PhysicsJoint "Guide" (apiSchemas=["PhysicsLimitAPI:rotX", "PhysicsLimitAPI:transY",
    "PhysicsLimitAPI:transZ"]) {rel physics:body1=</Ball> float limit:rotX:physics:high=90
    float limit:transY:physics:low=-4 float limit:transZ:physics:low=2 float limit:transZ:physics:high=2}'''
# Two limits that differ in float64 but round to one float32 value.
COLLAPSE = BASE + '''def PhysicsPrismaticJoint "Slide" { rel physics:body1 = </Ball> token physics:axis = "Z"
    float physics:lowerLimit = 1 float physics:upperLimit = 1.000000001 }'''
FIXED_ONLY = BASE + 'def PhysicsFixedJoint "Fix" {rel physics:body1=</Ball>}'
DTYPES = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _clamped(model, dtype):
    """The ranges of ``model`` with infinite sides replaced the way load_usd always did."""
    expected = model.jnt_range.copy()
    maximum = float(np.finfo(dtype).max)
    expected[np.isposinf(expected)] = maximum
    expected[np.isneginf(expected)] = -maximum
    return expected


def test_compile_usd_keeps_infinities():
    model = compile_usd(ONE_SIDED)
    np.testing.assert_array_equal(model.jnt_range[1:4], [[-.04, np.inf], [.02, .02], [-np.inf, np.pi / 2]])


@DTYPES
def test_infinite_sides_become_dtype_extremes(dtype):
    raw = compile_usd(ONE_SIDED)
    model = compile_for(ONE_SIDED, dtype)
    assert np.isfinite(model.jnt_range).all()
    np.testing.assert_array_equal(model.jnt_range, _clamped(raw, dtype))
    maximum = float(np.finfo(dtype).max)
    np.testing.assert_array_equal(model.jnt_range[1:4], [[-.04, maximum], [.02, .02], [-maximum, np.pi / 2]])
    np.testing.assert_array_equal(model.jnt_limited, raw.jnt_limited)


@DTYPES
def test_everything_but_ranges_equals_compile_usd(dtype):
    raw = compile_usd(ONE_SIDED)
    model = compile_for(ONE_SIDED, dtype)
    assert (model.nq, model.nv, model.nbody, model.njnt, model.ngeom) == (raw.nq, raw.nv, raw.nbody, raw.njnt,
                                                                            raw.ngeom)
    for name in ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'jnt_type', 'jnt_axis', 'jnt_pos',
                 'geom_size', 'geom_type'):
        np.testing.assert_array_equal(getattr(model, name), getattr(raw, name), err_msg=name)


def test_other_dtypes_are_not_clamped():
    model = compile_for(ONE_SIDED, np.float16)
    np.testing.assert_array_equal(model.jnt_range, compile_usd(ONE_SIDED).jnt_range)
    assert np.isinf(model.jnt_range).any()


def test_range_that_collapses_in_float32_is_refused():
    with pytest.raises(ValueError, match='not representable'):
        compile_for(COLLAPSE, np.float32)
    with pytest.raises(ValueError, match='not representable'):
        load_usd(COLLAPSE, dtype=np.float32)
    low, high = compile_for(COLLAPSE, np.float64).jnt_range[0]
    assert math.isfinite(low) and math.isfinite(high) and low < high


def test_accepts_a_path(tmp_path):
    path = tmp_path / 'one_sided.usda'
    path.write_text(ONE_SIDED)
    np.testing.assert_array_equal(compile_for(path, np.float32).jnt_range,
                                  compile_for(ONE_SIDED, np.float32).jnt_range)


@DTYPES
def test_load_usd_uses_compile_for(dtype):
    sim = load_usd(ONE_SIDED, nenv=2, dtype=dtype)
    assert isinstance(sim, Sim)
    assert sim.nenv == 2 and sim.dtype == np.dtype(dtype) and sim.device == 'cpu'
    np.testing.assert_array_equal(sim._model.jnt_range, compile_for(ONE_SIDED, dtype).jnt_range)


def _fixed_only(device):
    sim = load_usd(FIXED_ONLY, nenv=2, device=device)
    sim.step(3)
    return sim.read('time', 'xpos', 'xquat')


def fixed_stage(device):
    """Three steps of a stage whose only body is fixed (nv 0) on ``device`` against cpu: the time bit for bit, the
    body poses within 16 float32 eps of 1 + |cpu| (the kinematics kernel's bound)."""
    assert compile_for(FIXED_ONLY, np.float32).nv == 0
    want, got = _fixed_only('cpu'), _fixed_only(device)
    np.testing.assert_array_equal(got['time'], want['time'])
    for name in ('xpos', 'xquat'):
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(want[name].astype(float)))
        assert (np.abs(got[name].astype(float) - want[name]) <= bound).all(), name


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['simulator', 'trainium'])
def test_load_usd_steps_a_stage_without_a_moving_dof(device):
    """load_usd refused a stage without a moving degree of freedom on the kernel devices until 2026-12-28 ('the NKI
    step requires at least one moving degree of freedom'), though the step runs without one. trainium runs on
    tests.support.simulated_trainium (its launches in the NKI simulator); tests/chip/io/test_usd_fixed_stage.py
    runs it on a NeuronCore."""
    from contextlib import nullcontext

    from tests.support.simulated_trainium import trainium

    with trainium() if device == 'trainium' else nullcontext():
        fixed_stage(device)
