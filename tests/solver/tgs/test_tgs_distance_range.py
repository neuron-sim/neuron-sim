"""Analytic distance stops and dense rigid-pair replay with MuJoCo rotations.

Compare every entry diagnostic and exit state of the fixed-budget pair solver.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_distance_range.reference import tgs_distance_range
from neuron_sim.solver.tgs.tgs_distance_range.reference import tgs_distance_range as reference


def _pair(dtype, distance, speed):
    xpos = np.zeros((1, 2, 3), dtype)
    linear = np.zeros_like(xpos)
    xpos[0, 1, 0], linear[0, 1, 0] = distance, speed
    return dict(xpos=xpos, xquat=np.array([1, 0, 0, 0], dtype), linear=linear, angular=np.zeros_like(xpos),
                inv_mass=[0, 1], inv_inertia=np.zeros((2, 3, 3), dtype), local_anchor=np.zeros_like(xpos),
                lower=1, upper=2, valid=True, timestep=1, substeps=1, iterations=4)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('distance,speed,cap,side,impulse', [
    (0.5, -1, np.inf, 1, 0.75), (2.5, 1, np.inf, -1, -0.75),
    (0.5, 1, np.inf, 1, 0), (2.5, -1, np.inf, -1, 0),
    (1.5, 0.25, np.inf, 0, 0), (0.5, -1, 0.25, 1, 0.25),
    (2.5, 1, 0.125, -1, -0.125), (2.5, 1, 0, -1, 0),
])
def test_axis(dtype, distance, speed, cap, side, impulse):
    args = _pair(dtype, distance, speed)
    args.update(inv_mass=[0.5, 1.5], max_impulse=cap)
    result = tgs_distance_range(**args)
    expected = np.array([-0.5 * impulse, speed + 1.5 * impulse])
    np.testing.assert_array_equal(result.side, [[side]])
    np.testing.assert_array_equal(result.active, [[side != 0]])
    np.testing.assert_array_equal(result.response, [[2]])
    np.testing.assert_array_equal(result.impulse, [[impulse]])
    np.testing.assert_array_equal(result.linear[0, 0, :, 0], expected)
    np.testing.assert_array_equal(result.xpos[0, 0, :, 0], expected + [0, distance])
    np.testing.assert_array_equal(result.angular, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('cap,last_side,last_impulse', [(1.375, 0, 0), (1.5, -1, -0.625)])
def test_switch(dtype, sign, cap, last_side, last_impulse):
    args = _pair(dtype, 1.25 - sign * 0.75, -sign)
    args.update(lower=1.125, upper=1.375, timestep=3, substeps=3, max_impulse=cap)
    result = tgs_distance_range(**args)
    np.testing.assert_array_equal(result.side[0], [sign, sign, sign * last_side])
    np.testing.assert_array_equal(result.impulse[0], sign * np.array([cap, 0, last_impulse]))
    np.testing.assert_array_equal(result.total_impulse, [sign * (cap + last_impulse)])
    speed = cap - 1
    np.testing.assert_array_equal(result.linear[0, :, 1, 0], sign * np.array([speed, speed, speed + last_impulse]))
    np.testing.assert_array_equal(result.xpos[0, :, 0], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_immediate_switch(dtype):
    args = _pair(dtype, 0.5, -4)
    args.update(upper=1.5, timestep=2, substeps=2, max_impulse=1.5)
    result = tgs_distance_range(**args)
    np.testing.assert_array_equal(result.side[0], [1, -1])
    np.testing.assert_array_equal(result.axis[0, :, 0], [1, -1])
    np.testing.assert_array_equal(result.impulse[0], [1.5, -1.5])
    np.testing.assert_array_equal(result.linear[0, :, 1, 0], [-2.5, -1])
    np.testing.assert_array_equal(result.total_impulse, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('bound,speed', [(1, -1), (2, 1)])
def test_inclusive_boundary(dtype, bound, speed):
    args = _pair(dtype, 1.5, speed)
    args['xpos'] = np.repeat(args['xpos'], 129, axis=0)
    offset = np.arange(-64, 65, dtype=dtype) / 128
    args['xpos'][:, 1, 0] = bound + offset
    result = tgs_distance_range(**args)
    if dtype == np.float32:
        near = abs(offset) < 16 * np.finfo(dtype).eps * (1 + bound)
        assert near.mean() <= 0.01
    active = speed * offset >= 0
    np.testing.assert_array_equal(result.side[:, 0], np.where(active, -speed, 0))
    np.testing.assert_array_equal(result.impulse[:, 0], np.where(active, -offset - speed, 0))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_release(dtype):
    args = _pair(dtype, 0.5, -1)
    args.update(timestep=4, substeps=4, max_impulse=1.375)
    result = tgs_distance_range(**args)
    np.testing.assert_array_equal(result.active[0], [True, True, False, False])
    np.testing.assert_array_equal(result.impulse[0], [1.375, 0, 0, 0])
    np.testing.assert_array_equal(result.distance[0], [0.5, 0.875, 1.25, 1.625])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('speed', [-1, 1])
def test_equality(dtype, speed):
    args = _pair(dtype, 1.25, speed)
    args.update(upper=1)
    result = tgs_distance_range(**args)
    np.testing.assert_array_equal(result.active, True)
    np.testing.assert_array_equal(result.side, 0)
    np.testing.assert_array_equal(result.impulse, -0.25 - speed)
    np.testing.assert_array_equal(result.xpos[0, 0, 1], [1, 0, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_coincident_then_separate(dtype):
    args = _pair(dtype, 1, -0.25)
    args['local_anchor'][0, 0, 0] = 1
    args.update(substeps=2, timestep=2)
    with np.errstate(all='raise'):
        result = tgs_distance_range(**args)
    np.testing.assert_array_equal(result.axis[0], [[0, 0, 0], [-1, 0, 0]])
    np.testing.assert_array_equal(result.response[0], [0, 1])
    np.testing.assert_array_equal(result.active[0], [False, True])
    np.testing.assert_array_equal(result.impulse[0], [0, 0.5])
    np.testing.assert_array_equal(result.linear[0, :, 1, 0], [-0.25, -0.75])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fixed_and_padding(dtype):
    args = _pair(dtype, 3, 0)
    args.update(xpos=np.tile(args['xpos'], (1, 2, 1, 1)), valid=[[True, False]], inv_mass=0, substeps=3)
    args['angular'] = np.array([[[[0, 0, 0]], [[1, 2, 3]]]], dtype)
    with np.errstate(all='raise'):
        result = tgs_distance_range(**args)
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        actual = getattr(result, name)
        initial = np.broadcast_to(args[name], actual.shape[:2] + actual.shape[3:])
        np.testing.assert_array_equal(actual, np.repeat(initial[:, :, None], 3, axis=2))
    np.testing.assert_array_equal(result.response, 0)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.active[0, 0], True)
    for field in result[:8]:
        np.testing.assert_array_equal(field[0, 1], 0)


def _replay(xpos, xquat, linear, angular, inv_mass, inv_inertia, local_anchor, lower, upper,
            timestep, substeps, beta, max_impulse):
    duration = timestep / substeps
    weights = np.zeros((12, 12))
    velocity = np.hstack((linear, angular)).ravel()
    for body, start in enumerate((0, 6)):
        weights[start:start + 3, start:start + 3] = np.eye(3) * inv_mass[body]
        weights[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    history = []
    for _ in range(substeps):
        matrices = np.empty((2, 3, 3))
        jacobian = np.zeros((3, 12))
        anchor = xpos.copy()
        for body, start in enumerate((0, 6)):
            mujoco.mju_quat2Mat(matrices[body].ravel(), xquat[body])
            arm = matrices[body] @ local_anchor[body]
            anchor[body] += arm
            jacobian[:, start:start + 3] = np.eye(3)
            jacobian[:, start + 3:start + 6] = np.cross(np.eye(3), arm).T
        jacobian[:, :6] *= -1
        offset = anchor[1] - anchor[0]
        distance = np.sqrt(offset @ offset)
        axis = offset / distance
        row = axis @ jacobian
        response = row @ weights @ row
        side = int(distance <= lower) - int(distance >= upper)
        active = bool(side) or lower == upper
        if lower == upper:
            side = 0
        bias = beta * (np.clip(distance, lower, upper) - distance) / duration
        impulse = (bias - row @ velocity) / response if active else 0
        if impulse * side < 0:
            impulse = 0
        impulse = np.clip(impulse, -max_impulse, max_impulse)
        velocity = velocity + weights @ (row * impulse)
        linear, angular = np.split(velocity.reshape(2, 6), 2, axis=1)
        xpos = xpos + duration * linear
        for body in range(2):
            mujoco.mju_quatIntegrate(xquat[body], matrices[body].T @ angular[body], duration)
        history.append((anchor, distance, axis, side, active, bias, response, impulse,
                        linear, angular, xpos, xquat.copy()))
    fields = tuple(np.stack(values) for values in zip(*history, strict=True))
    return (*fields, fields[7].sum())


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 129])
def test_moving_anchors(dtype, count):
    rng = np.random.default_rng(9017)

    def sample(*shape):
        return rng.uniform(-1, 1, (count, 2, *shape)).astype(dtype)

    xpos = sample(3) * 0.1
    xpos[:, 1, 0] += 1.5
    xquat = sample(4)
    xquat /= np.linalg.norm(xquat, axis=-1, keepdims=True)
    factor = sample(3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=dtype) * 0.25
    inputs = dict(xpos=xpos, xquat=xquat, linear=sample(3) * 0.25, angular=sample(3) * 0.5,
                  inv_mass=1 + sample() * 0.5, inv_inertia=inertia, local_anchor=sample(3) * 0.25,
                  lower=np.resize(np.array([1.875, 0.75, 1.25], dtype), count),
                  upper=np.resize(np.array([2.5, 1, 1.75], dtype), count))
    settings = dict(timestep=2.5, substeps=5, beta=0.375, max_impulse=0.25)
    reference = [_replay(**{name: value[index].astype(np.float64) for name, value in inputs.items()},
                         **settings) for index in range(count)]
    expected = tuple(np.stack(values) for values in zip(*reference, strict=True))
    result = tgs_distance_range(**inputs, **settings, valid=True, iterations=3)
    assert np.any(result.impulse != 0)
    assert np.any(result.axis[:, 1:] != result.axis[:, :1])
    limit = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12
    if dtype == np.float32:
        near = np.zeros_like(expected[4])
        for bound in (inputs['lower'], inputs['upper']):
            near |= abs(expected[1] - bound[:, None]) < limit * (1 + bound[:, None])
        assert not near.any()
    ratios = {}
    for name, actual, desired in zip(result._fields, result, expected, strict=True):
        assert actual.shape == desired.shape
        if name in ('side', 'active'):
            np.testing.assert_array_equal(actual, desired)
            continue
        assert actual.dtype == dtype
        assert np.isfinite(actual).all()
        ratios[name] = float(np.max(abs(actual - desired) / (1 + abs(desired))) / limit)
    assert max(ratios.values()) <= 1, ratios


_LIMIT = 16 * np.finfo(np.float32).eps
_CASES = ('switch', 'release', 'equal', 'coincident', 'fixed', 'rotating', 'boundary', 'accumulated')


def _inputs(case, count):
    def full(value, *tail):
        return np.full((count, *tail), value, np.float32)

    xpos = full(0, 2, 3)
    xpos[:, 1, 0] = .5
    xquat = full(0, 2, 4)
    xquat[:, :, 0] = 1
    linear = full(0, 2, 3)
    linear[:, 1, 0] = -1
    mass = full(0, 2)
    mass[:, 1] = 1
    fields = dict(xpos=xpos, xquat=xquat, linear=linear, angular=full(0, 2, 3), inv_mass=mass,
                  inv_inertia=full(0, 2, 3, 3), local_anchor=full(0, 2, 3), lower=full(1), upper=full(2),
                  valid=np.ones(count, bool), beta=full(1), max_impulse=full(np.inf), accumulated=full(0))
    steps, duration = 3, 1.
    if case == 'switch':
        xpos[1::2, 1, 0] = 2
        linear[1::2, 1, 0] = 1
        fields.update(lower=full(1.125), upper=full(1.375), max_impulse=full(1.5))
    elif case == 'release':
        steps = 4
        fields['max_impulse'][:] = 1.375
    elif case == 'equal':
        fields.update(upper=full(1), beta=full(.25))
        linear[1::2, 1, 0] = 1
    elif case == 'coincident':
        steps = 2
        fields['local_anchor'][:, 0, 0] = .5
        linear[:, 1, 0] = -.25
    elif case == 'fixed':
        mass[:] = 0
        linear[:] = 0
        fields['valid'][1::2] = False
        fields['angular'][1::2] = [1, -2, 3]
        linear[1::2, 0] = [.5, 1, -.5]
    elif case == 'accumulated':
        # earlier sweeps of the first substep already applied these impulses; push side clamps at zero, cap 1.25
        steps = 2
        xpos[1::2, 1, 0] = 2.5
        linear[1::2, 1, 0] = .5
        fields['max_impulse'][:] = 1.25
        fields['beta'][:] = .625
        fields['accumulated'][:] = np.linspace(-1, 1.5, count, dtype=np.float32)
        fields['valid'][3] = False
    elif case == 'boundary':
        steps = 1
        xpos[:, 1, 0] = 1 + (np.arange(count) - 64) / 128
    elif case == 'rotating':
        duration = .5
        rng = np.random.default_rng(190)

        def sample(*tail):
            return rng.uniform(-1, 1, (count, 2, *tail)).astype(np.float32)

        xpos[:] = sample(3) * .1
        xpos[:, 1, 0] += 1.5
        xquat[:] = sample(4)
        xquat /= np.linalg.norm(xquat, axis=-1, keepdims=True)
        factor = sample(3, 3)
        inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32) * .25
        fields.update(linear=sample(3) * .25, angular=sample(3) * .5, inv_mass=1 + sample() * .5,
                      inv_inertia=inertia, local_anchor=sample(3) * .25, beta=full(.375), max_impulse=full(.25))
        fields['lower'][::3] = 1.875
        fields['upper'][1::3] = 1.125
    return fields, dict(timestep=duration * steps, substeps=steps, iterations=3)


def _compiled(kernel, fields, expected, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    count = len(fields['valid'])
    batches = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **fields))):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        counts = compiled.instruction_counts(folder)
        assert Path(neff).stat().st_size > 0 and counts['COPY_PREDICATED'] and counts['TENSOR_TENSOR']
        for name, output in zip(kernel.writes, outputs, strict=True):
            assert output.shape[:2] == (128, 1)
            assert output.dtype == (np.int32 if name in ('side', 'active') else np.float32)
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    # the outputs by name, as the NKI tier returns them (the 'accumulated' case reads actual.impulse)
    return type(expected)._make(np.concatenate(parts)[:count].reshape(target.shape)
                                for parts, target in zip(zip(*batches, strict=True), expected, strict=True))


def _check(case, fields, actual, expected):
    near = np.zeros_like(expected.active)
    for name in ('lower', 'upper'):
        bound = fields[name][:, None]
        near |= abs(expected.distance - bound) < _LIMIT * (1 + bound)
    assert near.mean() <= .01
    ratios = {}
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape
        if name in ('side', 'active'):
            np.testing.assert_array_equal(value, target)
            continue
        assert value.dtype == np.float32 and np.isfinite(value).all()
        error = abs(value.astype(np.float64) - target)
        ratio = error / (_LIMIT * (1 + abs(target.astype(np.float64))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        ratios[name] = float(ratio.max()), int(worst[0]), float(error.max())
        if name in ('xpos', 'xquat', 'linear', 'angular'):
            fixed = (fields['inv_mass'] == 0) | ~fields['valid'][:, None]
            np.testing.assert_array_equal(value.transpose(0, 2, 1, 3)[fixed].view(np.uint32),
                                          target.transpose(0, 2, 1, 3)[fixed].view(np.uint32))
        if case == 'fixed':
            np.testing.assert_array_equal(value, target)
    assert max(entry[0] for entry in ratios.values()) <= 1, ratios
    if case == 'switch':
        np.testing.assert_array_equal(actual[3][:2], [[1, 1, -1], [-1, -1, 1]])
        np.testing.assert_array_equal(actual[7][0], [1.5, 0, -.625])
    elif case == 'release':
        np.testing.assert_array_equal(actual[4][0], [1, 1, 0, 0])
        np.testing.assert_array_equal(actual[7][0], [1.375, 0, 0, 0])
    elif case == 'coincident':
        np.testing.assert_array_equal(actual[4][0], [0, 1])
    elif case == 'rotating':
        assert np.any(actual[2][:, 1:] != actual[2][:, :1])
        assert np.all(np.any(actual[9][:, -1] != fields['angular'], axis=(0, 2)))


@pytest.mark.parametrize('case', _CASES)
@pytest.mark.parametrize('tier', (pytest.param('nki', marks=pytest.mark.simulator),
                                  pytest.param('trn2', marks=pytest.mark.compiled)))
def test_trace(tier, case, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_distance_range import kernel as device

    count = {'release': 1, 'rotating': 129, 'boundary': 129}.get(case, 7)
    fields, budget = _inputs(case, count)
    expected = reference(**fields, **budget)
    kernel = device.build(**budget)
    assert kernel.writes == expected._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if tier == 'nki':
        actual = device.tgs_distance_range(**fields, **budget)
        assert actual.side.dtype == np.int8 and actual.active.dtype == np.bool_
    else:
        actual = _compiled(kernel, fields, expected, tmp_path, monkeypatch)
    _check(case, fields, actual, expected)
    if case == 'accumulated':
        zero = reference(**{**fields, 'accumulated': None}, **budget)
        assert not np.array_equal(expected.impulse[:, 0], zero.impulse[:, 0])
        assert actual.impulse[3, 0] == 0 and np.all(np.abs(actual.impulse) <= 1.25)
