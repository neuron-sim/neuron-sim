"""Scalar matrix and virtual-work checks for maximal-coordinate limits, then the kernel against the reference.

The kernel cases run mixed maximal joint limits on the NKI and trn2 instruction simulators.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_joint_limit.reference import run
from neuron_sim.constraint.maximal.maximal_joint_limit.reference import run as reference
from tests.support import compiled
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, hinge, count=1):
    def tiled(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    return dict(xpos=tiled(np.zeros((2, 3))), xquat=tiled([[1, 0, 0, 0]] * 2),
                local_anchor=tiled(np.zeros((2, 3))), velocity=tiled(np.zeros((2, 3))),
                omega=tiled(np.zeros((2, 3))), inv_inertia=tiled([np.eye(3), 2 * np.eye(3)]),
                inv_mass=tiled([2, 1]), local_axis=tiled([0, 0, 1]), hinge=np.full(count, hinge, bool),
                limits=tiled([0, 1]), reference=tiled(0), beta=tiled(0.25), dt=tiled(0.125),
                valid=np.ones(count, bool), impulse=tiled([0, 0]))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _reference(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
               limits, reference, beta, dt, valid, impulse):
    base, tip = map(_rotation, xquat)
    axis = base @ local_axis
    start = xpos[0] + base @ local_anchor[0]
    end = xpos[1] + tip @ local_anchor[1]
    if hinge:
        rotation = base.T @ tip
        skew = rotation - rotation.T
        sine = local_axis @ skew[[2, 0, 1], [1, 2, 0]]
        scale = np.prod(np.sum(xquat ** 2, axis=1))
        twice_real_squared = (np.trace(rotation) + scale) / 2
        isotropic = (twice_real_squared - scale) * (local_axis @ local_axis)
        twice_axial_squared = local_axis @ rotation @ local_axis - isotropic
        cosine = twice_real_squared - twice_axial_squared
        principal = math.atan2(sine, cosine)
        turns = math.floor(reference / math.tau)
        coordinate = min((principal + offset * math.tau for offset in range(turns - 1, turns + 3)),
                         key=lambda value: (abs(value - reference), -value))
    else:
        coordinate = (end - start) @ axis

    def rate(twist):
        first, spin0, second, spin1 = twist.reshape(4, 3)
        if hinge:
            return (spin1 - spin0) @ axis
        point0 = first + np.cross(spin0, start - xpos[0])
        point1 = second + np.cross(spin1, end - xpos[1])
        return (point1 - point0) @ axis + (end - start) @ np.cross(spin0, axis)

    twist = np.hstack((velocity, omega)).ravel()
    speed = rate(twist)
    jacobian = np.array([rate(unit) for unit in np.eye(12)])
    inverse = np.zeros((12, 12))
    for body in (0, 1):
        offset = 6 * body
        inverse[offset:offset + 3, offset:offset + 3] = np.eye(3) * inv_mass[body]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = inv_inertia[body]
    response = jacobian @ inverse @ jacobian
    active = np.zeros(2, bool)
    bias, mass, total = np.zeros((3, 2))
    for row, direction in enumerate((1, -1)):
        depth = direction * (limits[row] - coordinate)
        if not valid or depth < 0:
            continue
        active[row] = True
        bias[row] = beta * depth / dt
        if response > 0:
            mass[row] = 1 / response
            change = max(-impulse[row], (bias[row] - direction * rate(twist)) / response)
            total[row] = impulse[row] + change
            twist += inverse @ (jacobian * direction * change)
    updated = twist.reshape(2, 6)
    return coordinate, speed, active, bias, mass, total, updated[:, :3], updated[:, 3:], not valid or response <= 0


def _check(inputs):
    before = {name: value.copy() for name, value in inputs.items()}
    rows = [_reference(**{name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs['valid']))]
    with np.errstate(all='raise'):
        result = run(**inputs)
    for name, value in before.items():
        np.testing.assert_array_equal(inputs[name], value)
    for actual, expected in zip(result, zip(*rows, strict=True), strict=True):
        expected = np.asarray(expected)
        assert actual.shape == expected.shape
        if expected.dtype == np.bool_:
            np.testing.assert_array_equal(actual, expected, strict=True)
        else:
            assert actual.dtype == inputs['xpos'].dtype
            assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)
    return result


@pytest.mark.parametrize('hinge', [False, True])
@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('depth,inward', [(0, -3), (0, 0), (0, 3), (-0.25, -3), (0.5, -2), (0.5, 0), (0.5, 3)])
def test_limit_direction(dtype, hinge, side, depth, inward):
    inputs = _inputs(dtype, hinge)
    inputs['limits'][0] = [depth, 1] if side == 0 else [-1, -depth]
    inputs['omega' if hinge else 'velocity'][0, 1, 2] = inward if side == 0 else -inward
    result = _check(inputs)
    assert result.active[0, side] == (depth >= 0)
    assert (result.impulse[0, side] > 0) == (depth >= 0 and inward < 2 * depth)
    assert result.impulse[0, 1 - side] == 0


@pytest.mark.parametrize('turns', [-3, 0, 2])
def test_wrap_and_quaternion_sign(dtype, turns):
    inputs = _inputs(dtype, True, 4)
    angles = np.array([3.3, 3.3, -3.3, -3.3])
    inputs['xquat'][:, 1, 0] = np.cos(angles / 2)
    inputs['xquat'][:, 1, 3] = np.sin(angles / 2)
    inputs['xquat'][1::2, 1] *= -1
    inputs['reference'][:] = turns * math.tau + np.sign(angles) * 3.0
    inputs['limits'][:] = turns * math.tau + np.array([-3.2, 3.2])
    result = _check(inputs)
    np.testing.assert_array_equal(result.coordinate[::2], result.coordinate[1::2])
    np.testing.assert_array_equal(result.active[:, 1], angles > 0)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('fixed', [None, 0, 1])
def test_oblique_mixed_pairs(dtype, count, fixed):
    rng = np.random.default_rng(921)
    inputs = _inputs(dtype, False, count)
    inputs['hinge'][1::2] = True
    for name in ('xpos', 'local_anchor', 'omega', 'velocity', 'xquat', 'local_axis'):
        values = rng.normal(size=inputs[name].shape)
        if name in ('xquat', 'local_axis'):
            values /= np.linalg.norm(values, axis=-1, keepdims=True)
        inputs[name][:] = values
    inputs['inv_inertia'][:] = [[1, 0.2, -0.1], [0.2, 2, 0.3], [-0.1, 0.3, 1.5]]
    inputs['reference'][:] = rng.uniform(-4, 4, count)
    inputs['limits'][:] = [-0.4, 0.6]
    inputs['impulse'][:] = rng.uniform(0, 1, (count, 2))
    if fixed is not None:
        inputs['inv_mass'][:, fixed] = 0
        inputs['inv_inertia'][:, fixed] = 0
    result = _check(inputs)
    if fixed is not None:
        for name in ('velocity', 'omega'):
            np.testing.assert_array_equal(getattr(result, name)[:, fixed], inputs[name][:, fixed])


@pytest.mark.parametrize('hinge', [False, True])
def test_zero_response_and_disabled(dtype, hinge):
    inputs = _inputs(dtype, hinge, 7)
    inputs['valid'][::3] = False
    inputs['dt'][::3] = 0
    inputs['limits'][:, 0] = 0.5
    inputs['impulse'][:] = 2
    inputs['inv_mass'][1:5] = 0
    inputs['inv_inertia'][1:5, :, 2, 2] = 0
    inputs['inv_inertia'][1] = 0
    result = _check(inputs)
    np.testing.assert_array_equal(result.no_response, [True] * 5 + [False, True])
    np.testing.assert_array_equal(result.impulse[result.no_response], 0)


@pytest.mark.parametrize('hinge', [False, True])
def test_coincident_bounds_sequential_projection(dtype, hinge):
    inputs = _inputs(dtype, hinge, 2)
    inputs['limits'][:] = 0
    inputs['omega' if hinge else 'velocity'][:, 1, 2] = [-3, 6]
    inputs['impulse'][:] = [1, 0]
    result = _check(inputs)
    np.testing.assert_array_equal(result.active, True)
    np.testing.assert_array_equal(result.impulse, [[2, 0], [0, 1]])


@pytest.mark.parametrize('hinge', [False, True])
def test_accumulate_and_release(dtype, hinge):
    inputs = _inputs(dtype, hinge)
    field = 'omega' if hinge else 'velocity'
    inputs[field][0, 1, 2] = -6
    for speed, expected in [(-6, 2), (0, 2), (3, 1), (6, 0)]:
        inputs[field][0, 1, 2] = inputs[field][0, 0, 2] + speed
        result = _check(inputs)
        assert result.impulse[0, 0] == expected
        inputs.update(velocity=result.velocity, omega=result.omega, impulse=result.impulse)


@pytest.mark.parametrize('hinge', [False, True])
def test_next_frame_discards_stale_side(dtype, hinge):
    inputs = _inputs(dtype, hinge, 2)
    field = 'omega' if hinge else 'velocity'
    inputs[field][:, 1, 2] = -3
    first = _check(inputs)
    inputs['impulse'] = first.impulse
    inputs[field][:, 1, 2] = 3
    if hinge:
        inputs['xquat'][:, 1, 0] = np.cos([0.25, 0.75])
        inputs['xquat'][:, 1, 3] = np.sin([0.25, 0.75])
    else:
        inputs['xpos'][:, 1, 2] = [0.5, 1.5]
    second = _check(inputs)
    np.testing.assert_array_equal(second.impulse[:, 0], 0)
    np.testing.assert_array_equal(getattr(second, field)[0], inputs[field][0])
    assert second.impulse[1, 1] > 0


CASES = ('touch', 'penetrate', 'free', 'leave', 'release', 'seed', 'fixed0', 'fixed1',
         'immovable', 'locked', 'disabled', 'turn')


def _oblique(count):
    inputs = _inputs(np.float32, False, count)
    rng = np.random.default_rng(921)
    inputs['hinge'][1::2] = True
    for name in ('xpos', 'local_anchor', 'omega', 'velocity', 'xquat', 'local_axis'):
        values = rng.normal(size=inputs[name].shape)
        if name in ('xquat', 'local_axis'):
            values /= np.linalg.norm(values, axis=-1, keepdims=True)
        inputs[name][:] = values
    inputs['reference'][:] = rng.uniform(-4, 4, count)
    inputs['limits'][:] = [-0.4, 0.6]
    inputs['impulse'][:] = rng.uniform(0, 1, (count, 2))
    inputs['inv_inertia'][:] = [[1, .2, -.1], [.2, 2, .3], [-.1, .3, 1.5]]
    return inputs


def _mixed():
    data = _inputs(np.float32, False, 129)
    for index in range(129):
        hinge = index % 2 == 1
        side = (index // 2) % 2
        case = CASES[(index // 4) % len(CASES)]
        sign = 1 - 2 * side
        data['hinge'][index] = hinge
        depth = {'touch': 0., 'free': -.25, 'locked': 0.}.get(case, .5)
        data['limits'][index] = [depth, 2.] if not side else [-2., -depth]
        speed = data['omega' if hinge else 'velocity'][index]
        speed[1, 2] = sign * (4 if case in ('leave', 'release') else -2)
        if case == 'release':
            data['impulse'][index, side] = .25
        if case == 'seed':
            data['impulse'][index] = [1., 2.]
        if case in ('fixed0', 'fixed1', 'immovable'):
            fixed = {'fixed0': 0, 'fixed1': 1, 'immovable': slice(None)}[case]
            data['inv_mass'][index, fixed] = 0
            data['inv_inertia'][index, fixed] = 0
        if case == 'locked':
            data['limits'][index] = 0
            data['impulse'][index] = [.5, 1.]
        if case == 'disabled':
            data['valid'][index] = False
            data['dt'][index] = 0
        if case == 'turn':
            data['reference'][index] = sign * 6.1
            data['xquat'][index, 1] = [-.8, 0, 0, -.6]
    data['xquat'][48:50, 1] = [0, 0, 0, -1]
    data['velocity'][90, 1, 2] = np.nan
    data['omega'][91, 1, 2] = np.inf
    data['xpos'][-1, 1, 2] = -.75
    return data


@pytest.fixture(scope='module', params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.constraint.maximal.maximal_joint_limit import kernel as joint
    from tests.support.kernel_contract_checks import simulator_only

    kernel = joint.build()
    assert kernel.sbuf_peak <= 212984
    if request.param == 'level2':
        compiler = compiled.fresh()

    def launch(args):
        if request.param == 'level1':
            with simulator_only(), np.errstate(invalid='ignore'):
                return kernel.simulate_batch(*args)
        folder = tmp_path_factory.mktemp('joint_limit')
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler.instruction_counts(folder)
        assert sum(counts.values()) > 0
        return outputs

    def check(data, padding=False):
        count = len(data['valid'])
        with np.errstate(invalid='ignore'):
            expected = reference(**data)
        assert kernel.writes == expected._fields
        batches = []
        for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
            outputs = launch(args)
            used = min(128, count - 128 * batch)
            if padding and used < 128:
                other = next(kernel.batches(SimpleNamespace(nenv=128, **_oblique(128))))
                for arg, replacement in zip(args, other, strict=True):
                    arg[used:] = replacement[used:]
                altered = launch(args)
                for before, after in zip(outputs, altered, strict=True):
                    np.testing.assert_array_equal(before[:used].view(np.uint32), after[:used].view(np.uint32))
                assert np.any(outputs[0][used:] != altered[0][used:])
            batches.append(outputs)
        actual = []
        for parts, want in zip(zip(*batches, strict=True), expected, strict=True):
            rows, width = {1: (1, 1), 2: (1, 2), 3: (2, 3)}[want.ndim]
            assert all(part.shape == (128, 1, rows, width) for part in parts)
            values = np.concatenate(parts).reshape(-1, *want.shape[1:])[:count]
            if want.dtype == bool:
                np.testing.assert_array_equal(values, want.astype(np.int32), strict=True)
                values = values.astype(bool)
            actual.append(values)
        result = joint.JointLimitResult(*actual)
        _compare(result, expected, data)
        return result

    return check


def _compare(result, expected, data):
    worst = (0., '', 0)
    for name, actual, want in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == want.shape and actual.dtype == want.dtype
        if want.dtype == bool:
            np.testing.assert_array_equal(actual, want)
            continue
        for classify in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classify(actual), classify(want))
        finite = np.isfinite(want)
        ratio = np.zeros(want.shape)
        target = want[finite].astype(np.float64)
        ratio[finite] = abs(actual[finite] - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
        worst = max(worst, (ratio.max(), name, np.unravel_index(ratio.argmax(), ratio.shape)[0]))
    assert worst[0] <= 1, worst
    for name in ('velocity', 'omega'):
        fixed = data['inv_mass'] == 0 if name == 'velocity' else ~(data['inv_inertia'] != 0).any(axis=(2, 3))
        unchanged = fixed | (expected.no_response | ~expected.active.any(axis=1))[:, None]
        exact = unchanged[..., None] & np.isfinite(getattr(expected, name))
        np.testing.assert_array_equal(getattr(result, name)[exact].view(np.uint32),
                                      getattr(expected, name)[exact].view(np.uint32))
    for name in ('effective_mass', 'impulse'):
        masked = expected.no_response[:, None] | ~expected.active
        np.testing.assert_array_equal(getattr(result, name)[masked], getattr(expected, name)[masked])


@pytest.fixture(scope='module')
def mixed(execute):
    data = _mixed()
    return data, execute(data, padding=True)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('hinge', [False, True])
def test_directed(mixed, case, hinge):
    data, result = mixed
    for side in (0, 1):
        index = CASES.index(case) * 4 + side * 2 + int(hinge)
        scalar = _reference(**{name: value[index].astype(np.float64) for name, value in data.items()})
        for actual, want in zip(result, scalar, strict=True):
            if actual.dtype == bool:
                np.testing.assert_array_equal(actual[index], want)
            else:
                assert np.all(abs(actual[index] - want) <= 16 * np.finfo(np.float32).eps * (abs(want) + 1))


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 2048])
def test_oblique(execute, count):
    execute(_oblique(count), padding=count < 128)


@pytest.mark.simulator
def test_level1_broadcast():
    from neuron_sim.constraint.maximal.maximal_joint_limit import kernel as joint
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs(np.float32, True, 7)
    data.update(hinge=True, reference=0., limits=[.5, 1.], valid=True, impulse=0.)
    with simulator_only():
        result = joint.run(**data)
    np.testing.assert_array_equal(result.active, [[True, False]] * 7)
    # The simulator returns float32(1/3) exactly. On a NeuronCore the reciprocal of the unit response 3 returns
    # 0.33333331, one float32 ulp (2.98e-8) below it, in all 7 environments (measured on trn2, 2026-12-28).
    np.testing.assert_array_max_ulp(result.impulse[:, 0], np.full(7, np.float32(1 / 3)), maxulp=1)
