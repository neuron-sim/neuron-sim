"""Independent full-grid PIC sums, point impulses and body-frame Euler reference.

The kernel cases check the full fused-coupling write set and independent conservation for both NKI levels.
The compiled cases compile each physical batch and compare the trn2 compiler simulation to the reference coupling.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling.reference import run


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    assert np.all(error <= bound), (actual, expected, np.max(error / bound))


def _scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array(values, dtype=kind)[None], count, axis=0)

    points = batch([[1, 1, 1], [2, 1, 1], [1, 1, 2], [0, 1, 1], [3, 3, 3]])
    return dict(position=batch([[1, 1, 1], [1.25, 1, 1]]), mass=batch([2, 0.5]),
                velocity=batch([[2, -2, 1], [1, -1, -1]]), valid=batch([True, True], bool),
                origin=np.full(3, -1, dtype=dtype), spacing=dtype(1), grid_shape=(5, 5, 5),
                dt=np.full(count, 0.125, dtype=dtype), xpos=batch([[0.5, 0, 1.5], [1, 0, 0]]),
                xquat=batch([[0.5, 0.5, 0.5, 0.5], [1, 0, 0, 0]]), body_mass=batch([4, 8]),
                inertia=batch([np.diag([2, 4, 8]), np.eye(3)]), fixed=batch([False, True], bool),
                body_velocity=batch([[0.25, 0.5, 0], [0, 0, 0]]), omega=batch([[0.5, 0.25, 1], [0, 0, 0]]),
                node_index=batch([62, 87, 63, 37, 124], np.int32), body_id=batch([0, 0, 1, 1, 0], np.int32),
                point=points, normal=batch([[0, 2, 0]] * 5), friction=batch([0.25, 2, 0, 0.5, 1]),
                distance=batch([0.125] * 5), enabled=batch([True] * 5, bool))


def _hat(delta):
    distance = abs(delta)
    if distance < 0.5:
        return 0.75 - distance**2
    return 0.5 * max(1.5 - distance, 0)**2


def _reference(scene, env):
    data = {key: value[env].astype(float) if value.dtype.kind == 'f' else value[env]
            for key, value in scene.items() if key not in ('origin', 'spacing', 'grid_shape')}
    shape = scene['grid_shape']
    nodes = [scene['origin'] + np.array(coord) * scene['spacing'] for coord in np.ndindex(shape)]
    weights = np.zeros((len(data['mass']), len(nodes)))
    grid_mass = np.zeros(len(nodes))
    momentum = np.zeros((len(nodes), 3))
    for particle, position in enumerate(data['position']):
        if not data['valid'][particle] or data['mass'][particle] <= 0:
            continue
        for node, location in enumerate(nodes):
            weight = math.prod(_hat(delta) for delta in (position - location) / scene['spacing'])
            weights[particle, node] = weight
            amount = weight * data['mass'][particle]
            grid_mass[node] += amount
            momentum[node] += amount * data['velocity'][particle]
    free = np.zeros_like(momentum)
    for node, amount in enumerate(grid_mass):
        if amount:
            free[node] = momentum[node] / amount
    grid = free.copy()
    impulse = np.zeros_like(grid)
    wall = np.zeros_like(data['point'])
    linear = np.zeros_like(data['xpos'])
    angular = np.zeros_like(linear)
    for slot, node in enumerate(data['node_index']):
        if not data['enabled'][slot]:
            continue
        body = data['body_id'][slot]
        point = data['point'][slot]
        arm = point - data['xpos'][body]
        wall[slot] = data['body_velocity'][body] + np.cross(data['omega'][body], arm)
        axis = data['normal'][slot] / math.hypot(*data['normal'][slot])
        if not grid_mass[node] or (nodes[node] - point) @ axis > data['distance'][slot]:
            continue
        relative = momentum[node] - grid_mass[node] * wall[slot]
        compression = -relative @ axis
        if compression <= 0:
            continue
        tangent = relative + compression * axis
        drag = min(math.hypot(*tangent), data['friction'][slot] * compression)
        impulse[node] = compression * axis
        if drag:
            impulse[node] -= drag * tangent / math.hypot(*tangent)
        grid[node] += impulse[node] / grid_mass[node]
        linear[body] -= impulse[node]
        angular[body] += np.cross(impulse[node], arm)
    speed, spin = data['body_velocity'], data['omega']
    center, quat, dt = data['xpos'], data['xquat'], data['dt']
    for body, mass in enumerate(data['body_mass']):
        if data['fixed'][body] or mass == 0:
            continue
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quat[body])
        rotation = matrix.reshape(3, 3)
        local = rotation.T @ spin[body]
        inertia = data['inertia'][body]
        change = rotation.T @ angular[body] - dt * np.cross(local, inertia @ local)
        local += np.linalg.solve(inertia, change)
        spin[body] = rotation @ local
        speed[body] += linear[body] / mass
        center[body] += dt * speed[body]
        mujoco.mju_quatIntegrate(quat[body], local, dt)
    recovered = weights @ grid
    return dict(grid_mass=grid_mass, grid_momentum=momentum, free_velocity=free, wall_velocity=wall,
                grid_velocity=grid, grid_impulse=impulse, body_impulse=linear, angular_impulse=angular,
                velocity=speed, omega=spin, xpos=center, xquat=quat, particle_velocity=recovered,
                particle_position=data['position'] + dt * recovered)


def _compare(scene):
    before = {name: value.copy() for name, value in scene.items() if isinstance(value, np.ndarray)}
    result = run(**scene)
    for name, value in before.items():
        np.testing.assert_array_equal(scene[name], value)
    for env in range(len(scene['mass'])):
        for field, expected in _reference(scene, env).items():
            owner = result if field in result._fields else result.rigid
            _check(getattr(owner, field)[env], expected, scene['mass'].dtype)
    fixed = scene['fixed'] | (scene['body_mass'] == 0)
    for field in ('xpos', 'xquat', 'velocity', 'omega'):
        source = 'body_velocity' if field == 'velocity' else field
        np.testing.assert_array_equal(getattr(result.rigid, field)[fixed], scene[source][fixed])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_support_and_tail(dtype, count):
    scene = _scene(dtype, count)
    scene['mass'][:, 0] += np.arange(count) / 128
    scene['dt'][1::2] *= 2
    scene['body_id'][1::3] = [1, 0, 1, 0, 1]
    scene['fixed'][2::3, 0] = True
    scene['enabled'][3::4, 1] = False
    result = _compare(scene)
    assert np.all(result.body_impulse[:, 1, 1] < 0)
    assert np.all(result.angular_impulse[:, 1, 0] > 0)
    np.testing.assert_array_equal(result.grid_impulse[:, 124], 0)
    np.testing.assert_array_equal(result.grid_velocity[:, 124], 0)
    particle_change = np.sum(scene['mass'][..., None] * (result.particle_velocity - scene['velocity']), axis=1)
    _check(particle_change, -result.body_impulse.sum(axis=1), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['translation', 'rotation', 'offset', 'separating', 'distant', 'disabled', 'zero'])
def test_point_response(dtype, mode):
    scene = _scene(dtype)
    scene['enabled'][:, 1:] = False
    if mode == 'translation':
        scene['omega'].fill(0)
    elif mode == 'rotation':
        scene['body_velocity'].fill(0)
    elif mode == 'offset':
        scene['point'][0, 0] += [0.25, 0.5, -0.25]
        scene['normal'][0, 0] = [-1, 2, 1]
    elif mode == 'separating':
        scene['velocity'][:, :, 1] = 4
    elif mode == 'distant':
        scene['point'][0, 0, 1] = 0.75
    elif mode == 'disabled':
        scene['enabled'].fill(False)
        scene['node_index'].fill(-1)
        scene['body_id'].fill(-1)
        scene['normal'].fill(0)
    else:
        scene['mass'][0, 0] = 0
        scene['valid'][0, 1] = False
    result = _compare(scene)
    if mode in ('separating', 'distant', 'disabled', 'zero'):
        np.testing.assert_array_equal(result.grid_velocity, result.free_velocity)
        np.testing.assert_array_equal(result.body_impulse, 0)
        np.testing.assert_array_equal(result.angular_impulse, 0)
    else:
        assert result.body_impulse[0, 0, 1] < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_isolated_momentum(dtype):
    scene = _scene(dtype)
    scene['mass'][0, 1] = 0
    scene['enabled'][:, 1:] = False
    scene['omega'].fill(0)
    scene['inertia'][0, 0] = np.eye(3) * 4
    result = _compare(scene)
    rigid = result.rigid
    particle = scene['mass'][0, 0] * (result.particle_velocity[0, 0] - scene['velocity'][0, 0])
    body = scene['body_mass'][0, 0] * (rigid.velocity[0, 0] - scene['body_velocity'][0, 0])
    assert particle[1] > 0
    _check(body, -particle, dtype)
    orbital = np.cross(scene['position'][0, 0], particle) + np.cross(scene['xpos'][0, 0], body)
    _check(4 * rigid.omega[0, 0], -orbital, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_steps_cross_cell(dtype):
    scene = _scene(dtype)
    scene['valid'][0, 1] = False
    scene['position'][0, 0, 0] = 1.25
    scene['velocity'][0, 0] = [2, -1, 0]
    scene['dt'].fill(0.5)
    scene['body_velocity'].fill(0)
    scene['omega'].fill(0)
    scene['friction'].fill(0)
    scene['enabled'][:, 1:] = False
    first = _compare(scene)
    assert first.particle_position[0, 0, 0] == 2.25
    scene.update(position=first.particle_position, velocity=first.particle_velocity, xpos=first.rigid.xpos,
                 xquat=first.rigid.xquat, body_velocity=first.rigid.velocity, omega=first.rigid.omega)
    scene['node_index'][0, 0] = 87
    scene['point'][0, 0, 0] = 2
    second = _compare(scene)
    assert second.grid_mass[0, 87] > first.grid_mass[0, 87]
    assert second.wall_velocity[0, 0, 1] < 0
    assert first.grid_impulse[0, 62, 1] > 0 and second.grid_impulse[0, 87, 1] > 0
    np.testing.assert_array_equal(second.grid_impulse[0, 62], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_unique_owner(dtype):
    scene = _scene(dtype)
    scene['node_index'][0, 2] = 62
    with pytest.raises(ValueError, match='duplicate'):
        run(**scene)
    scene['enabled'][0, 2] = False
    _compare(scene)


def _subnormal(scene):
    """Make the second particle 2**-61 kg, 2**-12 cells short of the half-node (1.5, 1.5, 1.5) on every axis: node
    (0, 0, 0) gets quadratic weights 0.5 (2**-12)**2 per axis and a subnormal mass of 2**-136 kg."""
    scene['position'][:, 1] = .5 - 2.**-12
    scene['mass'][:, 1] = 2.**-61


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``), as in the
    quadratic transfer the kernel takes its free velocity from: velocity 0. The reference had divided its momentum
    by the mass; the simulator case 'subnormal' checks the device against it (2026-12-28)."""
    scene = _scene(np.float32, 7)
    _subnormal(scene)
    result = run(**scene)
    assert np.all((result.grid_mass[:, 0] > 0) & (result.grid_mass[:, 0] <= np.finfo(np.float32).tiny))
    np.testing.assert_array_equal(result.free_velocity[:, 0], 0)
    np.testing.assert_array_equal(result.grid_velocity[:, 0], 0)


CASES = ('shared', 'remap', 'tail', 'disabled', 'isolated', 'cross_cell', 'separating', 'subnormal')


def check(name, actual, expected):
    assert actual.dtype == expected.dtype == np.float32
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / ((1 + np.abs(expected.astype(np.float64))) * (16 * np.finfo(np.float32).eps))
    env = int(np.unravel_index(error.argmax(), error.shape)[0])
    assert np.all(ratio <= 1), (name, env, ratio.max())


def _frame(kernel, launch, scene, perturb=False):
    reference = run(**scene)
    expected = reference._asdict()
    rigid = expected.pop('rigid')._asdict()
    rigid['body_velocity'] = rigid.pop('velocity')
    expected.update(rigid)
    assert set(expected) == set(kernel.writes)
    count = len(scene['mass'])
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **scene))):
        size = min(128, count - batch * 128)
        outputs = launch(kernel, args)
        if perturb and size < 128:
            altered = dict(zip(kernel.reads, (value.copy() for value in args), strict=True))
            altered['mass'][size:] *= 3
            altered['body_id'][size:] = 1 - altered['body_id'][size:]
            altered['omega'][size:] += 0.75
            altered['velocity'][size:] *= -2
            repeated = launch(kernel, tuple(altered.values()))
            for before, after in zip(outputs, repeated, strict=True):
                assert before[:size].tobytes() == after[:size].tobytes()
            assert not np.array_equal(outputs[0][size:], repeated[0][size:])
        for name, result in zip(kernel.writes, outputs, strict=True):
            chunks[name].append(result[:size].reshape(size, *expected[name].shape[1:]))
    actual = {name: np.concatenate(parts) for name, parts in chunks.items()}
    for name, value in actual.items():
        check(name, value, expected[name])
    fixed = scene['fixed'] | (scene['body_mass'] == 0)
    for name in ('body_velocity', 'omega', 'xpos', 'xquat', 'inv_mass', 'inv_inertia'):
        assert actual[name][fixed].tobytes() == expected[name][fixed].tobytes()
    empty = reference.grid_mass == 0
    for name in ('grid_velocity', 'free_velocity', 'grid_impulse'):
        np.testing.assert_array_equal(actual[name][empty], 0)
    unchanged = np.all(reference.grid_impulse == 0, axis=-1)
    np.testing.assert_array_equal(actual['grid_velocity'][unchanged], actual['free_velocity'][unchanged])
    np.testing.assert_array_equal(actual['wall_velocity'][~scene['enabled']], 0)
    np.testing.assert_array_equal(actual['particle_position'][~scene['valid']], scene['position'][~scene['valid']])
    check('balance', actual['body_impulse'].sum(axis=1), -actual['grid_impulse'].sum(axis=1))
    return SimpleNamespace(**actual)


def exercise(kernel, launch, case):
    count = {'remap': 7, 'tail': 129}.get(case, 1)
    scene = _scene(np.float32, count)
    if case in ('remap', 'tail'):
        scene['mass'][:, 0] += np.arange(count) / 128
        scene['dt'][1::2] *= 2
        scene['fixed'][1::3, 1] = False
        scene['body_mass'][2::3, 0] = 0
        scene['body_id'][::3] = [1, 0, 1, 0, 1]
        scene['node_index'][1::3, :2] = [87, 62]
        scene['xquat'][1::2, 0] = [1, 0, 0, 0]
        scene['xpos'][::2, 0, 0] += 0.25
        scene['enabled'][2::3, 1] = False
        scene['velocity'][-1, 1] = [-1, -3, 2]
        scene['body_id'][-1] = [1, 1, 0, 0, 1]
        scene['fixed'][-1, 1] = False
        scene['xquat'][-1, 1] = [0, 1, 0, 0]
    elif case == 'disabled':
        scene['enabled'].fill(False)
        scene['body_id'].fill(-1)
        scene['node_index'].fill(2**31 - 1)
        scene['normal'].fill(0)
        scene['point'].fill(np.nan)
    elif case == 'separating':
        scene['velocity'][:, :, 1] = 4
        scene['mass'][:, 1] = 0
    elif case == 'subnormal':
        _subnormal(scene)
    elif case in ('isolated', 'cross_cell'):
        scene['valid'][:, 1] = False
        scene['enabled'][:, 1:] = False
        scene['omega'].fill(0)
        scene['inertia'][0, 0] = np.eye(3) * 4
        if case == 'cross_cell':
            scene['position'][0, 0, 0] = 1.25
            scene['velocity'][0, 0] = [2, -1, 0]
            scene['dt'].fill(0.5)
            scene['body_velocity'].fill(0)
            scene['friction'].fill(0)
    result = _frame(kernel, launch, scene, perturb=case == 'tail')
    if case == 'shared':
        assert (result.grid_impulse[0, [62, 87], 1] > 0).all()
        assert (result.body_impulse[0, :, 1] < 0).all()
        assert result.grid_mass[0, 124] == 0
        assert result.angular_impulse[0, 1, 0] > 0
        change = (scene['mass'][..., None] * (result.particle_velocity - scene['velocity'])).sum(axis=1)
        check('particle_change', change, -result.body_impulse.sum(axis=1))
    elif case == 'subnormal':
        assert 0 < result.grid_mass[0, 0] <= np.finfo(np.float32).tiny
        np.testing.assert_array_equal(result.free_velocity[0, 0], 0)
    elif case in ('disabled', 'separating'):
        for name in ('grid_impulse', 'body_impulse', 'angular_impulse'):
            np.testing.assert_array_equal(getattr(result, name), 0)
    elif case == 'isolated':
        particle = scene['mass'][:, :1] * (result.particle_velocity[:, 0] - scene['velocity'][:, 0])
        body = scene['body_mass'][:, :1] * (result.body_velocity[:, 0] - scene['body_velocity'][:, 0])
        assert particle[0, 1] > 0
        check('linear_commit', body, -particle)
        orbital = np.cross(scene['position'][:, 0], particle) + np.cross(scene['xpos'][:, 0], body)
        check('angular_commit', 4 * result.omega[:, 0], -orbital)
    elif case == 'cross_cell':
        scene.update(position=result.particle_position, velocity=result.particle_velocity, xpos=result.xpos,
                     xquat=result.xquat, body_velocity=result.body_velocity, omega=result.omega)
        scene['node_index'][0, 0] = 87
        scene['point'][0, 0, 0] = 2
        second = _frame(kernel, launch, scene)
        assert second.grid_mass[0, 87] > result.grid_mass[0, 87]
        assert second.wall_velocity[0, 0, 1] < 0
        assert result.grid_impulse[0, 62, 1] > 0 and second.grid_impulse[0, 87, 1] > 0
        np.testing.assert_array_equal(second.grid_impulse[0, 62], 0)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling import kernel as coupling

    MODEL = coupling.Grid(2, (-1.,) * 3, 1., (5, 5, 5), 2, 5)
    return coupling.build(MODEL)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(kernel, case):
    def launch(plan, args):
        return plan.simulate_batch(*args)

    exercise(kernel, launch, case)


@pytest.mark.simulator
@pytest.mark.parametrize('name,value,error', [('body_id', 2, IndexError), ('node_index', -1, IndexError),
                                             ('node_index', 87, ValueError)])
def test_invalid_mapping(kernel, name, value, error):
    scene = _scene(np.float32)
    scene[name][0, 0] = value
    with pytest.raises(error):
        run(**scene)
    with pytest.raises(error):
        next(kernel.batches(SimpleNamespace(nenv=1, **scene)))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(kernel, case, tmp_path_factory, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def launch(plan, args):
        folder = tmp_path_factory.mktemp('coupling')
        path, result = compile_trn2(plan.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(path).stat().st_size
        assert size > 0
        return result

    exercise(kernel, launch, case)
