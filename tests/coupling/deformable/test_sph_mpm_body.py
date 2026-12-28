"""Compare all logical exits after real physical launches.

Closed-form loads and independent full-grid checks for the joint step.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_mpm_body.reference import run as reference
from neuron_sim.coupling.deformable.sph_mpm_body.reference import run
from tests.support import compiled as compile_support

CASES = ('sph', 'mpm', 'opposite', 'offset', 'fixed', 'outside', 'exchange', 'switch', 'two_steps', 'tail',
         'rebuild', 'empty', 'subnormal')
BODY = ('velocity', 'omega', 'xpos', 'xquat')
PARTICLES = ('sph_vel', 'sph_pos', 'mpm_vel', 'mpm_pos')
GRID = (3, 3, 3)
KERNEL = 315 / (64 * np.pi)
REFERENCE_BODY = ('xpos', 'xquat', 'velocity', 'omega')
REFERENCE_PARTICLES = ('sph_pos', 'sph_vel', 'mpm_pos', 'mpm_vel')


def _scene(case):
    count = {'tail': 129, 'switch': 7}.get(case, 1)

    def batch(value, dtype=np.float32):
        return np.repeat(np.asarray(value, dtype)[None], count, axis=0)

    data = dict(sph_pos=batch([[.625, .5, .5], [1.125, .625, .5]]), sph_mass=batch([1, .75]),
                sph_vel=batch([[.875, .25, .125], [.375, -.125, .25]]), sph_valid=batch([True, True], bool),
                mpm_pos=batch([[.5, .5, .5], [.25, .75, .625]]), mpm_mass=batch([1.25, .5]),
                mpm_vel=batch([[-.75, .25, -.25], [-.5, -.125, .25]]), mpm_valid=batch([True, True], bool),
                origin=np.zeros(3, np.float32), spacing=1., grid_shape=GRID, smoothing_length=1.,
                reference_density=1., pressure_coefficient=.125, viscosity=.25, drag=.375,
                dt=np.full(count, .125, np.float32), xpos=batch([[.5, .125, .5]]), xquat=batch([[1, 0, 0, 0]]),
                velocity=batch([[.0625, .125, -.125]]), omega=batch([[.125, -.25, .125]]), body_mass=batch([4]),
                inertia=batch([[[2, .125, 0], [.125, 3, 0], [0, 0, 4]]]), body_id=batch([0], np.int32),
                boundary_local=batch([[0, .375, 0]]), boundary_mass=batch([1]), normal_local=batch([[1, 0, 0]]),
                boundary_valid=batch([True], bool), fixed=case == 'fixed', friction=.125)
    if case == 'sph':
        data['mpm_valid'][:] = False
    elif case == 'mpm':
        data['sph_valid'][:] = False
    elif case == 'outside':
        data['mpm_pos'][:] = -4
    elif case == 'empty':
        data['mpm_valid'][:] = False
        data['sph_valid'][:] = False
    elif case == 'rebuild':
        data['sph_pos'][:, 0, 0] = -.125
        data['sph_pos'][:, 1, 0] = .375
        data['sph_vel'][:, :, 0] = [-3., 3.]
        data['boundary_valid'][:] = False
        data['mpm_valid'][:] = False
    elif case == 'exchange':
        data['boundary_valid'][:] = False
        data['drag'] = 100.
    elif case == 'subnormal':
        # an MPM particle of 2**-61 kg 2**-12 cells past the half-node (.5, .5, .5): node (2, 2, 2), in the stencil of
        # the second SPH particle, gets quadratic weights 0.5 (2**-12)**2 per axis and a subnormal mass of 2**-136 kg
        data['mpm_pos'][:, 1] = .5 + 2.**-12
        data['mpm_mass'][:, 1] = 2.**-61
        data['sph_pos'][:, 1] = 1.125
    elif case in ('offset', 'two_steps'):
        data['xquat'][:] = [.5, .5, .5, .5]
        data['boundary_local'][:] = [.375, 0, 0]
        data['normal_local'][:] = [0, 0, 1]
        data['sph_vel'][:, 1, 0] = 4.5
    elif case in ('tail', 'switch'):
        rows = np.arange(count)
        data['sph_valid'][:, 0] = rows % 3 != 1
        data['mpm_valid'][:, 1] = rows % 4 != 2
        data['sph_vel'][:, 0, 0] = (rows - 40) / 64
        data['velocity'][:, 0, 0] = rows / 512
        data['boundary_valid'][2::5] = False
        data['fixed'] = (rows % 6 == 2)[:, None]
        data['sph_pos'][::3] = data['sph_pos'][::3, ::-1].copy()
    return data


@pytest.fixture(scope='module')
def leaf():
    from neuron_sim.coupling.deformable.sph_mpm_body import kernel as joint

    return joint.build(grid_shape=GRID)


@pytest.fixture(scope='module')
def compiled(leaf, tmp_path_factory):
    helper = compile_support.namespace()
    report = leaf.compile()
    size = Path(report['neff']).stat().st_size
    assert size > 0

    def launch(*args):
        folder = tmp_path_factory.mktemp('joint')
        neff, output = helper['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        for index, array in enumerate(output):
            np.testing.assert_array_equal(array, np.load(folder / f'sg00/output_{index}-birsim.npy'), strict=True)
        for name, array in zip(leaf.input_names, args, strict=True):
            np.testing.assert_array_equal(array, np.load(folder / f'sg00/{name}.npy'), strict=True)
        return output

    return launch


def _compare(actual, expected, data):
    assert actual.keys() == expected.keys()
    worst = (0., '')
    for key, target in expected.items():
        values = actual[key]
        if hasattr(target, '_fields'):
            assert target._fields == values._fields
            fields = target._asdict()
        else:
            fields = {'': target}
        for name, wanted in fields.items():
            got = getattr(values, name) if name else values
            label = f'{key}.{name}'
            assert got.shape == wanted.shape and got.dtype == wanted.dtype, label
            if wanted.dtype != np.float32:
                np.testing.assert_array_equal(got, wanted, err_msg=label)
                continue
            assert np.isfinite(got).all() and np.isfinite(wanted).all(), label
            target64 = wanted.astype(np.float64)
            bound = 16 * np.finfo(np.float32).eps * (abs(target64) + 1)
            ratio = abs(got - target64) / bound
            worst = max(worst, (ratio.max(initial=0), label))
    assert worst[0] <= 1, worst
    fixed = np.broadcast_to(data['fixed'], data['body_mass'].shape)
    for name in BODY:
        assert getattr(actual['rigid'], name)[fixed].tobytes() == data[name][fixed].tobytes()
    for name in PARTICLES:
        inactive = ~data[name[:3] + '_valid']
        assert actual[name][inactive].tobytes() == data[name][inactive].tobytes()


def _exercise(leaf, launch, case):
    data = _scene(case)
    for step in range(2 if case in ('switch', 'two_steps', 'rebuild') else 1):
        expected = reference(**data)
        result = leaf.run(data, launch)
        _compare(result, expected, data)
        if case == 'opposite':
            assert result['sph_body_impulse'][0, 0, 0] > 0 > result['mpm_body_impulse'][0, 0, 0]
            assert abs(result['angular_impulse'][0, 0, 2]) > .01
        if case == 'outside':
            for name in ('mpm_pos', 'mpm_vel'):
                assert result[name].tobytes() == data[name].tobytes()
            assert not result['grid_mass'].any()
        if case == 'exchange':
            assert result['exchange'].particle_impulse.any() and not result['body_impulse'].any()
        if case == 'subnormal':
            node = np.ravel_multi_index((2, 2, 2), GRID)
            assert 0 < result['grid_mass'][0, node] <= np.finfo(np.float32).tiny
            np.testing.assert_array_equal(result['grid_velocity'][0, node], 0)
            np.testing.assert_array_equal(result['exchange'].grid_impulse[0, node], 0)
            assert result['exchange'].particle_impulse[0, 1].any()
        if case == 'switch':
            for name in ('sph_valid', 'mpm_valid', 'boundary_valid'):
                data[name] = ~data[name]
        if case == 'rebuild':
            assert result['neighbors'].count.item() == 1 - step
        if case in ('two_steps', 'rebuild'):
            data.update({name: result[name] for name in PARTICLES})
            data.update({name: getattr(result['rigid'], name) for name in BODY})


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(leaf, case):
    from tests.support.kernel_contract_checks import simulator_only

    def simulate(*args):
        with simulator_only():
            return leaf.simulate_batch(*args)

    _exercise(leaf, simulate, case)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(leaf, compiled, case):
    _exercise(leaf, compiled, case)


def _check(actual, expected):
    expected = np.asarray(expected, np.float64)
    assert actual.dtype in (np.float32, np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), (ratio.max(), actual, expected)


def _reference_scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], count, axis=0)

    return dict(sph_pos=batch([[1.5, 1.5, 1.5]]), sph_vel=batch([[-1, 0, 0]]), sph_mass=batch([1]),
                sph_valid=batch([True], bool), mpm_pos=batch([[1.5, 1.5, 1.5]]), mpm_vel=batch([[-1, 0, 0]]),
                mpm_mass=batch([2]), mpm_valid=batch([True], bool), origin=np.zeros(3, dtype), spacing=1,
                grid_shape=(4, 4, 4), smoothing_length=1, reference_density=1, pressure_coefficient=0,
                viscosity=dtype((2 * KERNEL)**2 * np.pi / 45), drag=0, dt=np.full(count, .125, dtype),
                xpos=batch([[1.5, 1, 1.5]]), xquat=batch([[1, 0, 0, 0]]), velocity=batch([[0, 0, 0]]),
                omega=batch([[0, 0, 0]]), body_mass=batch([4]), inertia=batch([np.diag([2, 3, 4])]),
                body_id=batch([0], int), boundary_local=batch([[0, .5, 0]]), boundary_mass=batch([1]),
                normal_local=batch([[1, 0, 0]]), boundary_valid=batch([True], bool))


def _balance(data, result):
    terms = []
    for prefix in ('sph', 'mpm'):
        mass = np.where(data[prefix + '_valid'], data[prefix + '_mass'], 0).astype(float)[..., None]
        terms.extend([mass * data[prefix + '_vel'], -mass * result[prefix + '_vel']])
    mass = data['body_mass'].astype(float)[..., None]
    terms.extend([mass * data['velocity'], -mass * result['rigid'].velocity])
    terms = np.concatenate(terms, axis=1)
    ratio = abs(terms.sum(axis=1)) / (16 * np.finfo(data['xpos'].dtype).eps * (1 + abs(terms).sum(axis=1)))
    assert np.all(ratio <= 1), ratio.max()


def _rigid(data, result, sph, mpm, sph_spin, mpm_spin):
    impulse, angular = sph + mpm, sph_spin + mpm_spin
    dt = float(data['dt'][0])
    for key, expected in [('sph_body_impulse', sph), ('mpm_body_impulse', mpm),
                          ('sph_angular_impulse', sph_spin), ('mpm_angular_impulse', mpm_spin),
                          ('body_impulse', impulse), ('angular_impulse', angular),
                          ('body_force', impulse / dt), ('body_torque', angular / dt)]:
        _check(result[key], expected)
    rigid = result['rigid']
    if data.get('fixed', False):
        for key in REFERENCE_BODY:
            assert getattr(rigid, key).tobytes() == data[key].tobytes()
        return
    quat = data['xquat'][0, 0].astype(float)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    rotation = rotation.reshape(3, 3)
    inertia = data['inertia'][0, 0].astype(float)
    local = rotation.T @ data['omega'][0, 0]
    delta = np.linalg.solve(inertia, rotation.T @ angular - dt * np.cross(local, inertia @ local))
    spin = data['omega'][0, 0] + rotation @ delta
    mujoco.mju_quatIntegrate(quat, rotation.T @ spin, dt)
    velocity = data['velocity'][0, 0] + impulse / data['body_mass'][0, 0]
    _check(rigid.velocity, velocity)
    _check(rigid.xpos, data['xpos'][0, 0] + dt * velocity)
    _check(rigid.omega, spin)
    _check(rigid.xquat, quat)
    _balance(data, result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['sph', 'mpm', 'same', 'opposite', 'cancel', 'fixed', 'empty'])
def test_loads(dtype, case):
    data = _reference_scene(dtype)
    data['fixed'] = case == 'fixed'
    data['sph_valid'][:] = case not in ('mpm', 'empty')
    data['mpm_valid'][:] = case not in ('sph', 'empty')
    if case in ('opposite', 'cancel'):
        data['sph_vel'][0, 0, 0] = 1
    if case == 'cancel':
        data['mpm_vel'][0, 0, 0] = -.125
    result = run(**data)
    sph = data['sph_vel'][0, 0].astype(float) * .125 * data['sph_valid'][0, 0]
    mpm = data['mpm_vel'][0, 0].astype(float) * data['mpm_valid'][0, 0]
    arm = [0, .5, 0]
    _rigid(data, result, sph, mpm, np.cross(arm, sph), np.cross(arm, mpm))
    for prefix, change in [('sph', -sph), ('mpm', -mpm / 2)]:
        if data[prefix + '_valid'][0, 0]:
            speed = data[prefix + '_vel'] + change
            _check(result[prefix + '_vel'], speed)
            _check(result[prefix + '_pos'], data[prefix + '_pos'] + .125 * speed)
        else:
            for field in ('_pos', '_vel'):
                np.testing.assert_array_equal(result[prefix + field], data[prefix + field])
            np.testing.assert_array_equal(result[prefix + '_body_impulse'], 0)
    np.testing.assert_array_equal(result['exchange'].particle_impulse, 0)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): no drag
    share, no plane contact, velocity 0. The reference had given it a subnormal drag share; the kernel had multiplied
    its momentum by a reciprocal that overflows and spread inf and NaN to every particle, the grid and the body. The
    simulator case 'subnormal' checks the device (2026-12-28)."""
    data = _scene('subnormal')
    result = reference(**data)
    node = np.ravel_multi_index((2, 2, 2), GRID)
    assert 0 < result['grid_mass'][0, node] <= np.finfo(np.float32).tiny
    np.testing.assert_array_equal(result['grid_velocity'][0, node], 0)
    np.testing.assert_array_equal(result['exchange'].grid_impulse[0, node], 0)
    assert result['exchange'].particle_impulse[0, 1].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('drag', [1, 64])
def test_interface_only(dtype, drag):
    data = _reference_scene(dtype)
    data['boundary_valid'][:] = False
    data['body_id'][:] = -99
    data['sph_vel'][:] = [2, 1, -1]
    data['drag'] = drag
    result = run(**data)
    impulse = min(drag / 8, 2 / 3) * np.array([-3., -1., 1.])
    _check(result['exchange'].particle_impulse, impulse)
    _check(result['exchange'].grid_impulse.sum(axis=(1, 2)), -impulse)
    _check(result['sph_vel'], data['sph_vel'] + impulse)
    _check(result['mpm_vel'], data['mpm_vel'] - impulse / 2)
    for key in ('body_impulse', 'angular_impulse', 'grid_impulse', 'sph_boundary_impulse'):
        np.testing.assert_array_equal(result[key], 0)
    _balance(data, result)


def _weights(nodes, position):
    delta = abs(nodes - position)
    basis = np.where(delta < .5, .75 - delta**2, .5 * np.maximum(1.5 - delta, 0)**2)
    return basis.prod(axis=1)


def _reference(data, result):
    def field(key):
        return data[key][0, 0].astype(float)

    dt = float(data['dt'][0])
    nodes = np.array(list(np.ndindex(data['grid_shape'])), float)
    weights = _weights(nodes, field('mpm_pos'))
    weights /= weights.sum()
    mass = 2 * weights
    shares = _weights(nodes, field('sph_pos')) * mass
    shares /= shares.sum()
    impulse = data['drag'] * dt * (field('mpm_vel') - field('sph_vel'))
    grid_drag = -shares[:, None] * impulse
    _check(result['grid_mass'], mass)
    _check(result['grid_momentum'], mass[:, None] * field('mpm_vel'))
    _check(result['exchange'].grid_impulse[:, :, 0], grid_drag)
    _check(result['exchange'].particle_impulse, impulse)
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, field('xquat'))
    arm = rot.reshape(3, 3) @ field('boundary_local')
    axis = rot.reshape(3, 3) @ field('normal_local')
    axis /= np.linalg.norm(axis)
    point = field('xpos') + arm
    _check(result['boundary_pos'], point)
    delta = field('sph_pos') - point
    radius = np.linalg.norm(delta)
    rho = KERNEL * (1 + (1 - radius**2)**3)
    pressure = data['pressure_coefficient'] * (rho - 1)
    speed = field('sph_vel') + impulse
    slip = speed - field('velocity') - np.cross(field('omega'), arm)
    sph = (float(data['viscosity']) * 45 / np.pi * (1 - radius) * slip
           - 12 * pressure * KERNEL * (1 - radius**2)**2 * delta) * dt / rho**2
    _check(result['density'], rho)
    _check(result['pressure'], pressure)
    _check(result['sph_boundary_impulse'], -sph)
    _check(result['sph_vel'], speed - sph)
    _check(result['sph_pos'], field('sph_pos') + dt * (speed - sph))
    contact = np.zeros_like(nodes)
    for node in np.flatnonzero(mass):
        if (nodes[node] - point) @ axis > 0:
            continue
        wall = field('velocity') + np.cross(field('omega'), nodes[node] - field('xpos'))
        relative = mass[node] * (field('mpm_vel') - wall) + grid_drag[node]
        push = max(0, -relative @ axis)
        tangent = relative - (relative @ axis) * axis
        contact[node] = push * axis
        if np.linalg.norm(tangent):
            contact[node] -= tangent * min(1, data['friction'] * push / np.linalg.norm(tangent))
    _check(result['grid_impulse'], contact)
    mpm = -contact.sum(axis=0)
    spin = -np.cross(nodes - field('xpos'), contact).sum(axis=0)
    speed = field('mpm_vel') - (impulse + mpm) / 2
    _check(result['mpm_vel'], speed)
    _check(result['mpm_pos'], field('mpm_pos') + dt * speed)
    _rigid(data, result, sph, mpm, np.cross(arm, sph), spin)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotating_two_steps(dtype):
    data = _reference_scene(dtype)
    data.update(drag=.5, friction=.25, pressure_coefficient=.25)
    data['xquat'][:] = [.5, .5, .5, .5]
    data['boundary_local'][:] = [.5, 0, 0]
    data['normal_local'][:] = [0, 0, 1]
    data['velocity'][:] = [.125, -.125, .25]
    data['omega'][:] = [.25, -.125, .375]
    data['sph_vel'][:] = [.25, .5, -.5]
    data['mpm_vel'][:] = [-1, -.25, .5]
    data['sph_pos'][:] = [1.625, 1.5, 1.5]
    for _ in range(2):
        saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
        result = run(**data)
        for key, value in saved.items():
            np.testing.assert_array_equal(data[key], value)
        _reference(data, result)
        data.update({key: result[key] for key in REFERENCE_PARTICLES})
        data.update({key: getattr(result['rigid'], key) for key in REFERENCE_BODY})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rebuild_pairs(dtype):
    data = _reference_scene(dtype)
    data['mpm_valid'][:] = False
    data['boundary_valid'][:] = False
    data.update(sph_pos=np.array([[[1, 1, 1], [1.5, 1, 1]]], dtype), sph_mass=np.ones((1, 2), dtype),
                sph_valid=np.ones((1, 2), bool), sph_vel=np.array([[[-3, 0, 0], [3, 0, 0]]], dtype),
                pressure_coefficient=1, viscosity=0)
    result = run(**data)
    rho = KERNEL * (1 + .75**3)
    force = 6 * KERNEL * .75**2 * (rho - 1) / rho**2
    np.testing.assert_array_equal(result['neighbors'].pair, [[[0, 1]]])
    _check(result['density'], rho)
    _check(result['sph_internal_force'], [[-force, 0, 0], [force, 0, 0]])
    _check(result['sph_vel'], data['sph_vel'] + np.array([[-force, 0, 0], [force, 0, 0]]) / 8)
    _balance(data, result)
    data.update(sph_pos=result['sph_pos'], sph_vel=result['sph_vel'])
    second = run(**data)
    np.testing.assert_array_equal(second['neighbors'].count, 0)
    np.testing.assert_array_equal(second['sph_vel'], result['sph_vel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    data = _reference_scene(dtype, 129)
    rows = np.arange(129)
    data['sph_valid'][:, 0] = rows % 3 != 1
    data['mpm_valid'][:, 0] = rows % 4 != 2
    data['sph_vel'][:, 0, 0] = (rows - 57) / 32
    data['dt'][:] = (rows + 16) / 1024
    data['velocity'][:, 0, 0] = rows / 256
    result = run(**data)
    wall = rows / 256
    sph = ((rows - 57) / 32 - wall) * data['dt'] * (rows % 3 != 1)
    mpm = (-1 - wall) * (rows % 4 != 2)
    _check(result['sph_body_impulse'][:, 0, 0], sph)
    _check(result['mpm_body_impulse'][:, 0, 0], mpm)
    _check(result['body_torque'][:, 0, 2], -.5 * (sph + mpm) / data['dt'])
    _check(result['rigid'].velocity[:, 0, 0], wall + (sph + mpm) / 4)
    _balance(data, result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_support(dtype):
    data = _reference_scene(dtype)
    data['mpm_pos'][:] = -5
    data['drag'] = 10
    result = run(**data)
    for key in ('grid_mass', 'grid_impulse', 'mpm_body_impulse'):
        np.testing.assert_array_equal(result[key], 0)
    for key in ('mpm_pos', 'mpm_vel'):
        np.testing.assert_array_equal(result[key], data[key])
    np.testing.assert_array_equal(result['exchange'].particle_impulse, 0)
    _balance(data, result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_distinct_owners(dtype):
    data = _reference_scene(dtype)
    for key in (*REFERENCE_BODY, 'body_mass', 'inertia', 'boundary_local', 'boundary_mass', 'normal_local',
                'boundary_valid', 'body_id'):
        data[key] = np.repeat(data[key], 2, axis=1)
    data['body_id'][:] = [1, 0]
    data['boundary_mass'][:] = [1, 0]
    data['plane_enabled'] = [False, True]
    data['xpos'][0, 0, 1] = 2
    data['boundary_local'][0, 1, 1] = -.5
    result = run(**data)
    _check(result['body_impulse'], [[-1, 0, 0], [-.125, 0, 0]])
    _check(result['angular_impulse'], [[0, 0, -.5], [0, 0, .0625]])
    _check(result['rigid'].omega, [[0, 0, -.125], [0, 0, .015625]])
    _balance(data, result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_clipped_shared_nodes(dtype):
    data = _reference_scene(dtype)
    for key in ('sph_pos', 'sph_vel', 'sph_mass', 'sph_valid'):
        data[key] = data[key][:, :0]
    data.update(mpm_pos=np.array([[[0, 0, 0], [.5, .5, .5]]], dtype),
                mpm_vel=np.array([[[-1, 2, 0], [-2, 0, 1]]], dtype), mpm_valid=np.ones((1, 2), bool),
                mpm_mass=np.array([[1, 3]], dtype))
    result = run(**data)
    nodes = np.array(list(np.ndindex(4, 4, 4)), float)
    weights = np.array([_weights(nodes, pos) for pos in data['mpm_pos'][0]])
    weights /= weights.sum(axis=1, keepdims=True)
    amounts = weights.T * [1, 3]
    mass = amounts.sum(axis=1)
    momentum = amounts @ data['mpm_vel'][0]
    reaction = momentum.copy()
    reaction[:, 1:] = 0
    speeds = np.zeros_like(momentum)
    used = mass > 0
    speeds[used] = (momentum - reaction)[used] / mass[used, None]
    _check(result['grid_mass'], mass)
    _check(result['grid_velocity'], speeds)
    _check(result['mpm_vel'], weights @ speeds)
    _check(result['mpm_pos'], data['mpm_pos'] + (weights @ speeds) / 8)
    _check(result['mpm_body_impulse'], reaction.sum(axis=0))
    _check(result['mpm_angular_impulse'], np.cross(nodes - data['xpos'][0], reaction).sum(axis=0))
    _balance(data, result)
