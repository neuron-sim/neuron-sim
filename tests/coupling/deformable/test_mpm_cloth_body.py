"""Compare every public leaf against the reference on both execution paths.

Independent dense-grid and rigid-body balances for a joint substep.
"""

from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_cloth_body import reference as numpy_ref
from neuron_sim.coupling.deformable.mpm_cloth_body.reference import run


def _inputs(case, count):
    def batch(values):
        return np.repeat(np.array([values], np.float32), count, axis=0)

    data = dict(
        position=batch([[1, 1, 1], [1.25, .875, 1.125]]), mass=batch([2, 1]),
        velocity=batch([[0, 0, 1.5], [1, -.5, -.25]]), valid=np.ones((count, 2), bool),
        origin=np.zeros(3, np.float32), spacing=np.float32(1), grid_shape=(4, 4, 4),
        cloth_position=batch([[0, 0, 1], [2, 0, 1], [1, 2, 1], [2, 2, 1.5]]),
        cloth_velocity=batch([[0, 0, 0], [.125, 0, 0], [0, .125, 0], [0, 0, -.25]]),
        cloth_mass=batch([1, 1, 2, 1]), fixed=np.zeros((count, 4), bool),
        face=np.array([[0, 1, 2], [1, 3, 2]]), sample_face=np.array([0, 1]),
        barycentric=np.array([[.25, .25, .5], [.25, .25, .5]], np.float32),
        friction=batch([.25, .5]), normal_limit=batch([4, .125]), dt=batch(.125),
        xpos=batch([[1, 1, 1.5], [1.5, 1, 1]]), xquat=batch([[.5, .5, .5, .5], [1, 0, 0, 0]]),
        body_velocity=batch([[.25, 0, 0], [0, .25, 0]]), omega=batch([[.25, 0, .5], [0, 0, -.25]]),
        body_mass=batch([2, 3]), inertia=np.array([[1, .125, 0], [.125, 2, 0], [0, 0, 2.5]], np.float32),
        body_fixed=np.zeros((count, 2), bool), bindings=np.array([[0, 1, 2, 0], [2, 1, 3, 0], [1, 3, 2, 1]]),
        weights=batch([[.25, .5, .25], [.5, .25, .25], [.125, .375, .5]]),
        local_offset=batch([[.25, 0, 0], [0, .5, 0], [-.25, 0, .5]]),
        stiffness=batch([2, 1, 3]), damping=batch([1, .5, .25]), active=np.ones((count, 3), bool),
    )
    ramp = np.linspace(0, .5, count, dtype=np.float32)
    data['velocity'][:, 0, 2] += ramp
    data['mass'][:, 1] += ramp
    data['cloth_mass'][:, 2] += ramp
    data['cloth_position'][:, 3, 2] += ramp
    data['local_offset'][:, 0, 1] += ramp
    data['dt'] += ramp / 8
    data['active'][1::3, 1] = False
    data['body_fixed'][2::4, 0] = True
    data['fixed'][3::5, 2] = True
    if case == 'pic':
        data['valid'][:, 1] = False
        data['cloth_velocity'].fill(0)
        data['active'].fill(False)
        data['normal_limit'][:, 1] = 0
    elif case == 'massless':
        data['mass'].fill(0)
    elif case == 'fixed':
        data['fixed'][:, 1] = True
        data['cloth_mass'][:, 1] = 0
        data['body_fixed'].fill(True)
    elif case == 'partial':
        data['spacing'] = np.array([1, .5, 2], np.float32)
        data['origin'][0] = 1
        data['velocity'][:, :, 2] *= -1
    elif case == 'degenerate':
        data['cloth_position'][:, 2] = data['cloth_position'][:, 0]
        data['active'][:, 1] = False
        data['bindings'][1] = -1
        data['weights'][:, 1] = np.nan
    elif case == 'empty':
        data['grid_shape'] = (0, 3, 3)
    elif case == 'limited':
        data['normal_limit'][:] = [.0625, .03125]
        data['friction'][:, 0] = 0
    elif case == 'subnormal':
        # a particle of 2**-61 kg 2**-12 cells past a half-node on every axis gives node (2, 2, 2), in the stencil of
        # the first sample at (1, 1, 1), quadratic weights 0.5 (2**-12)**2 per axis and a subnormal mass; particles
        # of 1 kg at the other corners of {0.5, 2}**3 hold every other node of that stencil (a node held only by
        # the light particle is a well-defined but ill-conditioned inverse mass for the sample)
        corners = np.array([corner for corner in np.ndindex(2, 2, 2) if corner != (1, 1, 1)])
        points = np.concatenate([[[.5 + 2.**-12] * 3], np.where(corners, 2., .5)]).astype(np.float32)
        data['position'] = np.repeat(points[None], count, axis=0)
        data['mass'] = np.repeat(np.array([[2.**-61] + [1] * 7], np.float32), count, axis=0)
        data['velocity'] = np.repeat(np.linspace(-1, 1, 24, dtype=np.float32).reshape(1, 8, 3), count, axis=0)
        data['valid'] = np.ones((count, 8), bool)
    return data


def _leaves(result, prefix=''):
    for name, value in result._asdict().items():
        if isinstance(value, tuple):
            yield from _leaves(value, prefix + name + '.')
        else:
            yield prefix + name, value


def _compare(actual, reference, data):
    from neuron_sim.coupling.deformable.mpm_cloth_body import kernel

    expected = dict(_leaves(reference))
    received = dict(_leaves(actual))
    assert received.keys() == expected.keys() == set(kernel.BINDING.writes)
    ratios = {}
    for name, target in expected.items():
        value = received[name]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all() and np.isfinite(target).all()
        error = abs(value.astype(np.float64) - target)
        scale = abs(target.astype(np.float64))
        if name in ('cloth.total_force', 'cloth.reaction'):
            external = reference.exchange.node_impulse / data['dt'][:, None, None]
            scale = abs(reference.attachment.node_force) + abs(external)
        ratios[name] = np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale)), initial=0)
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(error.argmax(), error.shape))
    masks = {'rigid.': data['body_fixed'] | (data['body_mass'] == 0), 'cloth.': data['fixed'],
             'exchange.grid_': reference.exchange.grid_mass == 0, 'particle_': ~data['valid'] | (data['mass'] <= 0)}
    for prefix, mask in masks.items():
        for name in expected:
            if name.startswith(prefix) and name not in ('cloth.total_force', 'cloth.reaction', 'rigid.inertia'):
                np.testing.assert_array_equal(received[name][mask].view(np.uint32),
                                              expected[name][mask].view(np.uint32))
    for name in ('target_position', 'target_velocity', 'attachment.point_position', 'attachment.point_velocity',
                 'attachment.point_force'):
        np.testing.assert_array_equal(received[name][~data['active']].view(np.uint32), 0)


def _advance(data, result):
    return dict(data, position=result.particle_position, velocity=result.particle_velocity,
                cloth_position=result.cloth.position, cloth_velocity=result.cloth.velocity,
                xpos=result.rigid.xpos, xquat=result.rigid.xquat, body_velocity=result.rigid.velocity,
                omega=result.rigid.omega)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('pic', 1), ('shared', 7), ('massless', 3), ('fixed', 4),
                                        ('partial', 5), ('degenerate', 1), ('empty', 1), ('limited', 2),
                                        ('two_steps', 7), ('tail', 129), ('subnormal', 7)])
def test_joint(level, case, count, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.mpm_cloth_body import kernel
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.chip_probe import resources
    from tests.support.kernel_contract_checks import simulator_only

    launches = []

    def launch(leaf, *args):
        assert 0 < leaf.sbuf_peak <= CAPACITY
        launches.append(leaf.sbuf_peak)
        if level == 'nki':
            return leaf.simulate_batch(*args)
        from tests.support.compiled import compile_trn2
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, output = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= leaf.sbuf_peak
        return output

    def execute(inputs):
        with simulator_only() if level == 'nki' else nullcontext():
            return kernel.run(**inputs, launch=launch)

    data = _inputs(case, count)
    reference = numpy_ref.run(**data)
    actual = execute(data)
    _compare(actual, reference, data)
    if case == 'pic':
        np.testing.assert_allclose(actual.particle_velocity[0, 0], [0, 0, .5], rtol=0,
                                   atol=16 * np.finfo(np.float32).eps)
    elif case == 'fixed':
        assert np.any(actual.body_impulse) and np.any(actual.angular_impulse)
    elif case == 'subnormal':
        grid_mass = actual.exchange.grid_mass
        assert ((grid_mass > 0) & (grid_mass <= np.finfo(np.float32).tiny)).sum() == count
    elif case == 'two_steps':
        advanced = _advance(data, actual)
        second = execute(advanced)
        _compare(second, numpy_ref.run(**advanced), advanced)
        assert np.any(second.exchange.sample_normal != actual.exchange.sample_normal)
        assert np.any(second.target_position != actual.target_position)
    assert len(launches) == (count + 127) // 128 + (case == 'two_steps')


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``, through
    mpm_cloth_exchange): the samples leave it out. The kernel multiplied its momentum by a reciprocal that overflows
    and spread the sample impulses to it through that reciprocal; test_joint's case 'subnormal' checks the device
    (2026-12-28)."""
    result = run(**_inputs('subnormal', 7))
    grid_mass = result.exchange.grid_mass
    subnormal = (grid_mass > 0) & (grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 7
    np.testing.assert_array_equal(result.exchange.grid_velocity[subnormal], 0)
    for _, value in _leaves(result):
        assert np.isfinite(value).all()


def _check(actual, expected, scale=None, precision=None):
    assert actual.shape == np.shape(expected)
    error = abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(precision or actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    assert np.max(error / bound, initial=0) <= 1


def _case(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    return dict(
        position=batch([[2, 2, 2]]), mass=batch([2]), velocity=batch([[0, 0, 1.5]]),
        valid=np.ones((count, 1), bool), origin=np.zeros(3, dtype), spacing=dtype(1), grid_shape=(5, 5, 5),
        cloth_position=batch([[1, 1, 2], [3, 1, 2], [2, 3, 2], [3, 3, 2.5]]),
        cloth_velocity=batch([[0, 0, 0]] * 4), cloth_mass=batch([1, 1, 2, 1]),
        fixed=np.zeros((count, 4), bool), face=np.array([[0, 1, 2], [1, 3, 2]]),
        sample_face=np.array([0]), barycentric=np.array([[.25, .25, .5]], dtype),
        friction=dtype(.25), normal_limit=dtype(4), dt=batch(.125),
        xpos=batch([[2, 2, 2.5], [2.5, 2, 2]]), xquat=batch([[.5, .5, .5, .5], [1, 0, 0, 0]]),
        body_velocity=batch([[.25, 0, 0], [0, .25, 0]]), omega=batch([[.25, 0, .5], [0, 0, -.25]]),
        body_mass=batch([2, 3]), inertia=np.diag(np.array([1, 2, 2.5], dtype)),
        body_fixed=np.zeros((count, 2), bool), bindings=np.array([[0, 1, 2, 0], [2, 1, 3, 0], [1, 3, 2, 1]]),
        weights=np.array([[.25, .5, .25], [.5, .25, .25], [.125, .375, .5]], dtype),
        local_offset=np.array([[.25, 0, 0], [0, .5, 0], [-.25, 0, .5]], dtype),
        stiffness=np.array([2, 1, 3], dtype), damping=np.array([1, .5, .25], dtype),
        active=np.ones((count, 3), bool),
    )


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('speed, impulse', [(1.5, 2), (-1.5, -2), (0, 0)])
def test_single_exchange_once(dtype, speed, impulse):
    data = _case(dtype)
    data['active'][:] = False
    data['velocity'][0, 0, 2] = speed
    result = run(**data)
    expected = np.array([[[0., 0., impulse]]])
    _check(result.exchange.sample_impulse, expected)
    _check(result.exchange.node_impulse, expected * np.array([.25, .25, .5, 0])[:, None])
    _check(result.cloth.velocity, expected * np.array([.25, .25, .25, 0])[:, None])
    recovered = np.array([[[0., 0., speed - impulse / 2]]])
    _check(result.particle_velocity, recovered)
    _check(result.particle_position, data['position'] + .125 * recovered)
    np.testing.assert_array_equal(result.body_impulse, 0)


def _dense_grid(data, result, env, check):
    nodes = np.indices(data['grid_shape']).reshape(3, -1).T

    def basis(points):
        distance = abs((points[:, None] - data['origin']) / data['spacing'] - nodes)
        return np.where(distance < .5, .75 - distance**2, .5 * np.maximum(1.5 - distance, 0)**2).prod(-1)

    active = data['valid'] & (data['mass'] > 0)
    scatter = basis(data['position']) * active[:, None]
    amount = scatter.T * data['mass']
    mass = amount.sum(1)
    momentum = amount @ data['velocity']
    occupied = mass > 0
    grid = result.exchange
    check(grid.grid_mass[env], mass)
    check(grid.grid_momentum[env], momentum)
    shares = np.zeros((len(data['sample_face']), len(data['cloth_mass'])))
    triangles = data['face'][data['sample_face']]
    for row, vertices in enumerate(triangles):
        shares[row, vertices] = data['barycentric'][row]
    points = shares @ data['cloth_position']
    check(grid.sample_position[env], points)
    stencil = basis(points)[:, occupied]
    inverse = np.where(data['fixed'], 0, 1 / data['cloth_mass'])
    delta = np.zeros_like(momentum)
    load = np.zeros_like(data['cloth_position'])
    for row, vertices in enumerate(triangles):
        first, second, third = data['cloth_position'][vertices]
        axis = np.cross(second - first, third - first)
        axis /= np.linalg.norm(axis)
        check(grid.sample_normal[env, row], axis)
        share = shares[row]
        speed = share @ (data['cloth_velocity'] + inverse[:, None] * load)
        check(grid.sample_velocity[env, row], speed)
        support = stencil[row]
        if support.sum() == 0:
            np.testing.assert_array_equal(grid.sample_impulse[env, row], 0)
            continue
        support /= support.sum()
        factors = support / mass[occupied]
        relative = factors @ (momentum + delta)[occupied] - speed
        stop = relative / (factors @ support + share**2 @ inverse)
        normal = np.clip(stop @ axis, -data['normal_limit'], data['normal_limit'])
        tangent = stop - (stop @ axis) * axis
        limit = abs(normal) * data['friction']
        if np.linalg.norm(tangent) > limit:
            tangent *= limit / np.linalg.norm(tangent)
        impulse = normal * axis + tangent
        check(grid.sample_impulse[env, row], impulse)
        delta[occupied] -= np.outer(support, impulse)
        load += np.outer(share, impulse)
    speed = np.zeros_like(momentum)
    speed[occupied] = (momentum + delta)[occupied] / mass[occupied, None]
    check(grid.grid_impulse[env], delta)
    check(grid.grid_velocity[env], speed)
    np.testing.assert_array_equal(grid.grid_velocity[env, ~occupied], 0)
    np.testing.assert_array_equal(grid.grid_impulse[env, ~occupied], 0)
    check(grid.node_impulse[env], load)
    recovered = scatter @ speed
    check(result.particle_velocity[env], recovered)
    check(result.particle_position[env], data['position'] + data['dt'] * recovered)
    return load


def _attachments(data, result, env, check):
    attachment = result.attachment
    load = np.zeros_like(data['cloth_position'])
    for body, quat in enumerate(data['xquat']):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        spin = data['omega'][body]
        velocity = data['body_velocity'][body]
        center = data['xpos'][body]
        force = np.zeros(3)
        torque = np.zeros(3)
        for row in np.flatnonzero(data['bindings'][:, 3] == body):
            if not data['active'][row]:
                np.testing.assert_array_equal(attachment.point_force[env, row], 0)
                continue
            vertices = data['bindings'][row, :3]
            weights = data['weights'][row]
            point = weights @ data['cloth_position'][vertices]
            speed = weights @ data['cloth_velocity'][vertices]
            arm = rotation @ data['local_offset'][row]
            target = center + arm
            moving = velocity + np.cross(spin, arm)
            check(result.target_position[env, row], target)
            check(result.target_velocity[env, row], moving)
            check(attachment.point_position[env, row], point)
            check(attachment.point_velocity[env, row], speed)
            pull = data['stiffness'][row] * (target - point) + data['damping'][row] * (moving - speed)
            check(attachment.point_force[env, row], pull)
            load[vertices] += np.outer(weights, pull)
            force -= pull
            torque += np.cross(pull, arm)
        step = data['dt']
        check(attachment.anchor_force[env, body], force)
        check(attachment.anchor_torque[env, body], torque)
        check(result.body_impulse[env, body], step * force)
        check(result.angular_impulse[env, body], step * torque)
        if data['body_fixed'][body]:
            for field, initial in zip(('xpos', 'xquat', 'velocity', 'omega'),
                                      (center, quat, velocity, spin), strict=True):
                np.testing.assert_array_equal(getattr(result.rigid, field)[env, body], initial)
            continue
        local = rotation.T @ spin
        inertia = data['inertia']
        accel = np.linalg.solve(inertia, rotation.T @ torque - np.cross(local, inertia @ local))
        updated = spin + step * (rotation @ accel)
        linear = velocity + step * force / data['body_mass'][body]
        orientation = quat.copy()
        mujoco.mju_quatIntegrate(orientation, rotation.T @ updated, step)
        check(result.rigid.velocity[env, body], linear)
        check(result.rigid.xpos[env, body], center + step * linear)
        check(result.rigid.omega[env, body], updated)
        check(result.rigid.xquat[env, body], orientation)
    check(attachment.node_force[env], load)
    return load


def _verify(inputs):
    snapshot = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    result = run(**inputs)
    for key, value in snapshot.items():
        np.testing.assert_array_equal(inputs[key], value)
    dtype = inputs['position'].dtype

    def check(actual, expected):
        assert actual.dtype == dtype
        _check(actual, expected)

    static = {'origin', 'face', 'sample_face', 'barycentric', 'bindings', 'weights', 'local_offset',
              'stiffness', 'damping', 'inertia'}
    for env in range(len(inputs['position'])):
        data = {}
        for key, value in inputs.items():
            if isinstance(value, np.ndarray) and key not in static:
                value = value[env]
            data[key] = np.asarray(value, np.float64) if np.asarray(value).dtype.kind == 'f' else value
        impulse = _dense_grid(data, result, env, check)
        force = _attachments(data, result, env, check)
        total = force + impulse / data['dt']
        fixed = data['fixed'][:, None]
        speed = data['cloth_velocity'] + (impulse + data['dt'] * force) / data['cloth_mass'][:, None]
        speed = np.where(fixed, 0, speed)
        check(result.cloth.total_force[env], total)
        check(result.cloth.reaction[env], np.where(fixed, -total, 0))
        check(result.cloth.velocity[env], speed)
        check(result.cloth.position[env], data['cloth_position'] + data['dt'] * speed)
        if not fixed.any() and not data['body_fixed'].any() and all(data['grid_shape']):
            terms = [(data['mass'] * data['valid'])[:, None] * data['velocity'],
                     data['cloth_mass'][:, None] * data['cloth_velocity'],
                     data['body_mass'][:, None] * data['body_velocity']]
            final = (data['mass'] @ result.particle_velocity[env] + data['cloth_mass'] @ result.cloth.velocity[env]
                     + data['body_mass'] @ result.rigid.velocity[env])
            initial = np.vstack(terms)
            _check(final, initial.sum(0), abs(initial).sum(0), dtype)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes_and_moving_anchors(dtype, count):
    data = _case(dtype, count)
    data['position'] = np.tile(data['position'], (1, 2, 1))
    data['position'][:, 1] += [.25, -.125, .125]
    data['velocity'] = np.tile(data['velocity'], (1, 2, 1))
    data['velocity'][:, 1] = [1, -.5, -.25]
    data['mass'] = np.tile(np.array([2, 1], dtype), (count, 1))
    data['valid'] = np.ones((count, 2), bool)
    data['velocity'][:, 0, 2] += np.linspace(0, .5, count, dtype=dtype)
    data['sample_face'] = np.array([0, 1])
    data['barycentric'] = np.array([[.25, .25, .5], [.25, .25, .5]], dtype)
    data['dt'] += np.linspace(0, .0625, count, dtype=dtype)
    data['active'][1::3, 1] = False
    data['body_fixed'][2::4, 0] = True
    data['fixed'][3::5, 2] = True
    _verify(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_two_steps(dtype):
    data = _case(dtype)
    first = _verify(data)
    data.update(position=first.particle_position, velocity=first.particle_velocity,
                cloth_position=first.cloth.position, cloth_velocity=first.cloth.velocity,
                xpos=first.rigid.xpos, xquat=first.rigid.xquat,
                body_velocity=first.rigid.velocity, omega=first.rigid.omega)
    second = _verify(data)
    assert np.any(second.exchange.sample_normal != first.exchange.sample_normal)
    assert np.any(second.target_position != first.target_position)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('empty', ['zero_grid', 'invalid', 'massless', 'partial_overlap'])
def test_occupancy(dtype, empty):
    data = _case(dtype)
    if empty == 'zero_grid':
        data['grid_shape'] = (5, 0, 5)
    elif empty == 'invalid':
        data['valid'][:] = False
    elif empty == 'massless':
        data['mass'][:] = 0
    else:
        data['cloth_position'][:, :, 0] += 1
    result = _verify(data)
    if empty == 'partial_overlap':
        assert np.any(result.exchange.sample_impulse)
    else:
        np.testing.assert_array_equal(result.particle_position, data['position'])
        np.testing.assert_array_equal(result.particle_velocity, 0)
        np.testing.assert_array_equal(result.exchange.node_impulse, 0)
    assert np.any(result.body_impulse)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fixed_supports(dtype):
    data = _case(dtype)
    data['fixed'][:, 1] = True
    data['body_fixed'][:] = True
    result = _verify(data)
    assert np.any(result.angular_impulse)
    np.testing.assert_array_equal(result.cloth.position[:, 1], data['cloth_position'][:, 1])
    np.testing.assert_array_equal(result.cloth.velocity[:, 1], 0)
