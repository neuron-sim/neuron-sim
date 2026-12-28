"""Compare both NKI execution paths with the reference, including state feedback.

Dense node traversal and closed-form checks for two-sided cloth coupling.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from neuron_sim.coupling.deformable.mpm_cloth_exchange.reference import mpm_cloth_exchange


def _case(count, mode):
    rng = np.random.default_rng(114 + count)

    def batch(values):
        return np.repeat(np.array([values], np.float32), count, axis=0)

    position = batch([[1.5, 1.5, 1.5], [1.75, 1.25, 1.5], [1.25, 1.75, 1.5]])
    cloth = batch([[.5, .5, 1.5], [2.5, .5, 1.5], [1.5, 2.5, 1.5], [2.5, 2.5, 1.75]])
    mass = batch([2, 1, .5])
    velocity = batch([[.8, -.3, 1.2], [-.5, .25, .7], [.6, -.2, -.1]])
    valid = np.ones_like(mass, bool)
    fixed = np.zeros((count, 4), bool)
    cloth_mass = batch([1, 1, 2, 1])
    speeds = np.zeros_like(cloth)
    friction = batch([.25, .6])
    limit = batch([.35, np.inf])
    if mode in ('center', 'subnormal'):
        valid[:, 1:] = False
        velocity[:, 0] = (3, 4, -3)
        limit[:] = (1, 0)
        friction[:] = .5
        if mode == 'subnormal':
            # one particle of 2**-61 kg 2**-12 cells past a half-node on every axis: node (2, 2, 2), in the stencil
            # of the first sample, gets quadratic weights 0.5 (2**-12)**2 per axis and a subnormal mass of 2**-136 kg
            position[:, 0] = .5 + 2.**-12
            mass[:, 0] = 2.**-61
    else:
        position += rng.uniform(-.2, .2, position.shape).astype(np.float32)
        cloth += rng.uniform(-.15, .15, cloth.shape).astype(np.float32)
        speeds[:] = rng.uniform(-.25, .25, speeds.shape)
        fixed[::2, 1] = True
        speeds[:, 1, 0] = -0.
        valid[1::5, 2] = False
        mass[2::5, 1] = 0
        mass[3::5, 2] = -1
        velocity[1::2, :, 2] *= -1
        cloth[1::8, 2] = cloth[1::8, 0]
        cloth[2::8] += 10
        mass[3::8] = 0
        fixed[4::8] = True
        friction[5::8] = 0
        limit[6::8] = 0
        position[7::8, 0] = (-.25, .75, 1.5)
    cloth_mass[fixed] = 0
    origin = np.array([-.5, .25, -1], np.float32)
    spacing = np.array([.5, 1, 2], np.float32)
    grid_shape = {'empty': (0, 4, 4), 'rectangular': (3, 4, 5)}.get(mode, (4, 4, 4))
    return dict(position=origin + position * spacing, mass=mass, velocity=velocity, valid=valid,
                origin=origin, spacing=spacing, grid_shape=grid_shape,
                cloth_position=origin + cloth * spacing, cloth_velocity=speeds, cloth_mass=cloth_mass,
                fixed=fixed, face=np.array([[0, 1, 2], [2, 1, 3]]), sample_face=np.array([0, 1]),
                barycentric=np.array([[.25, .25, .5], [.5, .375, .125]], np.float32),
                friction=friction, normal_limit=limit)


def _float64(data):
    return {name: value.astype(np.float64) if isinstance(value, np.ndarray) and value.dtype == np.float32 else value
            for name, value in data.items()}


def _reference(data):
    expected = mpm_cloth_exchange(**data)._asdict()
    expected['float64'] = mpm_cloth_exchange(**_float64(data))._asdict()
    expected['particle_valid'] = data['valid'] & (data['mass'] > 0)
    active = np.any(expected['sample_normal'] != 0, axis=-1)
    index, inside, weights, _ = mpm_quadratic_transfer._stencil(
        expected['sample_position'], active, data['origin'], data['spacing'], np.array(data['grid_shape']))
    if expected['grid_mass'].shape[1]:
        mass = expected['grid_mass'][np.arange(len(active))[:, None, None], index]
        active = np.any(inside & (mass > np.finfo(mass.dtype).tiny) & (weights > 0), axis=-1)
    else:
        active[:] = False
    expected['sample_valid'] = active
    return expected


def _launch(program, inputs, folder):
    count = inputs.nenv
    batches = []
    for batch, args in enumerate(program.batches(inputs)):
        if folder is None:
            result = program.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            path = folder / str(batch)
            path.mkdir(parents=True)
            neff, result = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        batches.append(dict(zip(program.output_names, result, strict=True)))
    assert len(batches) == (count + 127) // 128
    actual = {}
    for name in program.writes:
        target = getattr(inputs, name)
        if target.size == 0:
            assert name not in program.output_names
            actual[name] = np.empty_like(target)
            continue
        values = np.concatenate([batch[name] for batch in batches]).reshape(-1, *target.shape[1:])
        assert values.dtype == (np.int32 if target.dtype == bool else np.float32)
        if len(values) > count:
            np.testing.assert_array_equal(values[count:], np.broadcast_to(values[0], values[count:].shape))
        actual[name] = values[:count]
    return actual


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def level(request):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        yield request.param


def _advance(data, previous):
    cloth = data['cloth_position'] + .05 * previous['cloth_velocity']
    cloth[:, 3, 2] += .25
    return dict(data, cloth_velocity=previous['cloth_velocity'], velocity=previous['particle_velocity'],
                position=data['position'] + .05 * previous['particle_velocity'], cloth_position=cloth,
                friction=data['friction'] * .5)


@pytest.fixture(scope='module', params=[(1, 'center'), (7, 'mixed'), (129, 'feedback'), (7, 'empty'),
                                       (7, 'rectangular')])
def frames(level, request, tmp_path_factory):
    from neuron_sim.coupling.deformable.mpm_cloth_exchange import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    count, mode = request.param
    data = _case(count, mode)
    model, inputs = device.prepare(**data)
    program = device.build(model)
    assert 0 < program.sbuf_peak <= CAPACITY
    history = []
    for frame in range(2 if mode == 'feedback' else 1):
        if frame:
            data = _advance(data, history[-1][1])
            _, inputs = device.prepare(**data)
        folder = tmp_path_factory.mktemp(mode) if level == 'compiler' else None
        actual = _launch(program, inputs, folder)
        history.append((data, actual, _reference(data)))
    return history


def _check(name, actual, expected, exact=None):
    """``actual`` against the float32 reference ``expected`` at 16 eps, or as close to ``exact`` as ``expected`` is.

    ``exact`` is the same reference evaluated in float64. The bound is 16 eps (1 + |expected|) plus the distance
    of the float32 reference from ``exact``, and the error is measured from ``exact``: the kernel is no farther from
    the float64 value than the float32 reference, within 16 eps. Where float32 evaluation is well conditioned that
    distance is under an ulp and the check is the 16-eps comparison with the float32 reference. At a light grid
    node it is not: the exchange divides an impulse by a grid mass of about 1e-5 (stencil-edge weights, whose
    relative rounding is large) and subtracts it from a velocity of the same size, and in the second frame of the
    129-environment feedback case the float32 reference itself lands 12.9 bounds from the float64 value
    (grid_velocity, environment 29, node 14). There, at environment 8 node 62, the trn2 kernel is 1.22 bounds from
    the float32 reference but 0.5 bounds from the float64 value, where the float32 reference is 1.74 bounds away
    (measured on trn2, 2026-12-27; worst case of the module on trn2 and in the simulator 0.93 of this bound).
    """
    assert np.isfinite(actual).all()
    reference = expected.astype(np.float64)
    bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference))
    if exact is None:
        error = np.abs(actual.astype(np.float64) - reference)
    else:
        error = np.abs(actual.astype(np.float64) - exact)
        bound = bound + np.abs(reference - exact)
    ratio = error / bound
    peak = ratio.max(initial=0)
    assert peak <= 1, (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('fields', [
    ('sample_position', 'sample_velocity', 'sample_normal', 'sample_impulse'),
    ('grid_mass', 'grid_momentum', 'grid_impulse', 'grid_velocity'),
    ('node_impulse', 'reaction', 'cloth_velocity', 'particle_velocity'),
])
def test_exchange(frames, fields):
    for data, actual, expected in frames:
        for name in fields:
            _check(name, actual[name], expected[name], expected['float64'][name])
        if len(data['mass']) == 1 and 'sample_impulse' in fields:
            _check('closed form', actual['sample_impulse'][0, 0], np.array([.3, .4, -1], np.float32))
    if len(frames) == 2:
        assert not np.array_equal(frames[0][1][fields[0]], frames[1][1][fields[0]])


@pytest.mark.simulator
def test_subnormal_node_mass():
    """The device leaves a node of subnormal mass out of the sample stencil, as the reference does
    (test_reference_subnormal_node_mass): every output finite and within the module bound."""
    from neuron_sim.coupling.deformable.mpm_cloth_exchange import kernel as device

    data = _case(7, 'subnormal')
    model, inputs = device.prepare(**data)
    actual = _launch(device.build(model), inputs, None)
    expected = _reference(data)
    for name in ('sample_position', 'sample_velocity', 'sample_normal', 'sample_impulse', 'grid_mass',
                 'grid_momentum', 'grid_impulse', 'grid_velocity', 'node_impulse', 'reaction', 'cloth_velocity',
                 'particle_velocity'):
        _check(name, actual[name], expected[name], expected['float64'][name])
    subnormal = (actual['grid_mass'] > 0) & (actual['grid_mass'] <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 7
    np.testing.assert_array_equal(actual['grid_velocity'][subnormal], 0)
    np.testing.assert_array_equal(actual['grid_impulse'][subnormal], 0)


def test_balance_and_independent_trajectory(frames):
    for _, result, expected in frames:
        residual = result['node_impulse'].astype(float).sum(axis=1) + result['grid_impulse'].astype(float).sum(axis=1)
        terms = sum(np.abs(expected[name].astype(float)).sum(axis=1) for name in ('node_impulse', 'grid_impulse'))
        assert np.all(np.abs(residual) <= 16 * np.finfo(np.float32).eps * (1 + terms))
    if len(frames) == 1:
        return
    data, _, reference = frames[0]
    data = _advance(data, reference)
    reference = _reference(data)
    actual = frames[-1][1]
    for name in ('grid_velocity', 'particle_velocity', 'cloth_velocity', 'node_impulse', 'reaction',
                 'grid_impulse', 'grid_mass', 'grid_momentum', 'sample_impulse', 'sample_velocity',
                 'sample_position', 'sample_normal'):
        _check(name, actual[name], reference[name], reference['float64'][name])
    for name in ('particle_valid', 'sample_valid'):
        np.testing.assert_array_equal(actual[name], reference[name])


def test_masks_and_no_response(frames):
    for data, actual, expected in frames:
        for name in ('particle_valid', 'sample_valid'):
            np.testing.assert_array_equal(actual[name], expected[name])
        fixed = data['fixed']
        assert actual['cloth_velocity'][fixed].tobytes() == data['cloth_velocity'][fixed].tobytes()
        np.testing.assert_array_equal(actual['reaction'][fixed], -actual['node_impulse'][fixed])
        np.testing.assert_array_equal(actual['reaction'][~fixed], 0)
        np.testing.assert_array_equal(actual['sample_impulse'][~expected['sample_valid']], 0)
        np.testing.assert_array_equal(actual['particle_velocity'][~expected['particle_valid']], 0)
        np.testing.assert_array_equal(actual['grid_velocity'][expected['grid_mass'] == 0], 0)
        quiet = ~expected['sample_impulse'].any(axis=(1, 2))
        for name in ('grid_impulse', 'node_impulse', 'reaction'):
            np.testing.assert_array_equal(actual[name][quiet], 0)
        assert actual['cloth_velocity'][quiet].tobytes() == data['cloth_velocity'][quiet].tobytes()


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): a sample
    leaves it out, as a node of no mass. Both devices had spread the sample's impulse to it through an inverse mass
    that overflows (inf and NaN grid, cloth and particle velocities); the frames case 'subnormal' checks the device
    (2026-12-28)."""
    data = _case(7, 'subnormal')
    result = mpm_cloth_exchange(**data)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 7
    np.testing.assert_array_equal(result.grid_velocity[subnormal], 0)
    assert result.sample_impulse.any()
    for field in result:
        assert np.isfinite(field).all()


def _reference_check(actual, expected):
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert ratio.max(initial=0) <= 1


def _reference_case(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    return dict(
        position=batch([[2, 2, 2]]), mass=batch([2]), velocity=batch([[0, 0, 3]]),
        valid=np.ones((count, 1), bool), origin=np.zeros(3, dtype), spacing=dtype(1), grid_shape=(5, 5, 5),
        cloth_position=batch([[1, 1, 2], [3, 1, 2], [2, 3, 2], [3, 3, 2]]),
        cloth_velocity=batch([[0, 0, 0]] * 4), cloth_mass=batch([1, 1, 2, 1]),
        fixed=np.zeros((count, 4), bool), face=np.array([[0, 1, 2], [2, 1, 3]]),
        sample_face=np.array([0]), barycentric=np.array([[.25, .25, .5]], dtype),
        friction=dtype(.5), normal_limit=dtype(6),
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('velocity, limit, expected', [
    ((0, 0, 3), 6, (0, 0, 4)),
    ((0, 0, -3), 6, (0, 0, -4)),
    ((0, 0, -3), 1.5, (0, 0, -1.5)),
    ((3, 4, 3), 6, (1.2, 1.6, 4)),
    ((.75, 0, -3), 6, (1, 0, -4)),
    ((3, 4, -3), 1, (.3, .4, -1)),
    ((3, 4, 0), 6, (0, 0, 0)),
    ((1, 2, 3), 0, (0, 0, 0)),
    ((0, 0, 0), 6, (0, 0, 0)),
])
def test_center(dtype, velocity, limit, expected):
    data = _reference_case(dtype)
    drift = np.array([1, -2, .5], dtype)
    data['cloth_velocity'][:] = drift
    data['velocity'][:] = drift + np.array(velocity, dtype)
    data['normal_limit'] = limit
    result = mpm_cloth_exchange(**data)
    impulse = np.array(expected, float)
    _reference_check(result.sample_impulse[0, 0], impulse)
    _reference_check(result.particle_velocity[0, 0], drift + velocity - impulse / 2)
    _reference_check(result.node_impulse[0], np.outer([.25, .25, .5, 0], impulse))
    if not impulse.any():
        np.testing.assert_array_equal(result.grid_impulse, 0)
        np.testing.assert_array_equal(result.cloth_velocity, data['cloth_velocity'])
        np.testing.assert_array_equal(result.particle_velocity, data['velocity'])


def _reference_dense(data, row):
    def field(name):
        return data[name][row].astype(float)

    nodes = np.array(list(np.ndindex(data['grid_shape'])), float).reshape(-1, 3)

    def basis(point):
        distance = abs(nodes - (point - data['origin']) / data['spacing'])
        return np.prod(np.where(distance < .5, .75 - distance**2, .5 * np.maximum(1.5 - distance, 0)**2), axis=1)

    particle = np.array([basis(point) for point in field('position')])
    particle[~data['valid'][row] | (field('mass') <= 0)] = 0
    amounts = particle * field('mass')[:, None]
    mass = amounts.sum(axis=0)
    incoming = amounts.T @ field('velocity')
    momentum = incoming.copy()
    safe_mass = np.where(mass > 0, mass, 1)
    vertices = field('cloth_position')
    initial = field('cloth_velocity')
    fixed = data['fixed'][row]
    movable_mass = np.where(fixed, np.inf, field('cloth_mass'))
    received = np.zeros_like(initial)
    samples = []
    for face_id, coordinates, limit, friction in zip(
        data['sample_face'], data['barycentric'].astype(float), data['normal_limit'][row], data['friction'][row],
        strict=True,
    ):
        shape = np.zeros(len(vertices))
        shape[data['face'][face_id]] = coordinates
        point = shape @ vertices
        speed = shape @ (initial + received / movable_mass[:, None])
        first, second, third = vertices[data['face'][face_id]]
        normal = np.cross(third - second, first - second)
        weights = basis(point) * (mass > 0)
        impulse = np.zeros(3)
        if normal.any():
            normal /= np.linalg.norm(normal)
            if weights.any():
                weights /= weights.sum()
                response = weights @ (weights / safe_mass) + shape @ (shape / movable_mass)
                desired = ((weights / safe_mass) @ momentum - speed) / response
                signed = normal @ desired
                axial = np.sign(signed) * min(abs(signed), limit)
                lateral = (np.eye(3) - np.outer(normal, normal)) @ desired
                radius = friction * abs(axial)
                if np.linalg.norm(lateral) > radius:
                    lateral *= radius / np.linalg.norm(lateral)
                impulse = axial * normal + lateral
                momentum -= np.outer(weights, impulse)
                received += np.outer(shape, impulse)
        samples.append((point, speed, normal, impulse))
    grid = momentum / safe_mass[:, None]
    return (*np.array(samples).transpose(1, 0, 2), mass, incoming, momentum - incoming, grid, received,
            -received * fixed[:, None], initial + received / movable_mass[:, None], particle @ grid)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('mode', ['fold', 'fixed', 'degenerate', 'empty', 'massless', 'sparse', 'outside'])
def test_traversal(dtype, count, mode):
    data = _reference_case(dtype, count)
    rng = np.random.default_rng(714)
    data['origin'][:] = [-1, .5, -2]
    data['spacing'] = np.array([1, .5, 2], dtype)
    data['position'] = np.broadcast_to(np.array([[2, 2, 2], [2.5, 1.75, 2.25], [1, 1, 1]], dtype),
                                       (count, 3, 3)).copy()
    data['valid'] = np.ones((count, 3), bool)
    data['valid'][::2, 2] = False
    data['mass'] = np.tile(np.array([2, 1, .5], dtype), (count, 1))
    data['velocity'] = rng.uniform(-1, 1, (count, 3, 3)).astype(dtype)
    data['cloth_velocity'][:] = rng.uniform(-.5, .5, (count, 4, 3))
    data['cloth_position'][:, 3, 2] += np.arange(count) % 3 * .25 + .5
    data['cloth_position'][:, 0, 2] -= .25
    data['sample_face'] = np.array([1, 0, 1])
    data['barycentric'] = np.array([[.5, .25, .25], [.25, .25, .5], [.25, .625, .125]], dtype)
    data['friction'] = rng.uniform(0, 1, (count, 3)).astype(dtype)
    data['normal_limit'] = rng.uniform(.05, .5, (count, 3)).astype(dtype)
    data['fixed'][::2, 1] = True
    if mode == 'fixed':
        data['fixed'][:] = True
    elif mode == 'degenerate':
        data['cloth_position'][:, 3] = data['cloth_position'][:, 1]
    elif mode == 'empty':
        data['grid_shape'] = (0, 5, 5)
    elif mode == 'massless':
        data['mass'][:] = 0
    elif mode == 'sparse':
        data['mass'][:, 1:] = 0
        data['position'][:, 0, 0] = 1
    elif mode == 'outside':
        data['cloth_position'] += 10
    data['cloth_mass'][data['fixed']] = 0
    data['cloth_velocity'][:, 1, 0] = -0.0
    for key in ('position', 'cloth_position'):
        data[key] = data['origin'] + data[key] * data['spacing']
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    with np.errstate(all='raise'):
        result = mpm_cloth_exchange(**data)
    references = [_reference_dense(data, row) for row in range(count)]
    for actual, expected in zip(result, zip(*references, strict=True), strict=True):
        assert actual.dtype == dtype
        _reference_check(actual, np.stack(expected))
    fixed = data['fixed']
    assert result.cloth_velocity[fixed].tobytes() == data['cloth_velocity'][fixed].tobytes()
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_impulse[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.grid_velocity[result.grid_mass == 0], 0)
    if mode == 'degenerate':
        np.testing.assert_array_equal(result.sample_impulse[:, [0, 2]], 0)
    if mode in ('outside', 'empty', 'massless'):
        np.testing.assert_array_equal(result.sample_impulse, 0)
        np.testing.assert_array_equal(result.grid_impulse, 0)
        assert result.cloth_velocity.tobytes() == data['cloth_velocity'].tobytes()
    if mode != 'empty':
        change = (result.particle_velocity.astype(float) - data['velocity']) * data['mass'][..., None]
        change *= data['valid'][..., None]
        _reference_check(result.node_impulse.sum(axis=1), -change.sum(axis=1))
        _reference_check(result.grid_impulse.sum(axis=1), change.sum(axis=1))
