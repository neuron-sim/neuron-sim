"""Independent scalar replay and impulse accounting for MPM/PBD coupling.

Full-write-set checks for the ordered grid/particle sweep.
"""

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_pbd_exchange.reference import Exchange, mpm_pbd_exchange


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _pair(dtype):
    return dict(timestep=0.5, grid_mass=np.array([[2]], dtype), grid_momentum=np.array([[[6, -2, 4]]], dtype),
                grid_valid=np.ones((1, 1), bool), position=np.array([[[1, 2, 3]]], dtype),
                velocity=np.array([[[1, 1, 0]]], dtype), inv_mass=np.array([[0.5]], dtype),
                valid=np.ones((1, 1), bool), node_index=np.array([[[0]]]), weight=np.ones((1, 1, 1), dtype),
                neighbor_valid=np.ones((1, 1, 1), bool), bindings=np.array([[0]]), weights=np.ones((1, 1, 1), dtype),
                compliance=np.zeros((1, 1), dtype), point_valid=np.ones((1, 1), bool))


@pytest.mark.parametrize('softness,scale', [(0, 1), (0.25, 0.5), (0.75, 0.25)])
def test_pair_recoil(dtype, softness, scale):
    data = _pair(dtype)
    data['compliance'].fill(softness)
    result = mpm_pbd_exchange(**data)
    expected = np.array([[[2, -2, 2]]], dtype) * scale
    np.testing.assert_array_equal(result.impulse, expected)
    np.testing.assert_array_equal(result.grid_impulse, -expected)
    np.testing.assert_array_equal(result.particle_impulse, expected)
    np.testing.assert_array_equal(result.grid_momentum, data['grid_momentum'] - expected)
    np.testing.assert_array_equal(result.velocity, data['velocity'] + expected / 2)
    np.testing.assert_array_equal(result.position, data['position'] + result.velocity / 2)
    if not softness:
        np.testing.assert_array_equal(result.grid_velocity, result.velocity)


@pytest.mark.parametrize('moving', [False, True])
def test_equal_velocity(dtype, moving):
    data = _pair(dtype)
    data['velocity'] *= moving
    data['grid_momentum'] = 2 * data['velocity']
    result = mpm_pbd_exchange(**data)
    assert not result.no_response.any()
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.grid_momentum, data['grid_momentum'])
    np.testing.assert_array_equal(result.position, data['position'] + data['velocity'] / 2)


def test_fixed_support(dtype):
    data = _pair(dtype)
    data['inv_mass'].fill(0)
    result = mpm_pbd_exchange(**data)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.grid_momentum, 0)
    np.testing.assert_array_equal(result.particle_impulse, 0)
    np.testing.assert_array_equal(result.reaction, data['grid_momentum'])
    np.testing.assert_array_equal(result.grid_impulse, -result.reaction)


@pytest.mark.parametrize('case', ['empty', 'zero_mass', 'invalid', 'disabled', 'zero_weight', 'padding'])
def test_no_support(dtype, case):
    data = _pair(dtype)
    if case == 'empty':
        for field in ('grid_mass', 'grid_valid', 'grid_momentum'):
            data[field] = data[field][:, :0]
        data['neighbor_valid'].fill(False)
        data['node_index'].fill(-1)
    elif case == 'zero_mass':
        data['grid_mass'].fill(0)
        data['grid_momentum'].fill(np.nan)
    elif case == 'invalid':
        data['grid_valid'].fill(False)
        data['grid_mass'].fill(np.nan)
    elif case == 'disabled':
        data['point_valid'].fill(False)
        data['compliance'].fill(np.nan)
        data['node_index'].fill(-1)
    elif case == 'zero_weight':
        data['weight'].fill(0)
    else:
        data['valid'].fill(False)
        data['position'].fill(np.nan)
    result = mpm_pbd_exchange(**data)
    assert result.no_response.all()
    for field in result[4:-1]:
        np.testing.assert_array_equal(field, 0)
    if case in ('zero_mass', 'invalid', 'empty'):
        np.testing.assert_array_equal(result.grid_velocity, np.zeros_like(data['grid_momentum']))
    np.testing.assert_array_equal(result.grid_momentum, data['grid_momentum'])
    np.testing.assert_array_equal(result.velocity, 0 if case == 'padding' else data['velocity'])
    np.testing.assert_array_equal(result.position, 0 if case == 'padding' else data['position'] + data['velocity'] / 2)


def _scene(dtype, count):
    rng = np.random.default_rng(2026 + count)

    def vectors(size):
        return rng.uniform(-1, 1, (count, size, 3)).astype(dtype)

    bindings = np.array([[0, 1, 2], [2, 3, 4], [4, 1, 0], [3, 0, 2]])
    node_index = rng.integers(0, 6, (count, 4, 5))
    node_index[:, :, 0] = 1
    node_index[:, 0, 1] = 1
    node_index[:, 1, 4] = -1
    weight = rng.uniform(0.1, 1, node_index.shape).astype(dtype)
    weight[:, 1, 4] = np.nan
    weights = rng.uniform(0.1, 1, (count, 4, 3)).astype(dtype)
    weights /= weights.sum(axis=2, keepdims=True)
    mass = rng.uniform(0.5, 3, (count, 6)).astype(dtype)
    mass[:, 0] = 0
    grid_valid = np.ones_like(mass, bool)
    grid_valid[::2, 4] = False
    inv_mass = rng.uniform(0.25, 2, (count, 5)).astype(dtype)
    inv_mass[:, 1] = 0
    valid = np.ones_like(inv_mass, bool)
    valid[2::4, 3] = False
    enabled = np.ones((count, 4), bool)
    enabled[1::3, 1] = False
    return dict(timestep=0.125, grid_mass=mass, grid_momentum=vectors(6), grid_valid=grid_valid,
                position=vectors(5), velocity=vectors(5), inv_mass=inv_mass, valid=valid, node_index=node_index,
                weight=weight, neighbor_valid=node_index >= 0, bindings=bindings, weights=weights,
                compliance=rng.uniform(0, 0.025, enabled.shape).astype(dtype), point_valid=enabled)


def _scalar(data):
    values = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
              for key, value in data.items()}
    mass, inv = values['grid_mass'], values['inv_mass']
    occupied = values['grid_valid'] & (mass > 0)
    mobile = values['valid'] & (inv > 0)
    momentum = values['grid_momentum'].copy()
    velocity = np.where(mobile[..., None], values['velocity'], 0)
    position = np.where(values['valid'][..., None], values['position'], 0)
    grid_kick = np.zeros_like(momentum)
    particle_kick = np.zeros_like(velocity)
    reaction = np.zeros_like(velocity)
    inactive = np.ones_like(values['point_valid'])
    local, point, impulse = np.zeros((3, *inactive.shape, 3))
    for env, row in np.ndindex(inactive.shape):
        ends = values['bindings'][row]
        if not values['point_valid'][env, row] or not all(values['valid'][env, end] for end in ends):
            continue
        support = {}
        for slot, node in enumerate(values['node_index'][env, row]):
            if values['neighbor_valid'][env, row, slot] and occupied[env, node]:
                support[node] = support.get(node, 0) + values['weight'][env, row, slot]
        total = sum(support.values())
        if not total:
            continue
        inactive[env, row] = False
        grid = [(node, value / total) for node, value in support.items()]
        particles = list(zip(ends, values['weights'][env, row], strict=True))
        response = sum(factor**2 / mass[env, node] for node, factor in grid)
        response += sum(factor**2 * inv[env, end] for end, factor in particles)
        step2 = values['timestep']**2
        for axis in range(3):
            index = env, row, axis
            local[index] = sum(factor * momentum[env, node, axis] / mass[env, node] for node, factor in grid)
            point[index] = sum(factor * velocity[env, end, axis] for end, factor in particles)
            impulse[index] = (local[index] - point[index]) * step2 / (response * step2 + values['compliance'][env, row])
            for node, factor in grid:
                grid_kick[env, node, axis] -= factor * impulse[index]
                momentum[env, node, axis] -= factor * impulse[index]
            for end, factor in particles:
                target = particle_kick if inv[env, end] else reaction
                target[env, end, axis] += factor * impulse[index]
                velocity[env, end, axis] += factor * inv[env, end] * impulse[index]
    position += values['timestep'] * velocity
    speed = np.zeros_like(momentum)
    for env, node in zip(*np.nonzero(occupied), strict=True):
        speed[env, node] = momentum[env, node] / mass[env, node]
    return momentum, speed, position, velocity, local, point, impulse, grid_kick, particle_kick, reaction, inactive


def _check(actual, expected, dtype, scale=None):
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert ratio.max() <= 1
    return ratio.max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_interleaved_two_steps(dtype, count, record_property):
    data = _scene(dtype, count)
    maximum = 0
    for _ in range(2):
        expected = _scalar(data)
        for value in data.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        result = mpm_pbd_exchange(**data)
        np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
        for actual, reference in zip(result[:-1], expected[:-1], strict=True):
            assert actual.dtype == dtype and actual.shape == reference.shape
            maximum = max(maximum, _check(actual, reference, dtype))
        fixed = data['valid'] & (data['inv_mass'] == 0)
        np.testing.assert_array_equal(result.position[fixed], data['position'][fixed])
        np.testing.assert_array_equal(result.velocity[fixed], 0)
        np.testing.assert_array_equal(result.particle_impulse[fixed], 0)
        np.testing.assert_array_equal(result.reaction[~fixed], 0)
        for field in (result.local_velocity, result.point_velocity, result.impulse):
            np.testing.assert_array_equal(field[result.no_response], 0)
        occupied = data['grid_valid'] & (data['grid_mass'] > 0)
        np.testing.assert_array_equal(result.grid_momentum[~occupied], data['grid_momentum'][~occupied])
        np.testing.assert_array_equal(result.grid_velocity[~occupied], 0)
        np.testing.assert_array_equal(result.grid_impulse[~occupied], 0)
        grid_change = result.grid_momentum.astype(float) - data['grid_momentum']
        dynamic = data['valid'] & (data['inv_mass'] > 0)
        change = np.zeros_like(result.velocity, dtype=float)
        change[dynamic] = ((result.velocity[dynamic].astype(float) - data['velocity'][dynamic])
                           / data['inv_mass'][dynamic, None])
        balance = grid_change.sum(axis=1) + (change + result.reaction).sum(axis=1)
        scale = sum(np.abs(term).sum(axis=1) for term in expected[7:10])
        maximum = max(maximum, _check(balance, 0, dtype, scale))
        data.update(grid_momentum=result.grid_momentum, position=result.position, velocity=result.velocity)
    record_property('max_error_ratio', float(maximum))


@pytest.mark.parametrize('field,bad', [('timestep', 0), ('weight', -1), ('weights', 0.5), ('compliance', np.nan),
                                       ('grid_mass', -1), ('inv_mass', -1), ('node_index', 2), ('bindings', -1)])
def test_bad_input(dtype, field, bad):
    data = _pair(dtype)
    if field == 'timestep':
        data[field] = bad
    else:
        data[field].fill(bad)
    with pytest.raises((ValueError, IndexError)):
        mpm_pbd_exchange(**data)


BINDINGS = np.array([[0, 1], [2, 0], [1, 2]], np.int32)
CASES = ('shared', 'revoked', 'fixed', 'padding', 'empty', 'massless', 'zero_weight', 'inactive',
         'poison', 'single_support', 'rigid', 'soft', 'unoccupied', 'rebound', 'subnormal')


def scene(nenv, case='shared'):
    from neuron_sim.coupling.deformable.mpm_pbd_exchange import kernel as device

    rng = np.random.default_rng(1907 + nenv)

    def values(*tail, low=-1., high=1.):
        return rng.uniform(low, high, (nenv, *tail)).astype(np.float32)

    index = np.tile(np.array([[1, 2, 1, 3], [2, 1, 0, 3], [3, 1, 2, 1]], np.int32), (nenv, 1, 1))
    index[:, :, 0] = 1 + np.arange(nenv)[:, None] % 3
    mass = values(4, low=.6, high=2.)
    mass[:, 0] = 0
    occupied = np.ones_like(mass, bool)
    occupied[1::3, 3] = False
    mobility = values(3, low=.3, high=1.5)
    mobility[:, 1] = 0
    valid = np.ones_like(mobility, bool)
    valid[2::4, 2] = False
    weights = values(3, 2, low=.1, high=1.)
    weights /= weights.sum(axis=2, keepdims=True)
    point = np.ones((nenv, 3), bool)
    point[3::5, 1] = False
    args = dict(timestep=np.full(nenv, .125, np.float32), grid_mass=mass, grid_momentum=values(4, 3),
                grid_valid=occupied, position=values(3, 3), velocity=values(3, 3), inv_mass=mobility, valid=valid,
                node_index=index, weight=values(3, 4, low=.05, high=1.), neighbor_valid=np.ones_like(index, bool),
                weights=weights, compliance=values(3, low=0., high=.02), point_valid=point)
    if case == 'revoked':
        args['neighbor_valid'][:, 0] = False
        args['neighbor_valid'][::2, 1, 1:] = False
    elif case == 'fixed':
        mobility.fill(0)
    elif case == 'padding':
        valid[:, 0] = False
        for name in ('velocity', 'position', 'inv_mass'):
            args[name][:, 0] = np.nan
    elif case == 'empty':
        for name in ('node_index', 'weight', 'neighbor_valid'):
            args[name] = args[name][:, :, :0]
    elif case == 'massless':
        mass.fill(0)
    elif case == 'zero_weight':
        args['weight'].fill(0)
        index.fill(-17)
    elif case == 'inactive':
        point.fill(False)
        weights.fill(np.nan)
        args['compliance'].fill(np.nan)
    elif case == 'poison':
        args['neighbor_valid'][:, :, 1] = False
        index[:, :, 1] = -33
        args['weight'][:, :, 1] = np.nan
        args['grid_momentum'][:, 0] = [np.nan, np.inf, -np.inf]
        args['velocity'][:, 1] = np.nan
    elif case == 'single_support':
        index.fill(2)
    elif case == 'rigid':
        args['compliance'].fill(0)
    elif case == 'soft':
        args['timestep'].fill(.03125)
    elif case == 'unoccupied':
        occupied.fill(False)
    elif case == 'rebound':
        weights[:] = [0, 1]
    elif case == 'subnormal':
        # node 2, in the stencils of all three points, holds 2**-130 kg with momentum of a unit-scale velocity: empty
        mass[:, 2] = 2.**-130
        args['grid_momentum'][:, 2] = np.float32(2.**-130) * np.float32([.5, -.25, 1])
    else:
        assert case == 'shared'
    for name in ('local_velocity', 'point_velocity', 'impulse', 'particle_impulse', 'reaction'):
        args[name] = np.empty_like(args['position'])
    return device.ExchangeData(nenv, np.float32, **args, grid_impulse=np.empty_like(args['grid_momentum']),
                               grid_velocity=np.empty_like(args['grid_momentum']), no_response=np.empty_like(point))


def specialize(data):
    from neuron_sim.coupling.deformable.mpm_pbd_exchange import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    kernel = device.build(BINDINGS, data.grid_mass.shape[1], data.valid.shape[1], data.weight.shape[-1])
    assert kernel.writes == Exchange._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    return kernel


def numpy_ref(data, bindings=BINDINGS):
    from neuron_sim.coupling.deformable.mpm_pbd_exchange import kernel as device

    args = {name: getattr(data, name) for name in device.BINDING.reads}
    args['timestep'] = data.timestep[0]
    return mpm_pbd_exchange(**args, bindings=bindings)


def check(data, actual, expected):
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    fixed = data.valid & (data.inv_mass == 0)
    unused = ~data.grid_valid | (data.grid_mass <= np.finfo(np.float32).tiny)
    worst = (0., '', 0)
    for name, reference in zip(Exchange._fields[:-1], expected[:-1], strict=True):
        value = getattr(actual, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        assert np.isfinite(value[finite]).all(), name
        ratio = np.zeros(value.shape, float)
        target = reference[finite].astype(float)
        ratio[finite] = abs(value[finite] - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
        env = int(ratio.max(axis=(1, 2)).argmax())
        worst = max(worst, (float(ratio.max()), name, env))
        assert ratio.max() <= 1, (name, env, ratio.max(), value[env], reference[env])
        if name in ('local_velocity', 'point_velocity', 'impulse'):
            exact = expected.no_response
        elif name.startswith('grid_'):
            exact = unused
        elif name == 'reaction':
            exact = ~fixed
        else:
            exact = fixed | ~data.valid
        np.testing.assert_array_equal(value[exact].view(np.uint32), reference[exact].view(np.uint32), err_msg=name)


def simulate(kernel, data, bindings=BINDINGS):
    expected = numpy_ref(data, bindings)
    actual = kernel.simulate(data)
    check(data, actual, expected)
    return actual


def consecutive(run, nenv):
    data = scene(nenv)
    kernel = specialize(data)
    first = run(kernel, data)
    assert np.any(first.reaction) and np.any(first.grid_impulse)
    changed = scene(nenv, 'revoked')
    changed.node_index[:, 2] = [1, 3, 3, 2]
    changed.weight[:, 2, 0] *= 3
    changed.weights[:, 1] = [.75, .25]
    changed.timestep.fill(.075)
    changed.point_valid[:, 1] = True
    reference = numpy_ref(data)
    reference_input = changed.replace(grid_momentum=reference.grid_momentum, velocity=reference.velocity,
                                      position=reference.position)
    reference = numpy_ref(reference_input)
    second = run(kernel, changed.replace(grid_momentum=first.grid_momentum, velocity=first.velocity,
                                         position=first.position))
    check(reference_input, second, reference)
    assert not first.no_response[:, 0].any() and second.no_response[:, 0].all()
    assert np.any(second.impulse[:, 2])
    third = run(kernel, second.replace(neighbor_valid=np.zeros_like(second.neighbor_valid)))
    reference_input = changed.replace(grid_momentum=reference.grid_momentum, velocity=reference.velocity,
                                      position=reference.position, neighbor_valid=np.zeros_like(changed.neighbor_valid))
    check(reference_input, third, numpy_ref(reference_input))
    assert third.no_response.all()
    np.testing.assert_array_equal(third.grid_momentum, second.grid_momentum)
    np.testing.assert_array_equal(third.grid_impulse, 0)
    np.testing.assert_array_equal(third.particle_impulse, 0)
    np.testing.assert_array_equal(third.reaction, 0)


def grouped(run, nenv):
    from neuron_sim.coupling.deformable.mpm_pbd_exchange import kernel as device

    data = scene(nenv)
    bindings = np.array([[0, 2, 1], [2, 1, 0]], np.int32)
    weights = np.tile(np.array([[.25, .25, .5], [.5, .375, .125]], np.float32), (nenv, 1, 1))
    points = {}
    for name in ('point_valid', 'compliance', 'impulse', 'local_velocity', 'point_velocity', 'no_response'):
        points[name] = getattr(data, name)[:, :2]
    for name in ('weight', 'node_index', 'neighbor_valid'):
        points[name] = getattr(data, name)[:, :2, :3]
    run(device.build(bindings, 4, 3, 3, G=2), data.replace(weights=weights, **points), bindings)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_exchange(case):
    data = scene(7, case)
    actual = simulate(specialize(data), data)
    if case == 'subnormal':
        np.testing.assert_array_equal(actual.grid_impulse[:, 2], 0)
        np.testing.assert_array_equal(actual.grid_velocity[:, 2], 0)
        assert np.any(actual.impulse)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_consecutive(nenv):
    consecutive(simulate, nenv)


@pytest.mark.simulator
def test_recoil():
    data = scene(1, 'single_support')
    data.grid_mass.fill(1)
    data.grid_momentum.fill(0)
    data.grid_momentum[0, 2] = [5, -10, 15]
    data.velocity.fill(0)
    data.inv_mass[0] = [1, 0, 1]
    data.point_valid[0] = [True, False, False]
    data.weights[0, 0] = [.5, .5]
    data.compliance.fill(0)
    actual = simulate(specialize(data), data)
    np.testing.assert_array_equal(actual.grid_impulse[0, 2], [-4, 8, -12])
    np.testing.assert_array_equal(actual.particle_impulse[0, 0], [2, -4, 6])
    np.testing.assert_array_equal(actual.reaction[0, 1], [2, -4, 6])


@pytest.mark.simulator
def test_grouped_tail():
    grouped(simulate, 2049)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is unoccupied (``mpm_grid_update.static.held``): no
    point shares an impulse with it. The reference had let its inverse mass overflow the effective inverse mass
    (zero impulse for every point on it); the kernel had multiplied its momentum by a reciprocal that overflows (inf
    and NaN velocities). The simulator case 'subnormal' checks the device (2026-12-28)."""
    data = _scene(np.float32, 7)
    # node 1, in the stencils of all four points, holds 2**-130 kg with momentum of a unit-scale velocity
    data['grid_mass'][:, 1] = 2.**-130
    data['grid_momentum'][:, 1] = np.float32(2.**-130) * np.float32([.5, -.25, 1])
    result = mpm_pbd_exchange(**data)
    np.testing.assert_array_equal(result.grid_impulse[:, 1], 0)
    np.testing.assert_array_equal(result.grid_velocity[:, 1], 0)
    assert not result.no_response.all()
    assert np.all(np.any(result.impulse, axis=-1)[~result.no_response])
    for field in result:
        assert np.isfinite(field).all()
