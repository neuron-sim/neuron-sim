"""Independent particle loops and center-of-mass contact reference.

The kernel cases compare both execution levels with the float32 reference transfer.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_multimaterial.reference import mpm_multimaterial


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference(mass, velocity, material, node_index, weight, normal, friction, particle_valid, neighbor_valid):
    nenv, count = mass.shape
    shape = (nenv, normal.shape[-2], 2)
    axes = np.broadcast_to(normal, (*shape[:2], 3)).astype(float)
    coefficients = np.broadcast_to(friction, shape[:2]).astype(float)
    total = np.zeros(shape)
    incoming = np.zeros((*shape, 3))
    delta = np.zeros_like(incoming)
    outgoing = np.zeros_like(incoming)
    result = np.zeros_like(velocity, dtype=float)
    for env in range(nenv):
        links = []
        for particle in range(count):
            if not particle_valid[env, particle] or mass[env, particle] <= 0:
                continue
            for slot in range(weight.shape[-1]):
                key = env, particle, slot
                value = float(weight[key])
                if not neighbor_valid[key] or value <= 0:
                    continue
                target = env, node_index[key], material[env, particle]
                amount = float(mass[env, particle]) * value
                total[target] += amount
                incoming[target] += velocity[env, particle].astype(float) * amount
                links.append((particle, target, value))
        for node in range(shape[1]):
            pair = env, node
            left, right = total[pair]
            for phase in range(2):
                if total[pair][phase]:
                    outgoing[pair][phase] = incoming[pair][phase] / total[pair][phase]
            if not left or not right or not axes[pair].any():
                continue
            direction = axes[pair] / np.linalg.norm(axes[pair])
            difference = outgoing[pair][1] - outgoing[pair][0]
            rate = difference @ direction
            if rate >= 0:
                continue
            slide = difference - rate * direction
            length = np.linalg.norm(slide)
            residual = max(0, length + coefficients[pair] * rate)
            slip = slide * (residual / length) if length else slide
            center = incoming[pair].sum(axis=0) / (left + right)
            outgoing[pair][0] = center - right / (left + right) * slip
            outgoing[pair][1] = center + left / (left + right) * slip
            delta[pair] = outgoing[pair] * total[pair][:, None] - incoming[pair]
        for particle, target, value in links:
            result[env, particle] += value * outgoing[target]
    return total, incoming, delta, outgoing, result


def check(args):
    expected = reference(*args)
    with np.errstate(all='raise'):
        actual = mpm_multimaterial(*args)
    peak = 0.0

    def compare(value, target, scale):
        nonlocal peak
        if args[0].dtype == np.float64:
            np.testing.assert_array_equal(value, target)
        else:
            bound = 16 * np.finfo(np.float32).eps * (scale + 1)
            ratio = np.abs(value.astype(float) - target) / bound
            assert np.all(ratio <= 1), ratio.max()
            peak = max(peak, ratio.max(initial=0))

    for value, target in zip(actual, expected, strict=True):
        assert value.dtype == args[0].dtype and value.shape == target.shape
        compare(value, target, abs(target))
    mass, momentum, impulse, grid, particles = actual
    np.testing.assert_array_equal(impulse[:, :, 0], -impulse[:, :, 1])
    inactive = ~expected[2].any(axis=(-1, -2))
    assert not impulse[inactive].any()
    assert not grid[expected[0] == 0].any()
    assert not particles[~args[7] | (args[0] == 0)].any()
    final = mass.astype(float)[..., None] * grid
    compare(final - momentum - impulse, 0, abs(expected[1]) + abs(expected[2]) + abs(expected[1] + expected[2]))
    return actual


@pytest.mark.parametrize('relative,friction,transfer', [
    pytest.param((-2, 4, 0), 1, (0, 0, 0), id='separating'),
    pytest.param((0, 3, 4), 2, (0, 0, 0), id='tangent'),
    pytest.param((0, 0, 0), 1, (0, 0, 0), id='comoving'),
    pytest.param((4, 0, 0), 1, (3, 0, 0), id='head-on'),
    pytest.param((4, 3, -4), 0, (3, 0, 0), id='frictionless'),
    pytest.param((4, 3, -4), 0.625, (3, 1.125, -1.5), id='slide'),
    pytest.param((4, 3, -4), 1.25, (3, 2.25, -3), id='threshold'),
    pytest.param((4, 3, -4), 2, (3, 2.25, -3), id='stick'),
])
def test_pair(dtype, relative, friction, transfer):
    mass = np.array([[3, 1]], dtype)
    velocity = np.array([[[1, -2, 3], [1, -2, 3]]], dtype)
    velocity[0, 1] += relative
    args = (mass, velocity, np.array([[1, 0]]), np.zeros((1, 2, 1), int), np.ones((1, 2, 1), dtype),
            np.array([[7, 0, 0]], dtype), friction, mass > 0, np.ones((1, 2, 1), bool))
    _, _, impulse, _, result = check(args)
    np.testing.assert_array_equal(impulse[0, 0, 1], transfer)
    np.testing.assert_array_equal(result[0, 0], velocity[0, 0] + np.array(transfer) / 3)
    np.testing.assert_array_equal(result[0, 1], velocity[0, 1] - transfer)


def shared(dtype, nenv):
    rng = np.random.default_rng(1701)
    mass = np.ones((nenv, 4), dtype)
    velocity = rng.integers(-5, 6, (nenv, 4, 3)).astype(dtype)
    material = np.tile([0, 1, 0, 1], (nenv, 1))
    node = np.tile([[0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]], (nenv, 1, 1))
    weight = np.tile(np.array([[.25, .5, .25], [.25, .25, .5], [.25, .5, .25], [.75, .125, .125]], dtype),
                     (nenv, 1, 1))
    normal = np.tile(np.array([[0, -2, 0], [0, 0, 1], [0, 0, 0]], dtype), (nenv, 1, 1))
    normal[1::2] *= -1
    return mass, velocity, material, node, weight, normal, 0, mass > 0, weight > 0


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('single', [False, True])
def test_shared_nodes(dtype, nenv, single):
    args = shared(dtype, nenv)
    if single:
        args[2].fill(1)
    mass, _, impulse, _, result = check(args)
    if single:
        assert not mass[..., 0].any() and not impulse.any()
    np.testing.assert_array_equal(result.sum(axis=1), args[1].sum(axis=1))


def test_partial_overlap(dtype):
    mass = np.ones((1, 2), dtype)
    velocity = np.array([[[3, 4, 0], [0, 0, 0]]], dtype)
    node = np.array([[[0, 1], [1, 2]]])
    weight = np.full(node.shape, .5, dtype)
    normal = np.array([[1, 0, 0], [3, 4, 0], [-1, 0, 0]], dtype)
    args = mass, velocity, np.array([[0, 1]]), node, weight, normal, 1, mass > 0, weight > 0
    _, _, impulse, _, result = check(args)
    assert not impulse[:, [0, 2]].any()
    np.testing.assert_array_equal(result[0], [[2.25, 3, 0], [.75, 1, 0]])


def test_empty_and_masked(dtype):
    args = shared(dtype, 7)
    mass, velocity, material, node, weight, normal, _, valid, enabled = args
    valid[:, 0] = False
    mass[:, 1] = 0
    material[:, :2] = -1
    velocity[:, :2] = np.nan
    enabled[:, 2, 0] = False
    weight[:, 3, 0] = 0
    node[:, :, 0] = -1
    normal.fill(0)
    valid[0] = False
    grid_mass, _, impulse, _, result = check(args)
    assert not grid_mass[0].any() and not impulse.any()
    assert not result[:, :2].any()


@pytest.mark.parametrize('field,bad', [(2, -1), (2, 2), (3, -1), (3, 3)])
def test_active_index(dtype, field, bad):
    args = shared(dtype, 1)
    args[field].flat[0] = bad
    with pytest.raises(IndexError):
        mpm_multimaterial(*args)


def test_oblique_float32():
    rng = np.random.default_rng(17)
    args = list(shared(np.float32, 129))
    args[0][:] = rng.uniform(.2, 3, args[0].shape)
    args[5][:] = rng.normal(size=args[5].shape)
    args[6] = rng.random((129, 3), dtype=np.float32)
    check(args)


def _frame(nenv, case):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    data = SimpleNamespace(
        nenv=nenv, mass=batch([3, 1, 2, .5]),
        velocity=batch([[4, 3, -4], [0, 0, 0], [1, -1, 2], [-1, 2, 1]]),
        material=batch([0, 1, 0, 1], np.int32),
        node_index=batch([[0, 1], [0, 2], [1, 1], [2, 1]], np.int32),
        weight=batch([[.75, .25], [.75, .25], [.5, .25], [.5, .5]]),
        normal=batch([[2, 0, 0], [0, -1, 0], [0, 0, 1]]), friction=batch([.625, .5, 1]),
        particle_valid=batch([1, 1, 1, 1], bool), neighbor_valid=np.ones((nenv, 4, 2), bool))
    data.velocity[:, 0, 1] += np.arange(nenv, dtype=np.float32) / 128
    if case == 'separate':
        data.normal *= -1
    elif case == 'stick':
        data.friction[:] = 4
    elif case == 'smooth':
        data.friction[:] = 0
    elif case == 'empty_phase':
        data.material[:] = np.arange(nenv)[:, None] % 2
        data.node_index[:] %= 2
    elif case == 'no_normal':
        data.normal[:] = 0
    elif case == 'disabled':
        data.mass[:, 1:3] = [0, -1]
        data.particle_valid[:, 3] = False
        data.material[:, 1:] = -9
        data.velocity[:, 1:] = np.nan
        data.neighbor_valid[:, 0, 0] = False
        data.node_index[:, 0, 0] = -1
        data.weight[:, 0, 0] = np.nan
    elif case == 'subnormal':
        # node 2 holds a subnormal phase 0 (a subnormal weight, 2**-139 kg) and phase 1 (a 2**-100 kg particle at
        # weight 2**-40, 2**-141 kg) closing on each other: both absent (mpm_grid_update.static.held), velocity 0,
        # no contact. The kernel's reciprocal of them overflowed to inf grid and particle velocities (2026-12-28).
        data.node_index[:, 1:] = [[0, 1], [1, 2], [2, 1]]
        data.weight[:, 2:] = [[.5, 2.**-140], [2.**-40, .5]]
        data.mass[:, 3] = 2.**-100
        data.velocity[:, 2:] = [[1, 0, 0], [-1, 0, 0]]
        data.normal[:, 2] = [1, 0, 0]
    elif case == 'oblique':
        rng = np.random.default_rng(117)
        data.normal[:] = rng.normal(size=data.normal.shape)
        data.node_index[:] = rng.integers(3, size=data.node_index.shape)
        data.material[:] = rng.integers(2, size=data.material.shape)
        data.weight[:] = rng.uniform(-.1, .9, size=data.weight.shape)
        data.velocity[:] = rng.uniform(-2, 2, size=data.velocity.shape)
        data.friction[:] = rng.random(size=data.friction.shape)
    return data


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda program, args, label: program.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def compiled(program, args, label):
        folder = tmp_path / label
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _check(program, launch, data, frame):
    from neuron_sim.mpm.material.mpm_multimaterial.kernel import BINDING

    batches = [launch(program, args, f'{frame}-{index}') for index, args in enumerate(program.batches(data))]
    assert len(batches) == (data.nenv + 127) // 128
    expected = mpm_multimaterial(*(getattr(data, name) for name in BINDING.reads))
    actual = []
    peak = 0.

    def compare(value, reference, scale):
        nonlocal peak
        bound = 16 * np.finfo(np.float32).eps * (scale.astype(float) + 1)
        ratio = np.abs(value.astype(float) - reference) / bound
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max())

    for parts, target in zip(zip(*batches, strict=True), expected, strict=True):
        physical = np.concatenate(parts)
        assert physical.dtype == target.dtype == np.float32
        assert physical.shape[:2] == (128 * len(batches), 1)
        values = physical.reshape(len(physical), *target.shape[1:])
        padding = values[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(values[0], padding.shape))
        actual.append(values[:data.nenv])
        compare(actual[-1], target, abs(target))
    mass, momentum, impulse, grid, particles = actual
    np.testing.assert_array_equal(impulse[:, :, 0], -impulse[:, :, 1])
    inactive = ~expected[2].any(axis=(-1, -2))
    assert not impulse[inactive].view(np.uint32).any()
    assert not grid[expected[0] == 0].view(np.uint32).any()
    supported = data.particle_valid & (data.mass > 0) & (data.neighbor_valid & (data.weight > 0)).any(axis=-1)
    assert not particles[~supported].view(np.uint32).any()
    residual = mass.astype(float)[..., None] * grid - momentum - impulse
    compare(residual, 0, abs(expected[1]) + abs(expected[2]) + abs(expected[1] + expected[2]))
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', [
    ('slide', 1), ('separate', 7), ('stick', 7), ('smooth', 1), ('empty_phase', 7),
    ('no_normal', 1), ('disabled', 7), ('oblique', 129), ('rebind', 7), ('subnormal', 2),
])
def test_transfer(launch, case, nenv):
    from neuron_sim.mpm.material.mpm_multimaterial.kernel import build

    program = build(nparticle=4, nnode=3, nneighbor=2)
    data = _frame(nenv, case)
    before = _check(program, launch, data, 'before')
    if case == 'subnormal':
        for value in before:
            assert np.isfinite(value).all()
        np.testing.assert_array_equal(before[3][:, 2], 0)
        np.testing.assert_array_equal(before[2][:, 2], 0)
    if case == 'slide':
        assert before[2][0, 0, 1, 0] > 0
        assert before[2][0, 0, 1, 1] > 0
    if case == 'rebind':
        data.material[3, 0] = 1
        data.node_index[3, 1] = [2, 1]
        data.weight[3, 2] = [0, -.25]
        data.neighbor_valid[3, 3, 1] = False
        data.particle_valid[3, 1] = False
        after = _check(program, launch, data, 'after')
        for left, right in zip(before, after, strict=True):
            changed = (left != right).reshape(nenv, -1).any(axis=1)
            np.testing.assert_array_equal(changed, np.arange(nenv) == 3)


def _pair():
    return SimpleNamespace(nenv=1, mass=np.array([[3, 1]], np.float32),
                           velocity=np.array([[[4, 0, 0], [0, 0, 0]]], np.float32),
                           material=np.array([[0, 1]], np.int32), node_index=np.zeros((1, 2, 1), np.int32),
                           weight=np.ones((1, 2, 1), np.float32), normal=np.array([[[1, 0, 0]]], np.float32),
                           friction=np.ones((1, 1), np.float32), particle_valid=np.ones((1, 2), bool),
                           neighbor_valid=np.ones((1, 2, 1), bool))


@pytest.mark.simulator
def test_head_on(launch):
    from neuron_sim.mpm.material.mpm_multimaterial.kernel import build

    program = build(nparticle=2, nnode=1, nneighbor=1)
    data = _pair()
    _, _, impulse, _, particles = _check(program, launch, data, 'pair')
    bound = 16 * np.finfo(np.float32).eps * (3 + 1)
    assert np.all(np.abs(impulse[0, 0, :, 0] - [-3, 3]) <= bound)
    assert np.all(np.abs(particles[0, :, 0] - 3) <= bound)


@pytest.mark.simulator
@pytest.mark.parametrize('normal,friction,transfer', [
    pytest.param([1, 0, 0], .5, [1, .3, .4], id='limited-slip'),
    pytest.param([1, 0, 0], 2.5, [1, 1.5, 2], id='stick-threshold'),
    pytest.param([0, 2, 0], 0, [0, 1.5, 0], id='y-normal'),
    pytest.param([0, 0, 4], 0, [0, 0, 2], id='z-normal'),
    pytest.param([-1, 0, 0], 4, [0, 0, 0], id='receding'),
    pytest.param([0, 4, -3], 4, [0, 0, 0], id='grazing'),
])
def test_equal_mass_contact(launch, normal, friction, transfer):
    from neuron_sim.mpm.material.mpm_multimaterial.kernel import build

    data = _pair()
    data.mass[:] = 1
    data.velocity[0, 0] = [2, 3, 4]
    data.normal[:] = normal
    data.friction[:] = friction
    program = build(nparticle=2, nnode=1, nneighbor=1)
    _, _, impulse, _, particles = _check(program, launch, data, 'contact')
    expected = np.array(transfer)
    bound = 16 * np.finfo(np.float32).eps * (abs(expected) + 1)
    assert np.all(abs(impulse[0, 0, 1] - expected) <= bound)
    assert np.all(abs(particles[0, 1] - expected) <= bound)


@pytest.mark.simulator
def test_duplicate_weights(launch):
    from neuron_sim.mpm.material.mpm_multimaterial.kernel import build

    data = _frame(1, 'slide')
    data.node_index[:] = 2
    data.weight[:] = [[.125, .375], [.5, 1], [0, -1], [0, 0]]
    data.normal[:] = [1, 0, 0]
    data.friction[:] = 0
    program = build(nparticle=4, nnode=3, nneighbor=2)
    mass, _, _, _, particles = _check(program, launch, data, 'duplicates')
    np.testing.assert_array_equal(mass[0, 2], [1.5, 1.5])
    expected = np.array([[1, 1.5, -2], [3, 0, 0]])
    assert np.all(abs(particles[0, :2] - expected) <= 16 * np.finfo(np.float32).eps * (abs(expected) + 1))


@pytest.mark.simulator
def test_empty_grid(launch):
    from neuron_sim.mpm.material.mpm_multimaterial.kernel import build

    data = _frame(7, 'disabled')
    data.neighbor_valid[:] = False
    data.node_index[:] = -1
    data.velocity[:] = np.nan
    program = build(nparticle=4, nnode=3, nneighbor=2)
    for field in _check(program, launch, data, 'empty'):
        assert not field.view(np.uint32).any()


def test_reference_subnormal_phase_mass():
    """A phase whose node mass is at or below the smallest normal number is absent
    (``mpm_grid_update.static.held``): velocity 0 and no contact, though the two phases close on each other."""
    data = _frame(2, 'subnormal')
    names = ('mass', 'velocity', 'material', 'node_index', 'weight', 'normal', 'friction', 'particle_valid',
             'neighbor_valid')
    grid_mass, momentum, impulse, grid, particles = mpm_multimaterial(*(getattr(data, name) for name in names))
    assert ((grid_mass[:, 2] > 0) & (grid_mass[:, 2] <= np.finfo(np.float32).tiny)).all()
    assert (momentum[:, 2, :, 0] != 0).all()
    np.testing.assert_array_equal(grid[:, 2], 0)
    np.testing.assert_array_equal(impulse[:, 2], 0)
    np.testing.assert_array_equal(particles[:, 3], .5 * grid[:, 1, 1])
