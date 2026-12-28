"""Exercise both physical ABIs against the reference and the force-free grid update.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_affine_transfer.reference import grid_to_particle, particle_to_grid
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update

ORIGIN = (-2, 1, 4)
STEP = (0.5, 2, 4)
SHAPE = (4, 3, 5)
SHEAR = ((1, -2, 3), (4, 0, 1), (-1, 2, -3))
ROTATION = ((0, -3, 2), (3, 0, -1), (-2, 1, 0))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def nodes(spacing=STEP):
    return np.array(list(np.ndindex(SHAPE))) * spacing + ORIGIN


def hats(point, spacing=STEP):
    for index, location in enumerate(nodes(spacing)):
        distance = location - point
        weight = 1.0
        for delta, width in zip(distance, np.broadcast_to(spacing, (3,)), strict=True):
            weight *= max(0, 1 - abs(delta) / width)
        if weight:
            yield index, weight, distance


def scatter(position, mass, velocity, affine, valid, spacing):
    expected = np.zeros((len(position), np.prod(SHAPE), 4))
    for env, particle in zip(*np.nonzero(valid & (mass > 0)), strict=True):
        point = position[env, particle]
        if np.any(point < ORIGIN) or np.any(point > nodes(spacing)[-1]):
            continue
        for index, weight, distance in hats(point, spacing):
            amount = weight * float(mass[env, particle])
            expected[env, index, 0] += amount
            for row in range(3):
                speed = float(velocity[env, particle, row])
                for axis in range(3):
                    speed += affine[env, particle, row, axis] * distance[axis]
                expected[env, index, row + 1] += amount * speed
    return expected.astype(position.dtype)


@pytest.mark.parametrize('spacing', [0.25, STEP])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_scatter(dtype, spacing, nenv):
    coords = np.array([[.25, .5, .75], [.75, .5, .25], [1.25, .5, .75], [3, 2, 4], [0, 0, 0]])
    position = np.tile(coords * spacing + ORIGIN, (nenv, 1, 1)).astype(dtype)
    mass = np.tile([2, 3, 1, 4, 5], (nenv, 1)).astype(dtype)
    mass[:, 0] += np.arange(nenv)
    velocity = np.arange(position.size, dtype=dtype).reshape(position.shape) % 31 - 15
    affine = np.tile(SHEAR, (*mass.shape, 1, 1)).astype(dtype)
    affine[:, 1] = ROTATION
    valid = np.ones_like(mass, bool)
    expected = scatter(position, mass, velocity, affine, valid, spacing)
    for order in (slice(None), slice(None, None, -1)):
        fields = [field[:, order] for field in (position, mass, velocity, affine, valid)]
        deposited, momentum = particle_to_grid(*fields, ORIGIN, spacing, SHAPE)
        check(deposited, expected[..., 0])
        check(momentum, expected[..., 1:])
        check(deposited.sum(axis=1), mass.sum(axis=1))
        check(momentum.sum(axis=1), (mass[..., None] * velocity).sum(axis=1))


@pytest.mark.parametrize('matrix', [np.zeros((3, 3)), SHEAR, ROTATION], ids=['constant', 'linear', 'rotation'])
@pytest.mark.parametrize('spacing', [2, STEP])
def test_affine_field(dtype, matrix, spacing):
    coords = np.array([[[.25, .75, .5], [1.75, 1.25, 3.5], [2.5, .5, 2.25]]])
    position = (ORIGIN + coords * spacing).astype(dtype)
    affine = np.tile(matrix, (1, 3, 1, 1)).astype(dtype)
    bias = np.array([2, -1, 4], dtype=dtype)
    velocity = position @ affine[0, 0].T + bias
    valid = np.ones((1, 3), bool)
    grid_mass = np.ones((1, np.prod(SHAPE)), dtype=dtype)
    field = (nodes(spacing) @ np.transpose(matrix) + bias).astype(dtype)[None]
    recovered, gradient = grid_to_particle(position, grid_mass, field, valid, ORIGIN, spacing, SHAPE)
    check(recovered, velocity)
    check(gradient, affine)
    mass, momentum = particle_to_grid(position, np.ones_like(valid, dtype), velocity, affine,
                                      valid, ORIGIN, spacing, SHAPE)
    check(momentum, mass[..., None] * field)
    updated = mpm_grid_update(mass, momentum, np.zeros_like(momentum), np.zeros(3, dtype), dtype(0))
    recovered, gradient = grid_to_particle(position, mass, updated, valid, ORIGIN, spacing, SHAPE)
    check(recovered, velocity)
    check(gradient, affine)


def local_fit(point, mass, field):
    normal = np.zeros((4, 4))
    rhs = np.zeros((4, 3))
    for index, weight, distance in hats(point):
        if mass[index] > 0:
            row = np.r_[1., distance]
            normal += weight * np.outer(row, row)
            rhs += weight * np.outer(row, field[index])
    return np.linalg.solve(normal, rhs).astype(point.dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_local_matrix(dtype, nenv):
    coords = np.array([[.25, .5, .75], [2.5, 1.5, 3.5]])
    position = np.tile(ORIGIN + coords * STEP, (nenv, 1, 1)).astype(dtype)
    valid = np.ones((nenv, 2), bool)
    field = np.random.default_rng(1010).integers(-16, 17, (nenv, np.prod(SHAPE), 3)).astype(dtype)
    mass = np.tile(np.arange(1, np.prod(SHAPE) + 1), (nenv, 1)).astype(dtype)
    for index, _, distance in hats(position[0, 1]):
        if distance.prod() < 0:
            mass[:, index] = 0
            field[:, index] = np.nan
    expected = np.array([[local_fit(point, mass[env], field[env]) for point in points]
                         for env, points in enumerate(position)])
    for order in (slice(None), slice(None, None, -1)):
        velocity, affine = grid_to_particle(position[order], mass[order], field[order], valid, ORIGIN, STEP, SHAPE)
        check(velocity, expected[order, :, 0])
        check(affine, expected[order, :, 1:].swapaxes(-1, -2))


@pytest.mark.parametrize('coords', [(0, .25, .5), (3, 2, 3.75), (3, 2, 4), (1.5, 1, 2.5)])
def test_boundary_rank(dtype, coords):
    position = np.array([[ORIGIN + np.array(coords) * STEP]], dtype=dtype)
    valid = np.ones((1, 1), bool)
    field = (nodes() @ np.transpose(SHEAR)).astype(dtype)[None]
    mass = np.ones(field.shape[:2], dtype=dtype)
    velocity, affine = grid_to_particle(position, mass, field, valid, ORIGIN, STEP, SHAPE)
    check(velocity, position @ np.array(SHEAR, dtype).T)
    observable = np.remainder(coords, 1) != 0
    check(affine, (np.array(SHEAR, dtype) * observable)[None, None])


@pytest.mark.parametrize('count', [0, 1, 2, 4])
def test_partial_support(dtype, count):
    position = np.array([[ORIGIN + np.array(STEP) * .25]], dtype=dtype)
    valid = np.ones((1, 1), bool)
    mass = np.zeros((1, np.prod(SHAPE)), dtype=dtype)
    field = np.full((*mass.shape, 3), np.nan, dtype=dtype)
    matrix = np.array(SHEAR, dtype)
    for index in [0, 1, 5, 6][:count]:
        mass[0, index] = 2
        field[0, index] = matrix @ nodes()[index]
    with np.errstate(all='raise'):
        velocity, affine = grid_to_particle(position, mass, field, valid, ORIGIN, STEP, SHAPE)
    observable = np.array([False, count == 4, count >= 2])
    projected = np.where(observable, position, np.array(ORIGIN, dtype))
    check(velocity, projected @ matrix.T if count else np.zeros_like(position))
    check(affine, (matrix * observable)[None, None])


@pytest.mark.parametrize('empty', [False, True])
def test_inactive(dtype, empty):
    position = np.array([[[-2.125, 1, 4], [-.25, 1, 4], [np.nan] * 3, ORIGIN]], dtype=dtype)
    valid = np.array([[True, True, False, True]])
    mass = np.array([[1, 1, np.nan, 0]], dtype=dtype)
    if empty:
        position, valid, mass = position[:, :0], valid[:, :0], mass[:, :0]
    velocity = np.full_like(position, np.nan)
    affine = np.full((*position.shape, 3), np.nan, dtype=dtype)
    with np.errstate(all='raise'):
        deposited, momentum = particle_to_grid(position, mass, velocity, affine, valid, ORIGIN, STEP, SHAPE)
        check(deposited, np.zeros((1, np.prod(SHAPE)), dtype=dtype))
        check(momentum, np.zeros((*deposited.shape, 3), dtype=dtype))
        recovered, gradient = grid_to_particle(position, np.ones_like(deposited), np.ones_like(momentum),
                                               valid, ORIGIN, STEP, SHAPE)
    expected = np.zeros_like(position)
    expected[:, 3:] = 1
    check(recovered, expected)
    check(gradient, np.zeros_like(affine))


def test_repeat_with_invalid_slot(dtype):
    position = np.array([[[-1.75, 2, 6], [-1.75, 2, 6]]], dtype=dtype)
    valid = np.array([[True, False]])
    mass = np.array([[8, 9]], dtype=dtype)
    velocity = np.array([[[2, -1, 3], [np.nan] * 3]], dtype=dtype)
    affine = np.zeros((*position.shape, 3), dtype=dtype)
    affine[0, 1] = np.nan
    args = position, mass, velocity, affine, valid, ORIGIN, STEP, SHAPE
    deposited, momentum = particle_to_grid(*args)
    field = np.broadcast_to(velocity[:, :1], momentum.shape)
    recovered, gradient = grid_to_particle(position, deposited, field, valid, ORIGIN, STEP, SHAPE)
    check(recovered, np.array([[[2, -1, 3], [0, 0, 0]]], dtype=dtype))
    check(gradient, np.zeros_like(affine))
    valid[:] = False
    empty, cleared = particle_to_grid(*args)
    check(empty, np.zeros_like(deposited))
    check(cleared, np.zeros_like(momentum))
    check(deposited.sum(axis=1), mass[:, 0])
    check(momentum, deposited[..., None] * field)


KERNEL_ORIGIN = np.array([-1, 2, -3], np.float32)
KERNEL_STEP = np.array([.5, 2, 1], np.float32)
KERNEL_SHAPE = (3, 2, 2)
NODES = np.array(list(np.ndindex(KERNEL_SHAPE)), np.float32)
FIT = ('plane', 'diagonal', 'single', 'missing', 'tetrahedron')
ROUND_TRIP = ('shared', 'linear', 'rotation', 'boundary', 'inactive', 'empty', 'random', 'bad_env', 'masked',
              'subnormal')
TINY = np.finfo(np.float32).tiny


def _stencil(coords):
    hats = np.maximum(1 - np.abs(coords[:, :, None, :] - NODES), 0).prod(axis=-1)
    index = np.argsort(-hats, axis=-1, kind='stable')[..., :8].astype(np.int32)
    weight = np.take_along_axis(hats, index, axis=-1)
    enabled = weight > 0
    index[~enabled] = -17
    weight[~enabled] = np.nan
    return index, weight, enabled


def _case(case, nenv):
    rng = np.random.default_rng(110)
    coords = np.tile(np.array([[.25, .5, .75], [.75, .25, .5], [1.5, .5, .25],
                               [.5, .75, .5], [1.25, .25, .75]], np.float32), (nenv, 1, 1))
    mass = rng.integers(1, 6, size=coords.shape[:2]).astype(np.float32)
    valid = np.ones_like(mass, bool)
    velocity = rng.uniform(-1, 1, coords.shape).astype(np.float32)
    affine = rng.uniform(-1, 1, (*coords.shape, 3)).astype(np.float32)
    if case in FIT:
        coords[:] = .5
    elif case == 'boundary':
        coords[:] = [[0, 0, 0], [2, 1, 1], [1, .25, .75], [.5, 1, 0], [1.5, .5, 1]]
    elif case == 'inactive':
        valid[:, 0] = False
        coords[:, 0] = np.nan
        coords[:, 1, 0] = -.125
        coords[:, 2, 2] = 1.125
        mass[:, 3] = -1
        velocity[:, :4] = np.nan
        affine[:, :4] = np.nan
    elif case == 'empty':
        mass.fill(0)
    elif case == 'random':
        coords[:] = rng.uniform(.125, .875, coords.shape)
        coords[:, 2:, 0] += 1
        mass[:] = rng.uniform(.1, 2, mass.shape)
    elif case == 'bad_env':
        velocity[-1, 0, 1] = np.nan
    elif case == 'subnormal':
        # light particles 2**-12 cells past node 0 on every axis: node (1, 1, 1) gets weights 2**-36 of masses
        # 2**-100 to 5 * 2**-100 kg, a subnormal mass below 2**-131 kg
        coords[:] = 2.**-12
        mass *= np.float32(2.**-100)
    elif case == 'masked':
        coords[:, 1:] = [[0, 0, 0], [1, .5, .5], [1.5, 1, 0], [2, 1, 1]]
        valid[:, 0] = False
        mass[:, 0] = np.inf
        velocity[:, 0] = np.nan
        affine[:, 0] = np.nan
    position = KERNEL_ORIGIN + KERNEL_STEP * coords
    if case in ('linear', 'rotation'):
        affine[:] = [[1, 2, -1], [-.5, 1, 0], [2, 0, 1]] if case == 'linear' else [[0, -1, 2], [1, 0, 0], [-2, 0, 0]]
        velocity = np.einsum('epij,epj->epi', affine, position - KERNEL_ORIGIN) + velocity[:, :1]
    index, weight, neighbors = _stencil((position - KERNEL_ORIGIN) / KERNEL_STEP)
    if case == 'masked':
        index[~neighbors] = 0
        weight[~neighbors] = 17
        neighbors[:, 1, -1] = True
        weight[:, 1, -1] = 0
        index[:, 1, -1] = -81
    data = SimpleNamespace(nenv=nenv, particle_position=position, particle_valid=valid, node_index=index,
                           weight=weight, neighbor_valid=neighbors, particle_mass=mass, particle_velocity=velocity,
                           particle_affine=affine)
    if case in FIT:
        support = {'plane': [0, 1, 6, 7], 'diagonal': [0, 7], 'single': [5], 'missing': [],
                   'tetrahedron': [0, 1, 2, 4]}[case]
        grid_mass = np.zeros((nenv, len(NODES)), np.float32)
        grid_mass[:, support] = 2
        grid_velocity = rng.uniform(-1, 1, (*grid_mass.shape, 3)).astype(np.float32)
        grid_velocity[grid_mass == 0] = np.inf
        data.grid_mass, data.grid_velocity = grid_mass, grid_velocity
        outputs = ()
    else:
        grid_mass, momentum = particle_to_grid(position, mass, velocity, affine, valid, KERNEL_ORIGIN, KERNEL_STEP,
                                               KERNEL_SHAPE)
        grid_velocity = mpm_grid_update(grid_mass, momentum, np.zeros_like(momentum), np.zeros(3, np.float32), 0.)
        outputs = grid_mass, momentum, grid_velocity
    recovered = grid_to_particle(position, grid_mass, grid_velocity, valid, KERNEL_ORIGIN, KERNEL_STEP, KERNEL_SHAPE)
    return data, (*outputs, *recovered)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): velocity 0
    from the grid update, and the fit leaves it out as a node of no mass. The kernel multiplied its momentum by a
    reciprocal that overflows (an infinite grid velocity, sampled into the particles); the kernel case 'subnormal'
    checks the device (2026-12-28)."""
    data, (grid_mass, _, grid_velocity, velocity, affine) = _case('subnormal', 3)
    subnormal = (grid_mass > 0) & (grid_mass <= TINY)
    assert subnormal.sum() == 3
    np.testing.assert_array_equal(grid_velocity[subnormal], 0)
    emptied = np.where(subnormal, 0, grid_mass)
    fit = grid_to_particle(data.particle_position, emptied, grid_velocity, data.particle_valid, KERNEL_ORIGIN,
                           KERNEL_STEP, KERNEL_SHAPE)
    check(velocity, fit[0])
    check(affine, fit[1])
    assert np.isfinite(velocity).all() and np.isfinite(affine).all()


def _compare(name, actual, expected, inactive):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    for classify in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(classify(actual), classify(expected))
    np.testing.assert_array_equal(actual[inactive], expected[inactive], strict=True)
    finite = np.isfinite(expected)
    ratio = np.zeros(expected.shape, np.float64)
    target = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    env, *component = np.unravel_index(ratio.argmax(), ratio.shape)
    message = f'{name} ratio={ratio.max():.12g} env={env} component={tuple(map(int, component))}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, message


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ROUND_TRIP + FIT)
def test_transfer(level, nenv, case, tmp_path, monkeypatch):
    from neuron_sim.mpm.core.mpm_affine_transfer import kernel as transfer
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    data, expected = _case(case, nenv)
    model = transfer.Grid(data.particle_valid.shape[1], KERNEL_ORIGIN, KERNEL_STEP, KERNEL_SHAPE)
    kernel = transfer.build(model, reconstruct=case in FIT)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == len(kernel.reads) + len(kernel.writes)
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == 'level1':
            with simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            from tests.support.compiled import compile_trn2

            folder = tmp_path / str(batch)
            folder.mkdir()
            neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        batches.append(result)
    assert len(batches) == (nenv + 127) // 128
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        physical = np.concatenate(parts).reshape(-1, *target.shape[1:])
        assert len(physical) == 128 * len(batches)
        padding = physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
        if name.startswith('grid_'):
            inactive = expected[0] == 0
        else:
            inactive = ~data.particle_valid | ~np.any(data.neighbor_valid, axis=-1)
            if case in ('empty', 'missing') or (case == 'single' and name == 'particle_affine_new'):
                inactive[:] = True
        _compare(name, physical[:nenv], target, inactive)
        if case in ('linear', 'rotation') and name in ('particle_velocity_new', 'particle_affine_new'):
            _compare(name + '_analytic', physical[:nenv], getattr(data, name.removesuffix('_new')), inactive)
