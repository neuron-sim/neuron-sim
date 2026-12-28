"""Analytic fields and independent joint least squares for partial MPM support.

The kernel cases compare runtime local fits on the simulator and one replayed trn2 program.
"""

import subprocess
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_domain_transfer.reference import TRUNCATED, run
from neuron_sim.mpm.core.mpm_gradient_fit.reference import mpm_gradient_fit
from tests.support.chip_probe import resources

GRADIENT = np.array([[1, -2, 3], [0, 2, 1], [-1, 1, 0]]) / 4
OLD = np.array([[1, 0, 0.5], [0.25, 1, 0], [0, -0.5, 2]])
SHIFT = np.array([0.5, -1, 1.5])
CUBE = np.indices((2, 2, 2)).reshape(3, -1).T


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert actual.shape == np.shape(expected)
    expected = np.asarray(expected, np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def scene(dtype, points=CUBE):
    grid = np.array(points, dtype=dtype).reshape(1, -1, 3)
    count = grid.shape[1]
    return dict(position=np.array([[[0.25, 0.5, 0.75]]], dtype), grid_position=grid,
                grid_velocity=(grid @ GRADIENT.T + SHIFT).astype(dtype), node_index=np.arange(count)[None, None],
                weight=np.arange(1, count + 1, dtype=dtype)[None, None],
                deformation_gradient=OLD.astype(dtype)[None, None],
                dt=0.125, particle_valid=np.ones((1, 1), bool), neighbor_valid=np.ones((1, 1, count), bool))


@pytest.mark.parametrize('constant', [True, False])
def test_truncated(dtype, constant):
    data = scene(dtype)
    data['position'][0, 0] = [-0.125, 0.25, 0.5]
    support = run(data['position'], np.ones((1, 1), dtype), np.zeros_like(data['position']),
                  data['particle_valid'], (0, 0, 0), 1, (2, 2, 2), 0)
    np.testing.assert_array_equal(support.status, [[TRUNCATED]])
    data.update(node_index=support.node_index, weight=support.weight, neighbor_valid=support.neighbor_valid.copy())
    data['neighbor_valid'][support.node_index == 7] = False
    gradient = GRADIENT * (not constant)
    data['grid_velocity'][0] = SHIFT + CUBE @ gradient.T
    data['grid_velocity'][0, 7] = np.nan
    result = mpm_gradient_fit(**data)
    np.testing.assert_array_equal(result.neighbor_valid, (support.weight > 0) & (support.node_index != 7))
    np.testing.assert_array_equal(result.rank, [[3]])
    np.testing.assert_array_equal(result.valid, [[True]])
    reference_check(result.velocity, SHIFT + data['position'] @ gradient.T, dtype)
    reference_check(result.velocity_gradient[0, 0], gradient, dtype)
    reference_check(result.projector[0, 0], np.eye(3), dtype)
    reference_check(result.deformation_gradient[0, 0], OLD + data['dt'] * gradient @ OLD, dtype)
    reference_check(result.residual, [[0]], dtype)
    if constant:
        np.testing.assert_array_equal(result.velocity_gradient, 0)
        np.testing.assert_array_equal(result.deformation_gradient, data['deformation_gradient'])


def test_uncentered_counterexample(dtype):
    data = scene(dtype, np.eye(3).tolist() + [[0, 0, 0]])
    data['grid_velocity'][:] = SHIFT
    offset = data['grid_position'][0] - data['position'][0, 0]
    root = np.sqrt(data['weight'][0, 0, :, None])
    wrong = np.linalg.lstsq(root * offset, root * data['grid_velocity'][0], rcond=None)[0]
    assert np.linalg.norm(wrong) > 1
    result = mpm_gradient_fit(**data)
    np.testing.assert_array_equal(result.velocity_gradient, 0)
    np.testing.assert_array_equal(result.velocity[0, 0], SHIFT)


@pytest.mark.parametrize('points,projector,rank', [
    ([[1, 2, 3]], np.zeros((3, 3)), 0),
    ([[2, 1, 0]] * 4, np.zeros((3, 3)), 0),
    ([[0, 1, 0], [1, 1, 0]], np.diag([1, 0, 0]), 1),
    ([[0, 1, 0], [1, 2, -1], [2, 3, -2]], np.outer([1, 1, -1], [1, 1, -1]) / 3, 1),
    (CUBE[CUBE[:, 2] == 1], np.diag([1, 1, 0]), 2),
    ([[0, 0, 1], [1, 0, 2], [0, 1, 2], [1, 1, 3]], np.eye(3) - np.outer([1, 1, -1], [1, 1, -1]) / 3, 2),
])
def test_subspace(dtype, points, projector, rank):
    data = scene(dtype, points)
    result = mpm_gradient_fit(**data)
    np.testing.assert_array_equal(result.rank, [[rank]])
    np.testing.assert_array_equal(result.valid, [[True]])
    slope = GRADIENT @ projector
    anchor = np.asarray(points)[0]
    velocity = SHIFT + GRADIENT @ anchor + slope @ (data['position'][0, 0] - anchor)
    reference_check(result.projector[0, 0], projector, dtype)
    reference_check(result.velocity_gradient[0, 0], slope, dtype)
    reference_check(result.velocity[0, 0], velocity, dtype)
    reference_check(result.deformation_gradient[0, 0], OLD + data['dt'] * slope @ OLD, dtype)
    reference_check(result.residual, [[0]], dtype)


@pytest.mark.parametrize('mode', ['empty', 'disabled', 'masked', 'zero'])
def test_no_support(dtype, mode):
    data = scene(dtype, [] if mode == 'empty' else CUBE)
    data['node_index'][:] = -1
    data['grid_velocity'][:] = np.nan
    data['position'][:] = np.nan
    if mode == 'disabled':
        data['particle_valid'][:] = False
    if mode == 'masked':
        data['neighbor_valid'][:] = False
    if mode == 'zero':
        data['weight'][:] = 0
    result = mpm_gradient_fit(**data)
    for field in (result.neighbor_valid, result.valid, result.rank, result.velocity, result.projector,
                  result.velocity_gradient, result.residual):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.deformation_gradient, data['deformation_gradient'])


@pytest.mark.parametrize('index', [-1, 8])
def test_index(dtype, index):
    data = scene(dtype)
    data['node_index'][0, 0, 2] = index
    with pytest.raises(IndexError, match='outside grid'):
        mpm_gradient_fit(**data)


def test_mixed_support(dtype):
    data = scene(dtype)
    data['grid_position'][0, :, 2] *= np.finfo(dtype).eps ** 2
    data['grid_velocity'][0] = data['grid_position'][0] @ GRADIENT.T + SHIFT
    for name in ('position', 'weight', 'node_index', 'deformation_gradient', 'neighbor_valid', 'particle_valid'):
        data[name] = np.repeat(data[name], 4, axis=1)
    data['neighbor_valid'][0, 1, 2:] = False
    data['neighbor_valid'][0, 2, 1:] = False
    data['particle_valid'][0, 3] = False
    data['node_index'][0, 3] = -1
    result = mpm_gradient_fit(**data)
    np.testing.assert_array_equal(result.valid, [[True, True, True, False]])
    np.testing.assert_array_equal(result.rank, [[2, 1, 0, 0]])
    reference_check(result.projector[0], [np.diag([1, 1, 0]), np.diag([0, 0, 1]), np.zeros((3, 3)),
                                          np.zeros((3, 3))], dtype)
    np.testing.assert_array_equal(result.deformation_gradient[0, 2:], data['deformation_gradient'][0, 2:])
    np.testing.assert_array_equal(result.velocity[0, 2], SHIFT)
    np.testing.assert_array_equal(result.velocity[0, 3], 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_joint_lstsq(dtype, nenv):
    rng = np.random.default_rng(540)
    grid = np.broadcast_to(CUBE, (nenv, 8, 3)).astype(dtype)
    samples = rng.uniform(-0.5, 0.5, grid.shape).astype(dtype)
    position = rng.uniform(0, 1, (nenv, 2, 3)).astype(dtype)
    index = rng.permuted(np.tile(np.arange(8), (nenv, 2, 1)), axis=2)
    weight = rng.uniform(0.5, 2, index.shape).astype(dtype)
    mask = np.ones_like(index, bool)
    mask[:, 1, -1] = False
    weight[:, 0, 0] = 0
    old = np.broadcast_to(OLD, (nenv, 2, 3, 3)).astype(dtype)
    step = (np.arange(nenv) % 5).astype(dtype) / 32
    args = (position, grid, samples, index, weight, old, step, np.ones((nenv, 2), bool), mask)
    saved = [field.copy() for field in args]
    result = mpm_gradient_fit(*args)
    for field, original in zip(args, saved, strict=True):
        np.testing.assert_array_equal(field, original)
    np.testing.assert_array_equal(result.valid, np.ones((nenv, 2), bool), strict=True)
    np.testing.assert_array_equal(result.rank, np.full((nenv, 2), 3, np.int32), strict=True)
    np.testing.assert_array_equal(result.neighbor_valid, mask & (weight > 0), strict=True)
    np.testing.assert_array_equal(result.deformation_gradient[step == 0], old[step == 0])
    coefficients = np.empty((nenv, 2, 4, 3))
    residual = np.empty((nenv, 2))
    for env, particle in np.ndindex(nenv, 2):
        slots = slice(1, 8) if particle == 0 else slice(0, 7)
        nodes = index[env, particle, slots]
        distance = CUBE[nodes] - position[env, particle].astype(float)
        design = np.column_stack((np.ones(len(nodes)), distance))
        target = samples[env, nodes].astype(float)
        weights = weight[env, particle, slots].astype(float)
        root = np.sqrt(weights[:, None])
        basis, upper = np.linalg.qr(root * design)
        solution = np.linalg.solve(upper, basis.T @ (root * target))
        coefficients[env, particle] = solution
        error = np.sum((design @ solution - target) ** 2, axis=1)
        residual[env, particle] = np.sqrt(np.average(error, weights=weights))
    slope = coefficients[:, :, 1:].swapaxes(-1, -2)
    reference_check(result.velocity, coefficients[:, :, 0], dtype)
    reference_check(result.velocity_gradient, slope, dtype)
    reference_check(result.deformation_gradient, OLD + step[:, None, None, None] * (slope @ OLD), dtype)
    reference_check(result.residual, residual, dtype)


CASES = [('affine', 1), ('plane', 7), ('line', 7), ('empty', 1), ('boundary', 7), ('truncated', 7),
         ('noisy', 129), ('mixed', 129), ('subnormal', 7), ('underflow', 7), ('cell', 7)]
TINY = np.finfo(np.float32).tiny


def frame(case, nenv, unit=2.**-12):
    if case == 'cell':
        # the noisy fit on cells of ``unit`` m, particle 0 with slot weights 2**-106 next to its anchor's 1 and
        # particle 3 with weights 2**-53 times smaller on six of its slots: in units of the cell, particle 0's rank
        # cutoff squared is below the smallest normal float32 (no gradient support); particle 3's is normal, and the
        # relative cutoff leaves it the one direction of its two heavy slots. Before 2026-12-28 the floor was taken
        # in m**2, and gradual underflow gave particle 0 rank 0 or 1, differently on the two devices.
        data = frame('noisy', nenv)
        data.weight[:, 0, 1:] = 2.**-106
        data.weight[:, 3, 2:] *= 2.**-53
        for name in ('grid_position', 'position', 'grid_velocity'):
            setattr(data, name, getattr(data, name) * np.float32(unit))
        return data
    env = np.arange(nenv)
    grid = np.tile(np.array(list(product([0, 1], repeat=3)), np.float32), (nenv, 1, 1))
    index = np.tile(np.arange(8, dtype=np.int32), (nenv, 4, 1))
    weight = np.ones(index.shape, np.float32)
    neighbors = np.ones_like(index, bool)
    particles = np.ones((nenv, 4), bool)
    position = np.tile(np.array([[.25, .5, .75], [.5, 0, -.25], [1, 1, .5], [0, .75, .25]], np.float32),
                       (nenv, 1, 1))
    if case == 'plane':
        grid[:, :, 2] = grid[:, :, 0] + grid[:, :, 1]
    elif case == 'line':
        grid[:] = grid[:, :, :1] * [1, -2, 1]
    elif case == 'empty':
        particles[:, 0] = False
        neighbors[:, 1] = False
        weight[:, 2:] = -1
        index[:] = -17
        grid[:] = np.nan
        position[:] = np.nan
    elif case == 'boundary':
        neighbors[:, 0, 4:] = False
        neighbors[:, 1, :4] = False
        neighbors[:, 2, [3, 5, 6, 7]] = False
        neighbors[:, 3, 7] = False
        index[~neighbors] = 999
        weight[:] = [1, 2, 3, 2, 1, 2, 3, 2]
        grid += np.float32(1024)
        position += np.float32(1024)
    elif case == 'mixed':
        index[:, 0] = (index[:, 0] + env[:, None]) % 8
        neighbors[:, 1, 2:] = False
        index[:, 2] = 3
        particles[:, 3] = env % 2 == 0
        weight[:, 3, 1:4] = [0, -1, 0]
        index[:, 3, 1:4] = -31
        grid[::3, :, 2] *= 2.**-40
    matrix = np.tile(np.array([[.5, -.75, .25], [-.25, .5, 1], [.75, .25, -.5]], np.float32), (nenv, 1, 1))
    matrix[:, 1, 0] += (env % 19) / 32
    velocity = (grid - grid[:, :1]) @ matrix.swapaxes(1, 2) + np.array([.25, -.5, 1], np.float32)
    if case == 'noisy':
        rng = np.random.default_rng(154)
        velocity += rng.uniform(-.25, .25, velocity.shape).astype(np.float32)
        weight[:] = rng.uniform(.25, 1, weight.shape)
        position += rng.uniform(-.25, .25, position.shape).astype(np.float32)
    elif case == 'truncated':
        position[:, 0] = [-.125, .25, .5]
        support = run(position, np.ones_like(particles, np.float32), np.zeros_like(position), particles,
                      (0, 0, 0), 1, (2, 2, 2), 0)
        np.testing.assert_array_equal(support.status, TRUNCATED)
        inside = support.node_index >= 0
        index[:] = support.node_index[inside].reshape(index.shape)
        weight[:] = support.weight[inside].reshape(weight.shape)
        neighbors[:] = index != 7
        velocity[:, 7] = np.nan
    elif case == 'subnormal':
        # slot weights at or below the smallest normal float32 take no part: particle 0 keeps one slot, particle 1
        # none (the reciprocal of its largest weight overflowed)
        weight[:, 0, 1:] = 2.**-130
        weight[:, 1] = 2.**-140
    elif case == 'underflow':
        # normal slot weights 2**-110 on a 2**-10 m cell: squared singular values of 2**-130, below the smallest
        # normal float32, are unobserved (their reciprocals overflowed)
        weight[:, 0, 1:] = 2.**-110
        grid *= np.float32(2.**-10)
        position *= np.float32(2.**-10)
    old = np.tile(np.array([[1, .25, 0], [0, 1, -.5], [.25, 0, .75]], np.float32), (nenv, 4, 1, 1))
    step = ((env + 1) % 5).astype(np.float32) / 32
    old[:, :, 2, 1] = (env[:, None] % 11) / 16
    return SimpleNamespace(nenv=nenv, position=position, grid_position=grid, grid_velocity=velocity, node_index=index,
                           weight=weight, deformation_gradient=old, dt=step, particle_valid=particles,
                           neighbor_valid=neighbors)


@pytest.fixture(scope='module')
def leaf():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.core.mpm_gradient_fit.kernel import build

    kernel = build(nnode=8, nparticle=4, nneighbor=8)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    return kernel


def check(leaf, data, launch):
    expected = mpm_gradient_fit(*(getattr(data, name) for name in leaf.reads))
    batches = [launch(*args) for args in leaf.batches(data)]
    for name, chunks in zip(leaf.output_names, zip(*batches, strict=True), strict=True):
        target = getattr(expected, name)
        physical = np.concatenate(chunks).reshape(-1, *target.shape[1:])
        actual = physical[:data.nenv]
        tail = physical[data.nenv:]
        np.testing.assert_array_equal(tail, np.broadcast_to(actual[0], tail.shape))
        if target.dtype != np.float32:
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        assert actual.dtype == np.float32 and np.isfinite(actual).all()
        if name == 'deformation_gradient':
            fixed = (expected.rank == 0) | (data.dt[:, None] == 0)
            np.testing.assert_array_equal(actual[fixed].view(np.uint32), target[fixed].view(np.uint32))
        else:
            np.testing.assert_array_equal(actual[~expected.valid], 0.)
        ref = target.astype(np.float64)
        ratio = np.abs(actual - ref) / ((1 + np.abs(ref)) * (16 * np.finfo(np.float32).eps))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, actual[location], ref[location])
    return expected


@pytest.mark.simulator
@pytest.mark.parametrize('nodes,width', [(0, 8), (8, 0)])
def test_nki_zero_capacity(nodes, width):
    from neuron_sim.mpm.core.mpm_gradient_fit.kernel import build

    data = frame('empty', 7)
    data.grid_position = data.grid_position[:, :nodes]
    data.grid_velocity = data.grid_velocity[:, :nodes]
    for name in ('node_index', 'weight', 'neighbor_valid'):
        setattr(data, name, getattr(data, name)[:, :, :width])
    leaf = build(nnode=nodes, nparticle=4, nneighbor=width)
    check(leaf, data, leaf.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(leaf, case, nenv):
    from tests.support.kernel_contract_checks import simulator_only

    def simulate(*args):
        with simulator_only():
            return leaf.simulate_batch(*args)

    expected = check(leaf, frame(case, nenv), simulate)
    if case in ('affine', 'plane', 'line', 'empty'):
        np.testing.assert_array_equal(expected.rank, {'affine': 3, 'plane': 2, 'line': 1, 'empty': 0}[case])
    if case == 'noisy':
        assert np.all(expected.residual > 0)
    if case in ('subnormal', 'underflow'):
        np.testing.assert_array_equal(expected.rank[:, 0], 0)
        np.testing.assert_array_equal(expected.rank[:, 2:], 3)


@pytest.mark.parametrize('case', ['subnormal', 'underflow'])
def test_reference_subnormal_weight(case):
    """A slot weight, or a squared singular value of the weighted design, at or below the smallest normal float32
    takes no part: the device inverts the largest weight and the squared singular values, and their reciprocals
    overflow (inf and NaN fits, 2026-12-28; test_nki checks the device)."""
    data = frame(case, 7)
    result = mpm_gradient_fit(data.position, data.grid_position, data.grid_velocity, data.node_index, data.weight,
                              data.deformation_gradient, data.dt, data.particle_valid, data.neighbor_valid)
    if case == 'subnormal':
        np.testing.assert_array_equal(result.neighbor_valid[:, 0], np.broadcast_to(np.arange(8) == 0, (7, 8)))
        assert not result.valid[:, 1].any()
    else:
        assert result.neighbor_valid[:, 0].all()
    np.testing.assert_array_equal(result.rank[:, 0], 0)
    for field in result:
        assert np.isfinite(field).all()


def test_reference_cell_unit():
    """The rank decision is made in units of the stencil's reach, so it does not depend on the length unit: the
    'cell' case on 2**-12 m and on 1 m cells (every length a power of two apart, exact) gives the same ranks and
    the same velocity gradient. Particle 0, whose weights next to its anchor are 2**-106, has no gradient support
    (its rank cutoff squared would be subnormal); particles 1 and 2 keep rank 3, particle 3 rank 1."""
    results = []
    for unit in (2.**-12, 1.):
        data = frame('cell', 7, unit)
        results.append(mpm_gradient_fit(data.position, data.grid_position, data.grid_velocity, data.node_index,
                                        data.weight, data.deformation_gradient, data.dt, data.particle_valid,
                                        data.neighbor_valid))
    small, large = results
    np.testing.assert_array_equal(small.rank, large.rank)
    np.testing.assert_array_equal(small.rank[:, 0], 0)
    np.testing.assert_array_equal(small.rank[:, 1:], np.broadcast_to([3, 3, 1], (7, 3)))
    np.testing.assert_array_equal(small.projector, large.projector)
    np.testing.assert_array_equal(small.velocity_gradient, large.velocity_gradient)
    for field in small:
        assert np.isfinite(field).all()


@pytest.fixture(scope='module')
def compiled(leaf, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.compiled import namespace

    folder = tmp_path_factory.mktemp('gradient_fit')
    compiler = namespace()
    initial = frame('affine', 1)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](leaf.function, *next(leaf.batches(initial)),
                                                artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    check(leaf, initial, lambda *args: outputs)
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
    assert report['instructions']['DMA'] == 17
    assert compiler['instruction_counts'](folder)['GATHER'] == 6
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.writes))]

    def replay(*args):
        for name, array in zip(leaf.input_names, args, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(leaf, compiled, case, nenv):
    check(leaf, frame(case, nenv), compiled)
