"""Independent all-pairs volume and PIC matrices for two-level MPM.

The kernel cases compare physical NKI and compiled trn2 batches with the reference.
"""

from math import prod
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_grid_transfer import reference as mpm_grid_transfer
from neuron_sim.mpm.core.mpm_grid_transfer import reference as numpy_ref

ORIGIN = np.array([-2, 1, 4])
STEP = np.array([0.5, 1, 2])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, reference, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape
    assert np.isfinite(actual).all()
    if dtype == np.float64:
        np.testing.assert_array_equal(actual, reference)
        return 0
    ratio = np.abs(actual.astype(float) - reference) / ((np.abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
    peak = ratio.max(initial=0)
    assert peak <= 1
    return peak


def _centers(shape, step):
    return ORIGIN + np.array(list(np.ndindex(shape))).reshape(-1, 3) * step


def _reference(args, to_fine):
    mass, momentum, source_valid, target_valid, source, target, position, valid, _, _ = args
    source_step, target_step = (2 * STEP, STEP) if to_fine else (STEP, 2 * STEP)
    donors = _centers(source, source_step)
    receivers = _centers(target, target_step)
    lower = np.maximum(receivers[:, None] - target_step / 2, donors - source_step / 2)
    upper = np.minimum(receivers[:, None] + target_step / 2, donors + source_step / 2)
    volume = np.maximum(upper - lower, 0).prod(axis=-1)
    source_mask = source_valid.any(axis=1) if source_valid.ndim == 3 else source_valid
    target_mask = target_valid.any(axis=1) if target_valid.ndim == 3 else target_valid
    matrix = volume * target_mask[:, :, None] * (source_mask & (mass > 0))[:, None, :]
    sums = matrix.sum(axis=1)
    matrix /= np.where(sums > 0, sums, 1)[:, None, :]
    fields = np.concatenate((mass[..., None], momentum), axis=-1).astype(float)
    grid = np.zeros((*matrix.shape[:2], 4))
    for column in range(prod(source)):
        grid += matrix[:, :, column, None] * fields[:, None, column]
    remaining = np.where(sums[..., None] > 0, 0, fields)
    velocity = grid[..., 1:] / np.where(grid[..., :1] > 0, grid[..., :1], 1)

    distance = np.abs(position.astype(float)[:, :, None] - receivers) / target_step
    hats = np.maximum(1 - distance, 0).prod(axis=-1)
    last = ORIGIN + (np.array(target) - 1) * target_step
    inside = valid & np.all((position >= ORIGIN) & (position <= last), axis=-1)
    hats *= inside[..., None] & (grid[:, None, :, 0] > 0)
    total = hats.sum(axis=-1, keepdims=True)
    hats /= np.where(total > 0, total, 1)
    sampled = np.zeros(position.shape, float)
    for node in range(prod(target)):
        sampled += hats[..., node, None] * velocity[:, None, node]
    return (sums > 0, remaining[..., 0], remaining[..., 1:], grid[..., 0], grid[..., 1:], velocity,
            total[..., 0] > 0, sampled)


def _verify(args, to_fine):
    dtype = args[0].dtype
    expected = _reference(args, to_fine)
    with np.errstate(all='raise'):
        result = mpm_grid_transfer.run(*args, to_fine=to_fine)
    peak = 0
    for actual, reference in zip(result, expected, strict=True):
        if reference.dtype == np.bool_:
            np.testing.assert_array_equal(actual, reference, strict=True)
        else:
            peak = max(peak, _check(actual, reference, dtype))
    for initial, left, moved in zip(args[:2], result[1:3], result[3:5], strict=True):
        np.testing.assert_array_equal(left[~result.transferred], initial[~result.transferred])
        final = moved.sum(axis=1, dtype=float) + left.sum(axis=1, dtype=float)
        total = initial.sum(axis=1, dtype=float)
        if dtype == np.float32:
            bound = 16 * np.finfo(dtype).eps * (np.abs(initial.astype(float)).sum(axis=1) + 1)
            ratio = (np.abs(final - total) / bound).max(initial=0)
            assert ratio <= 1
            peak = max(peak, ratio)
        else:
            np.testing.assert_array_equal(final, total)
    assert not result.grid_velocity[~(expected[3] > 0)].any()
    assert not result.particle_velocity_new[~expected[6]].any()
    return result


def _case(dtype, to_fine, nenv=1):
    coarse, fine = (3, 2, 2), (5, 3, 3)
    source, target = (coarse, fine) if to_fine else (fine, coarse)
    env = np.arange(nenv)[:, None]
    nodes = np.arange(prod(source))[None, :]
    scale = np.where(nodes // 4 == 1, 36, 27) if to_fine else 8
    mass = ((1 + (nodes + env) % 3) * scale).astype(dtype)
    speed = np.stack(((env + nodes) % 5 - 2, (env - nodes) % 7 - 3, (2 * nodes + env) % 4), axis=-1)
    momentum = mass[..., None] * speed.astype(dtype)
    src = np.ones_like(mass, bool)
    dst = np.ones((nenv, prod(target)), bool)
    points = np.array([[0, 0, 0], [4, 2, 2], [1, 1, 1], [2.5, 0.5, 1.5],
                       [-0.25, 1, 0], [4.25, 2, 2], [2, 1, 1], [3, 2, 0]])
    position = np.tile(ORIGIN + points * STEP, (nenv, 1, 1)).astype(dtype)
    valid = np.ones(position.shape[:2], bool)
    valid[:, -1] = False
    return [mass, momentum, src, dst, source, target, position, valid, ORIGIN, STEP]


@pytest.mark.parametrize('to_fine', [True, False])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_matrix_and_conservation(dtype, to_fine, nenv):
    args = _case(dtype, to_fine, nenv)
    for field in (args[0], args[1], args[2], args[3], args[6], args[7]):
        field.setflags(write=False)
    result = _verify(args, to_fine)
    assert result.transferred.all()
    assert result.updated[:, :4].all()
    assert not result.updated[:, 4:6].any()


@pytest.mark.parametrize('to_fine', [True, False])
def test_overlapping_regions_and_holes(dtype, to_fine):
    args = _case(dtype, to_fine, 129)
    env = np.arange(129)[:, None]
    source = np.arange(args[0].shape[1])
    dest = np.array(list(np.ndindex(args[5])))[:, 0]
    args[2] = np.stack([(source + env) % 3 == 0, (source + env) % 4 < 2], axis=1)
    args[3] = np.stack([dest == env % 3, (dest == 0) & (env % 2 == 0)], axis=1)
    args[3][0] = False
    args[3][-1] = True
    args[3][-1, 1, 1:] = False
    result = _verify(args, to_fine)
    assert not result.transferred[0].any() and result.transferred[-1].any()
    assert result.remaining_mass[1:].any()


@pytest.mark.parametrize('to_fine', [True, False])
def test_constant_velocity_with_missing_nodes(dtype, to_fine):
    args = _case(dtype, to_fine)
    speed = np.array([-2, 0, 0.5], dtype=dtype)
    if to_fine:
        args[3][:] = np.array(list(np.ndindex(args[5])))[:, 0] == 1
        args[0].fill(9)
    else:
        args[3][:, ::2] = False
        args[0].fill(64)
    args[1] = args[0][..., None] * speed
    result = _verify(args, to_fine)
    assert result.updated.any() and not result.updated.all()
    np.testing.assert_array_equal(result.grid_velocity[result.grid_mass > 0],
                                  np.tile(speed, (np.count_nonzero(result.grid_mass), 1)))
    np.testing.assert_array_equal(result.particle_velocity_new[result.updated],
                                  np.tile(speed, (result.updated.sum(), 1)))


@pytest.mark.parametrize('to_fine', [True, False])
@pytest.mark.parametrize('empty', ['source', 'target', 'mass', 'regions', 'particles'])
def test_empty(dtype, to_fine, empty):
    args = _case(dtype, to_fine)
    if empty == 'source':
        args[4] = (2, 0, 3)
        args[:3] = [field[:, :0] for field in args[:3]]
    elif empty == 'target':
        args[5] = (0, 2, 2)
        args[3] = args[3][:, :0]
    elif empty == 'mass':
        args[0].fill(0)
        args[1].fill(0)
    elif empty == 'regions':
        args[3] = args[3][:, None, :][:, :0]
    else:
        args[6:8] = [field[:, :0] for field in args[6:8]]
    result = _verify(args, to_fine)
    assert not result.updated.any()


def test_corner_and_round_trip(dtype):
    mass = np.array([[3, 6, 0]], dtype=dtype)
    momentum = np.array([[[3, -6, 0], [-6, 0, 6], [0, 0, 0]]], dtype=dtype)
    coarse, fine = (3, 1, 1), (4, 1, 1)
    src, dst = np.ones((1, 3), bool), np.ones((1, 4), bool)
    particles = [np.array([ORIGIN + [[0.75, 0, 0]]], dtype=dtype), np.ones((1, 1), bool), ORIGIN, STEP]
    first = _verify([mass, momentum, src, dst, coarse, fine, *particles], True)
    np.testing.assert_array_equal(first.grid_mass, [[2, 2.5, 3, 1.5]])
    back = _verify([first.grid_mass, first.grid_momentum, dst, src, fine, coarse, *particles], False)
    np.testing.assert_array_equal(back.grid_mass, [[3.25, 5, 0.75]])


@pytest.mark.parametrize('to_fine', [True, False])
def test_every_column(dtype, to_fine):
    coarse, fine = (3, 3, 3), (5, 5, 5)
    source, target = (coarse, fine) if to_fine else (fine, coarse)
    count = prod(source)
    coord = np.array(list(np.ndindex(source)))
    scale = np.where(coord == 1, 4, 3).prod(axis=1) if to_fine else 8
    mass = np.eye(count, dtype=dtype) * np.asarray(scale, dtype=dtype)
    momentum = mass[..., None] * np.array([1, -2, 4], dtype=dtype)
    src = np.ones_like(mass, bool)
    dst = np.ones((count, prod(target)), bool)
    point = _centers(source, (2 if to_fine else 1) * STEP).astype(dtype)[:, None, :]
    valid = np.ones((count, 1), bool)
    result = _verify([mass, momentum, src, dst, source, target, point, valid, ORIGIN, STEP], to_fine)
    assert result.updated.all()
    assert np.count_nonzero(result.grid_mass, axis=1).max() == (27 if to_fine else 8)


@pytest.mark.parametrize('to_fine', [True, False])
def test_irregular_float32(to_fine):
    rng = np.random.default_rng(59)
    args = _case(np.float32, to_fine, 129)
    args[0] = rng.uniform(0.25, 3, args[0].shape).astype(np.float32)
    args[1] = rng.uniform(-1, 1, args[1].shape).astype(np.float32)
    args[2] = rng.random(args[2].shape) > 0.25
    args[3] = rng.random(args[3].shape) > 0.35
    args[6] = rng.uniform(ORIGIN, ORIGIN + STEP * [4, 2, 2], args[6].shape).astype(np.float32)
    _verify(args, to_fine)


LIMIT = 16 * np.finfo(np.float32).eps
CASES = [
    ('boundary', True, 1), ('boundary', False, 7), ('holes', True, 129), ('holes', False, 129),
    ('empty_source', False, 7), ('empty_target', True, 1), ('empty_regions', False, 7),
    ('empty_particles', True, 1), ('truncated', False, 7), ('constant', True, 7), ('corner', True, 1),
    ('scalar', True, 7), ('scalar', False, 7), ('single', False, 1), ('columns', False, 45),
    ('subnormal', True, 7),
]
TINY = np.finfo(np.float32).tiny


def _kernel_case(case, to_fine, count):
    rng = np.random.default_rng(159 + count + to_fine)
    coarse, fine = (3, 2, 2), (5, 3, 3)
    if case == 'truncated':
        coarse = (2, 2, 1)
    if case == 'corner':
        coarse, fine = (3, 1, 1), (4, 1, 1)
    source, target = (coarse, fine) if to_fine else (fine, coarse)
    if case == 'empty_source':
        source = (0, 2, 2)
    if case == 'empty_target':
        target = (2, 0, 1)
    mass = rng.uniform(.25, 3, (count, prod(source))).astype(np.float32)
    momentum = rng.uniform(-1, 1, (*mass.shape, 3)).astype(np.float32)
    src = np.ones_like(mass, bool)
    dst = np.ones((count, prod(target)), bool)
    origin = np.array([-2, 1, 4], np.float32)
    spacing = np.array([.5, 1, 2], np.float32)
    points = rng.uniform(0, [4, 2, 2], (count, 10, 3)).astype(np.float32)
    points[:, :6] = [[0, 0, 0], [4, 2, 2], [1, 1, 1], [2.5, .5, 1.5], [-.25, 1, 1], [4.25, 2, 2]]
    valid = np.ones(points.shape[:2], bool)
    valid[:, -1] = False
    if case == 'holes':
        src = rng.random((count, 2, prod(source))) < .55
        dst = rng.random((count, 3, prod(target))) < .35
        src[0] = False
        dst[1] = False
        mass[2] = 0
        mass[3:, ::5] = -1
        src[-1] = dst[-1] = True
    elif case == 'empty_regions':
        dst = dst[:, None, :][:, :0]
    elif case == 'empty_particles':
        points, valid = points[:, :0], valid[:, :0]
    elif case == 'constant':
        dst[:, ::2] = False
        momentum = mass[..., None] * np.array([-2, .5, 1], np.float32)
    elif case == 'scalar':
        spacing = np.float32(.3)
    elif case == 'single':
        dst[:, 1:] = False
        points[:, 1] = [1.75, 1.5, 1.5]
    elif case == 'columns':
        mass[:] = np.eye(count, dtype=np.float32)
        momentum *= mass[..., None]
    elif case == 'subnormal':
        mass[:, ::3] = 2.**-135
        momentum[:, ::3] = mass[:, ::3, None] * np.array([1.5, -2, .5], np.float32)
    elif case == 'corner':
        mass[:] = [3, 6, 0]
        momentum[:] = [[3, -6, 0], [-6, 0, 6], [0, 0, 0]]
        points[:, 1] = [.75, 0, 0]
    return dict(mass=mass, momentum=momentum, source_valid=src, target_valid=dst, source_shape=source,
                target_shape=target, position=origin + points * spacing, particle_valid=valid,
                origin=origin, fine_spacing=spacing, to_fine=to_fine)


def _launch(kernel, data, level, folder):
    from neuron_sim.runtime.conv import CAPACITY

    assert 0 < kernel.sbuf_peak <= CAPACITY
    if level == 'nki':
        return kernel.simulate(data)
    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        compiled.instruction_counts(path)
        assert len(outputs) == len(kernel.writes)
        for index in (0, 6):
            assert outputs[index].dtype == np.int32 and np.isin(outputs[index], [0, 1]).all()
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    result = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        values = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        result[name] = values.astype(bool) if host.dtype == bool else values
    return data.replace(**result)


def _kernel_check(actual, expected, args):
    assert actual._fields == expected._fields
    worst = (0., '', 0)
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype == bool or name.startswith('remaining'):
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        assert np.isfinite(got).all(), name
        ratio = abs(got.astype(float) - ref) / (LIMIT * (1 + abs(ref.astype(float))))
        if ratio.size:
            loc = np.unravel_index(ratio.argmax(), ratio.shape)
            worst = max(worst, (float(ratio[loc]), name, int(loc[0])))
            assert ratio[loc] <= 1, (name, loc, got[loc], ref[loc], ratio[loc])
        unused = ~expected.updated if name == 'particle_velocity_new' else expected.grid_mass == 0
        np.testing.assert_array_equal(got[unused].view(np.uint32), ref[unused].view(np.uint32), err_msg=name)
    for initial, remaining, grid in zip((args['mass'], args['momentum']), actual[1:3], actual[3:5], strict=True):
        balance = grid.sum(1, dtype=float) + remaining.sum(1, dtype=float) - initial.sum(1, dtype=float)
        ratio = abs(balance) / (LIMIT * (1 + abs(initial.astype(float)).sum(1)))
        assert ratio.max() <= 1
        worst = max(worst, (float(ratio.max()), 'balance', int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'to_fine', 'count'), CASES)
def test_transfer(level, case, to_fine, count, tmp_path, monkeypatch):
    from neuron_sim.mpm.core.mpm_grid_transfer import kernel as transfer

    args = _kernel_case(case, to_fine, count)
    expected = numpy_ref.run(**args)
    monkeypatch.setattr(numpy_ref, 'run', lambda **kwargs: pytest.fail('kernel invoked the NumPy reference'))
    model, data = transfer.prepare(**args)
    output = _launch(transfer.build(model), data, level, tmp_path)
    actual = transfer.unpack(output, args['source_shape'], args['target_shape'], args['position'].shape[1])
    _kernel_check(actual, expected, args)
    if case == 'boundary':
        assert actual.updated[:, :4].all() and not actual.updated[:, 4:6].any()
    elif case == 'holes':
        assert not actual.transferred[:3].any() and actual.transferred[-1].any()
    elif case == 'corner':
        np.testing.assert_allclose(actual.grid_mass, [[2, 2.5, 3, 1.5]], rtol=LIMIT, atol=LIMIT)
    elif case == 'single':
        assert actual.updated[0, 1] and not actual.updated[0, 3]
    elif case == 'columns':
        np.testing.assert_array_equal(actual.transferred, np.eye(count, dtype=bool))
    elif case == 'subnormal':
        subnormal = (expected.grid_mass > 0) & (expected.grid_mass <= TINY)
        assert subnormal.any()
        np.testing.assert_array_equal(actual.grid_velocity[subnormal], 0)
    elif case == 'constant':
        assert actual.updated.any() and not actual.updated.all()
        assert (abs(actual.particle_velocity_new[actual.updated] - [-2, .5, 1]) <= LIMIT * np.array([3, 1.5, 2])).all()


def test_reference_subnormal_node_mass():
    """A target node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    velocity 0 and no particle samples it. Its momentum over its mass was finite on the host and inf on the device,
    whose reciprocal of the mass overflows; the kernel case 'subnormal' checks the device (2026-12-28)."""
    args = _kernel_case('subnormal', True, 7)
    result = numpy_ref.run(**args)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= TINY)
    assert subnormal.sum() == 7 * 4
    np.testing.assert_array_equal(result.grid_velocity[subnormal], 0)
    nodes = np.array(list(np.ndindex(args['target_shape']))) * args['fine_spacing'] + args['origin']
    near = (np.abs(args['position'][:, :, None] - nodes) < args['fine_spacing']).all(axis=-1)
    assert (near & subnormal[:, None]).any()
    for field in result:
        assert np.isfinite(field).all()
    alone = _kernel_case('subnormal', True, 7)
    alone['mass'][:, ::3] = 0
    alone['momentum'][:, ::3] = 0
    np.testing.assert_array_equal(numpy_ref.run(**alone).particle_velocity_new, result.particle_velocity_new)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_mixed_direction_one_launch(level, tmp_path, monkeypatch):
    from neuron_sim.mpm.core.mpm_grid_transfer import kernel as transfer

    cases = [_kernel_case('holes', direction, 7) for direction in (True, False)]
    (model, first), (other, second) = (transfer.prepare(**args) for args in cases)
    assert model == other
    fields = {name: np.concatenate([getattr(first, name), getattr(second, name)])
              for name in transfer.BINDING.reads + transfer.BINDING.writes}
    data = transfer.TransferData(14, np.float32, **fields)
    kernel = transfer.build(model)
    assert transfer.build(model) is kernel
    output = _launch(kernel, data, level, tmp_path)
    for offset, args in zip((0, 7), cases, strict=True):
        result = transfer.unpack(output, args['source_shape'], args['target_shape'], args['position'].shape[1])
        _kernel_check(transfer.GridTransfer(*(field[offset:offset + 7] for field in result)), numpy_ref.run(**args),
                      args)


@pytest.mark.simulator
def test_nki_missing_target_mask(monkeypatch):
    from neuron_sim.mpm.core.mpm_grid_transfer import kernel as transfer

    args = _kernel_case('constant', True, 7)
    expected = numpy_ref.run(**args)
    union = transfer._union

    def omit_mask(cx, regions):
        mask = union(cx, regions)
        if regions == cx.fields['target_valid']:
            cx.issue('fill', mask, mask, 1.)
        return mask

    monkeypatch.setattr(transfer, '_union', omit_mask)
    with pytest.raises(AssertionError, match='grid_mass'):
        _kernel_check(transfer.run(**args), expected, args)
