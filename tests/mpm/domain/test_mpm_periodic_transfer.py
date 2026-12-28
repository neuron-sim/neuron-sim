"""Explicit extended-grid scatter and independent affine normal equations.

The kernel cases compare both executions of the same resident step with the float32 reference.
"""

from itertools import product
from math import floor, prod
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_periodic_transfer import reference as transfer
from neuron_sim.mpm.domain.mpm_periodic_transfer import reference as numpy_ref

REFERENCE_ORIGIN = np.array([-2., 3., -1.])
REFERENCE_SPACING = np.array([0.5, 2., 1.])
ALL = (True, True, True)


def _basis(radius):
    return 0.75 - radius**2 if radius <= 0.5 else 0.5 * (1.5 - radius)**2


def _images(point, shape, periodic, spacing):
    ranges = []
    for axis, size in enumerate(shape):
        coord = (point[axis] - REFERENCE_ORIGIN[axis]) / spacing[axis]
        tile = floor(coord / size) if periodic[axis] else 0
        candidates = range((tile - 2) * size, (tile + 3) * size) if periodic[axis] else range(size)
        ranges.append([node for node in candidates if -1.5 < node - coord <= 1.5])
    for image in product(*ranges):
        delta = REFERENCE_ORIGIN + spacing * image - point
        weight = prod(_basis(abs(value)) for value in delta / spacing)
        node = np.ravel_multi_index(np.remainder(image, shape), shape)
        yield node, delta, weight


def _reference(position, mass, velocity, affine, valid, shape, periodic, dt, crossings, spacing):
    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))
    steps = np.broadcast_to(dt, (len(position),))
    index = np.full((*mass.shape, 27), -1, np.int32)
    weight = np.zeros(index.shape)
    relative = np.zeros((*index.shape, 3))
    grid = np.zeros((len(position), prod(shape)))
    momentum = np.zeros((*grid.shape, 3))
    speed = np.zeros_like(momentum)
    advanced, recovered, slopes = (field.astype(float) for field in (position, velocity, affine))
    counts = np.zeros(position.shape, np.int64) if crossings is None else crossings.copy()
    supports = {}
    for key in np.ndindex(mass.shape):
        if not valid[key] or mass[key] <= 0:
            continue
        images = list(_images(advanced[key], shape, periodic, spacing))
        total = sum(value for _, _, value in images)
        first_slot = {}
        for node, delta, value in images:
            slot = np.ravel_multi_index(np.ceil(delta / spacing + 0.5).astype(int), (3, 3, 3))
            target = (*key, first_slot.setdefault(node, slot))
            index[target] = node
            if value == 0:
                continue
            coef = value / total
            weight[target] += coef
            relative[target] += coef * delta
            address = key[0], node
            grid[address] += coef * mass[key]
            momentum[address] += coef * mass[key] * (recovered[key] + slopes[key] @ delta)
            supports.setdefault(key, []).append((node, delta, coef))
    relative[weight > 0] /= weight[weight > 0, None]
    speed[grid > 0] = momentum[grid > 0] / grid[grid > 0, None]
    for key, rows in supports.items():
        nodes, offsets, coefficients = zip(*rows, strict=True)
        offsets = np.array(offsets)
        varying = np.ptp(offsets, axis=0) > 0
        design = np.column_stack((np.ones(len(rows)), offsets[:, varying]))
        weighted = design.T * coefficients
        solution = np.linalg.solve(weighted @ design, weighted @ speed[key[0], list(nodes)])
        recovered[key] = solution[0]
        slopes[key] = 0
        slopes[key][:, varying] = solution[1:].T
        advanced[key] += steps[key[0]] * recovered[key]
        for axis, enabled in enumerate(periodic):
            if enabled:
                length = shape[axis] * spacing[axis]
                turns = floor((advanced[key][axis] - REFERENCE_ORIGIN[axis]) / length)
                counts[key][axis] += turns
                advanced[key][axis] -= turns * length
    return (index, index >= 0, weight, relative, weight.sum(-1) > 0, grid, momentum, speed,
            recovered, slopes, advanced, counts)


def _ratio(actual, ref, dtype, name):
    ref = ref.astype(float)
    ratio = abs(actual - ref) / (16 * np.finfo(dtype).eps * (1 + abs(ref)))
    assert np.all(ratio <= 1), (name, ratio.max())
    return ratio.max(initial=0)


def _check(position, mass, velocity, affine, valid, shape, periodic, dt, crossings=None, spacing=REFERENCE_SPACING):
    expected = _reference(position, mass, velocity, affine, valid, shape, periodic, dt, crossings, spacing)
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        result = transfer.run(position, mass, velocity, affine, valid, REFERENCE_ORIGIN, spacing, shape, periodic, dt,
                              crossings)
    peak = 0.
    for name, actual, ref in zip(result._fields, result, expected, strict=True):
        if ref.dtype.kind != 'f':
            assert_array_equal(actual, ref, strict=True, err_msg=name)
            continue
        assert actual.dtype == position.dtype and actual.shape == ref.shape
        peak = max(peak, _ratio(actual, ref, position.dtype, name))
    return result


def _particles(dtype, coords, environments=1):
    shape = (environments, len(coords))
    position = np.broadcast_to(REFERENCE_ORIGIN + REFERENCE_SPACING * coords, (*shape, 3)).astype(dtype)
    mass = np.broadcast_to(np.arange(1, len(coords) + 1), shape).astype(dtype)
    velocity = np.broadcast_to([0.75, -0.5, 0.25], position.shape).astype(dtype)
    velocity[..., 0] -= np.arange(len(coords), dtype=dtype)
    velocity[..., 2] += (np.arange(environments)[:, None] % 11) / 16
    matrix = [[0.25, -0.125, 0.5], [0.5, 0.25, -0.25], [-0.375, 0.125, 0.25]]
    affine = np.broadcast_to(matrix, (*shape, 3, 3)).astype(dtype)
    affine[:, 1::2] *= -1
    return position, mass, velocity, affine, np.ones(shape, bool)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('coord', [(3.875, 2, 1), (3.75, 0.125, 1), (0.125, 4.875, 2.75), (-4.25, 10.25, -3.125)])
def test_affine_across_seams(dtype, coord):
    fields = _particles(dtype, [coord])
    result = _check(*fields, (4, 5, 3), ALL, 0.25)
    assert_array_equal(result.particle_velocity_new, fields[2])
    _ratio(result.particle_affine_new, fields[3], dtype, 'affine')
    _ratio(result.grid_momentum.sum(1), fields[2][:, 0], dtype, 'momentum')
    assert result.neighbor_valid.all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shape', [(1, 1, 1), (2, 2, 2), (1, 2, 4), (4, 5, 3)])
def test_shared_images(dtype, shape):
    fields = _particles(dtype, [[0.125, 0.25, 0.125], np.array(shape) - 0.25], 7)
    result = _check(*fields, shape, ALL, np.arange(7, dtype=dtype) / 16)
    for row in result.node_index.reshape(-1, 27):
        indices = row[row >= 0]
        assert len(np.unique(indices)) == len(indices) == prod(min(size, 3) for size in shape)
    assert_array_equal(result.grid_mass.sum(-1), fields[1].sum(-1))
    if shape == (1, 1, 1):
        assert_array_equal(result.particle_affine_new, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('periodic', [(True, False, True), (False, False, False), (False, True, False)])
def test_truncated_and_inactive(dtype, periodic):
    fields = _particles(dtype, [[0.25, -0.25, 0.75], [1, 1.75, -1], [8, 8, 8], [0, 0, 0], [1, 2, 1]])
    fields[1][0, 3] = 0
    fields[4][0, 4] = False
    counts = np.full(fields[0].shape, -2, np.int64)
    result = _check(*fields, (3, 4, 2), periodic, 1, counts)
    assert_array_equal(result.updated, [[True, True, False, False, False]])
    for new, old in zip(result[-4:], (fields[2], fields[3], fields[0], counts), strict=True):
        assert_array_equal(new[:, 2:], old[:, 2:], strict=True)
        assert not np.shares_memory(new, old)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_steps_129(dtype):
    position, mass, velocity, affine, valid = _particles(dtype, [[0.125, 2.75, 0.125]], 129)
    velocity[..., 0] = -2.25
    velocity[..., 1] = 7
    velocity[..., 2] -= 1.25
    counts = np.zeros(position.shape, np.int64)
    initial = position.astype(float)
    drift = velocity.astype(float)
    dt = (1 + np.arange(129) % 3).astype(dtype) / 2
    for step in (1, 2):
        result = _check(position, mass, velocity, affine, valid, (2, 3, 4), ALL, dt, counts)
        velocity, affine, position, counts = result[-4:]
        unwrapped = position + counts * REFERENCE_SPACING * (2, 3, 4)
        _ratio(unwrapped, initial + step * dt[:, None, None] * drift, dtype, 'trajectory')
        assert (counts[..., 0] < 0).all() and (counts[..., 1] > 0).all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exact_faces_and_scalar_spacing(dtype):
    fields = _particles(dtype, [[0, 0, 0]])
    fields[2][:] = [-4, 4, 8]
    result = _check(*fields, (4, 4, 4), ALL, 1, spacing=1.)
    assert_array_equal(result.particle_position, fields[0])
    assert_array_equal(result.crossings, [[[-1, 1, 2]]])


def test_float32_seam_rounding():
    """One float32 ulp below each lower face: x keeps a remainder below its period of 2, one turn down; for y and z,
    10 - 2**-22 and 3 - 2**-23 round to the period, so the point is on the face, with no turn, and its stencil is
    that of the face."""
    origin = REFERENCE_ORIGIN.astype(np.float32)
    below = np.nextafter(origin, np.float32(-np.inf))
    counts = np.full((1, 1, 3), 5, np.int64)
    rest = np.zeros((1, 1, 3), np.float32)

    def step(point):
        return transfer.run(point[None, None], np.ones((1, 1), np.float32), rest, np.zeros((1, 1, 3, 3), np.float32),
                            np.ones((1, 1), bool), REFERENCE_ORIGIN, REFERENCE_SPACING, (4, 5, 3), ALL, 1, counts)

    result = step(below)
    assert_array_equal(result.crossings, [[[4, 5, 5]]], strict=True)
    face = np.array([origin[0] + (np.float32(2) - (origin[0] - below[0])), origin[1], origin[2]], np.float32)
    assert_array_equal(result.particle_position, face[None, None], strict=True)
    beside = step(np.array([below[0], origin[1], origin[2]], np.float32))
    for name in ('node_index', 'weight', 'relative'):
        assert_array_equal(getattr(result, name), getattr(beside, name), strict=True, err_msg=name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_particles(dtype):
    _check(*_particles(dtype, np.empty((0, 3))), (2, 1, 5), ALL, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_weight_and_single_node_support(dtype):
    fields = _particles(dtype, [[-1.5, 0.5, 0], [-1.25, 1.5, 0]])
    result = _check(*fields, (2, 2, 1), (False, True, True), 0.5)
    assert_array_equal(result.updated, [[False, True]])
    assert result.neighbor_valid[0, 0].any()
    assert_array_equal(result.particle_affine_new[0, 1, :, 0], 0)
    assert_array_equal(result.particle_position[0, 0], fields[0][0, 0])


KERNEL_ORIGIN = (-.25, 1., -.5)
KERNEL_SPACING = (.5, 1., .25)
CASES = [
    pytest.param(1, (4, 5, 3), ALL, [(3.875, 4.75, 2.875)], id='corner'),
    pytest.param(7, (3, 4, 3), ALL, [(-6.125, 8.25, -3.25), (.25, -.25, 3.125)], id='negative'),
    pytest.param(3, (1, 2, 4), ALL, [(.125, .25, .125), (.75, 1.75, 3.75)], id='aliases'),
    pytest.param(7, (3, 4, 2), (True, False, True),
                 [(.25, -.25, .75), (1, 3.75, -1), (8, 8, 8), (0, 0, 0), (1, 2, 1)], id='mixed'),
    pytest.param(1, (2, 2, 1), (False, False, False),
                 [(-1.5, .5, 0), (-1.25, 1.5, 0), (.75, .25, 0)], id='finite'),
    pytest.param(129, (2, 3, 4), ALL, [(.125, 2.75, .125)], id='history'),
]


def _state(model, nenv, coords):
    shape = (nenv, model.nparticle)
    env = np.arange(nenv)
    position = np.broadcast_to(KERNEL_ORIGIN + np.array(KERNEL_SPACING) * coords, (*shape, 3)).astype(np.float32)
    mass = np.broadcast_to(np.arange(1, model.nparticle + 1), shape).astype(np.float32)
    velocity = np.broadcast_to([.75, .5, .375], position.shape).astype(np.float32)
    velocity[:, 1::2] *= -1
    velocity[..., 2] += (env[:, None] % 11) / 32
    affine = np.broadcast_to([[.25, -.125, .5], [.5, .25, -.25], [-.375, .125, .25]],
                             (*shape, 3, 3)).astype(np.float32)
    affine[:, 1::2] *= -1
    valid = np.ones(shape, bool)
    dt = ((1 + env % 3) / 4).astype(np.float32)
    counts = np.broadcast_to([-(1 << 45), (1 << 48) - 1, -1], position.shape).astype(np.int64)
    if model.nparticle == 5:
        mass[:, 3] = 0
        valid[:, 4] = False
    if nenv == 129:
        velocity[..., :2] = [-2.25, 7.]
        velocity[..., 2] -= 1.25
        dt *= 2
        position[:, 0, 0] += (env % 7) / 32
    return position, mass, velocity, affine, valid, dt, counts


def _compiled(program, data, folder, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    chunks = []
    for batch, args in enumerate(program.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        stats = instruction_counts(path)
        assert Path(neff).stat().st_size > 0 and stats['GATHER'] == program.G * (3 + 3 * data.mass.shape[1])
        chunks.append(outputs)
    fields = {}
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        array = np.concatenate(parts).reshape(-1, *host.shape[1:])
        if host.dtype == bool:
            assert np.isin(array, [0, 1]).all()
        fields[name] = array[:data.nenv].astype(host.dtype)
    return data.replace(**fields)


def _execute(level, program, data, folder, monkeypatch):
    # The launch witness is runtime.executor.launch, which runs the NKI simulator here and the NeuronCore in a
    # chip rerun of this module: one launch of this kernel per physical batch either way.
    from neuron_sim.runtime import executor

    with patch.object(numpy_ref, 'run', side_effect=AssertionError('kernel called the NumPy reference')):
        if level == 'trn2':
            return _compiled(program, data, folder, monkeypatch)
        with patch.object(executor, 'launch', wraps=executor.launch) as launch:
            result = program.simulate(data)
            assert launch.call_count == (data.nenv + 128 * program.G - 1) // (128 * program.G)
            assert all(call.args[0].function is program.function for call in launch.call_args_list)
            return result


def _sum_scales(model, expected, position, mass, velocity, affine, valid):
    """Absolute reference terms of the P2G sum and the centered APIC fit."""
    env, particle, slot = np.nonzero(expected.weight > 0)
    source = env, particle
    key = env, particle, slot
    target = env, expected.node_index[key]
    amount = mass[source].astype(float) * expected.weight[key]
    terms = affine[source].astype(float) * expected.relative[key][:, None, :]
    momentum = np.zeros_like(expected.grid_momentum, dtype=float)
    np.add.at(momentum, target, amount[:, None] * (np.abs(velocity[source]) + np.abs(terms).sum(-1)))

    spacing = np.broadcast_to(np.asarray(model.spacing, np.float32), (3,))
    shape = np.asarray(model.grid_shape)
    flags = np.asarray(model.periodic)
    local = position - np.asarray(model.origin, np.float32)
    local[..., flags] = numpy_ref._wrap(local[..., flags], (shape.astype(np.float32) * spacing)[flags])[1]
    _, _, _, offset, center, variance = numpy_ref._neighbors(local / spacing, valid & (mass > 0), shape, flags)
    samples = expected.grid_velocity[target].astype(float)
    mean = np.zeros_like(velocity, dtype=float)
    np.add.at(mean, source, expected.weight[key][:, None] * samples)
    centered = expected.weight[key][:, None] * (offset[key] - center[source])
    cross = np.zeros_like(affine, dtype=float)
    np.add.at(cross, source, np.abs((samples - mean[source])[:, :, None] * centered[:, None, :]))
    denominator = variance.astype(float)[:, :, None, :] * spacing
    np.divide(cross, denominator, out=cross, where=denominator > 0)
    return {'grid_momentum': momentum, 'particle_affine_new': cross}


def _seam_shift(model, actual, expected):
    """Whole periods to add to the kernel's position so that it names the reference's image of the particle.

    A particle that ends within rounding of a periodic seam may land on either side of it: the kernel position is
    then one period from the reference's, and its crossing count differs by one the other way. Measured on trn2
    (2026-12-28, 'history' case, environment 17, z): the particle advects from -0.46875 at -0.6875 for 1.5, exactly
    onto the seam at -1.5 (z period 1). The chip fits a z velocity of -0.68750006, the reference -0.68749994 (1 ulp,
    within the velocity tolerance), so the chip advects to -1.50000012 and wraps to 0.49999988 with crossing count
    -3, the reference to -1.49999988, which stays at -0.49999988 with -2. Shifted by its count difference, the chip
    position is -0.50000012: 2.4e-7 from the reference, ratio 0.08 of the position tolerance. A count difference
    other than 0 or 1, on a bounded axis or of a particle the step leaves alone, still fails; and :func:`_at_seam` fails a
    count difference unless both positions lie within the position tolerance of a face.
    """
    periodic = np.asarray(model.periodic)
    shift = actual.crossings - expected.crossings
    assert np.all(np.abs(shift) <= periodic) and not shift[~expected.updated].any(), 'crossings differ off a seam'
    spacing = np.broadcast_to(np.asarray(model.spacing, np.float32), (3,))
    return shift * (np.asarray(model.grid_shape) * spacing).astype(np.float32)


def _at_seam(model, shift, value, ref, tolerance):
    """A crossing difference is a seam ambiguity only: both positions within the position tolerance of a face."""
    seam = shift != 0
    if not seam.any():
        return
    spacing = np.broadcast_to(np.asarray(model.spacing, np.float32), (3,))
    period = (np.asarray(model.grid_shape) * spacing).astype(np.float32).astype(float)
    origin = np.asarray(model.origin, np.float32).astype(float)
    for position in (value, ref):
        local = position.astype(float) - origin
        distance = np.minimum(np.abs(local), np.abs(local - period))
        assert (distance <= tolerance)[seam].all(), ('crossings differ away from a seam', distance[seam].max())


def _compare(actual, expected, scales, steps, model):
    peak = 0.
    assert actual._fields == expected._fields
    shift = _seam_shift(model, actual, expected)
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if name == 'crossings':  # checked by _seam_shift and, through the shift, by the position check
            continue
        if ref.dtype.kind != 'f':
            np.testing.assert_array_equal(value, ref, err_msg=name)
            continue
        assert np.isfinite(value).all()
        scale = steps * (scales[name] + 1) if name in scales else np.abs(ref.astype(float)) + 1
        read = value.astype(float) + (shift if name == 'particle_position' else 0)
        tolerance = 16 * np.finfo(np.float32).eps * scale
        ratio = np.abs(read - ref) / tolerance
        peak = max(peak, ratio.max(initial=0.))
        assert peak <= 1, (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))
        if name == 'particle_position':
            _at_seam(model, shift, value, ref, tolerance)
        if name.startswith('particle_'):
            inactive = ~expected.updated
            np.testing.assert_array_equal(value[inactive].view(np.uint32), ref[inactive].view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,shape,periodic,coords', CASES)
def test_transfer(level, nenv, shape, periodic, coords, tmp_path, monkeypatch):
    from neuron_sim.mpm.domain.mpm_periodic_transfer import kernel
    from neuron_sim.runtime.conv import CAPACITY

    model = kernel.Grid(len(coords), KERNEL_ORIGIN, KERNEL_SPACING, shape, periodic)
    program = kernel.build(model)
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.reads == ('position', 'mass', 'velocity', 'affine', 'valid', 'dt', 'crossings')
    position, mass, velocity, affine, valid, dt, counts = _state(model, nenv, coords)
    reference = position, velocity, affine, counts
    for step in range(2 if nenv == 129 else 1):
        old_position, old_velocity, old_affine, old_counts = reference
        expected = numpy_ref.run(old_position, mass, old_velocity, old_affine, valid, KERNEL_ORIGIN, KERNEL_SPACING,
                                 shape, periodic, dt, old_counts)
        data = kernel.pack(model, position, mass, velocity, affine, valid, dt, counts)
        result = _execute(level, program, data, tmp_path / str(step), monkeypatch)
        assert np.all((result.crossings >= 0) & (result.crossings < 65536))
        np.testing.assert_array_equal(result.crossings, result.crossings.astype(np.uint16))
        actual = kernel.unpack(result)
        scales = _sum_scales(model, expected, old_position, mass, old_velocity, old_affine, valid)
        _compare(actual, expected, scales, step + 1, model)
        if step:
            local = numpy_ref.run(position, mass, velocity, affine, valid, KERNEL_ORIGIN, KERNEL_SPACING, shape,
                                  periodic, dt, counts)
            scales = _sum_scales(model, local, position, mass, velocity, affine, valid)
            _compare(actual, local, scales, 1, model)
        if all(periodic):
            unique = prod(min(3, size) for size in shape)
            for row in actual.node_index.reshape(-1, 27):
                present = row[row >= 0]
                assert len(present) == len(np.unique(present)) == unique
        if nenv == 129:
            assert (actual.crossings[..., 0] < counts[..., 0]).all()
            assert (actual.crossings[..., 1] > counts[..., 1]).all()
        velocity, affine, position, counts = actual[-4:]
        reference = (expected.particle_position, expected.particle_velocity_new,
                     expected.particle_affine_new, expected.crossings)


def _seam_state(model, nenv):
    """Particles at rest on, one ulp beside, and several periods out of each periodic face.

    The fit of a particle at rest is exactly zero, so the advected position is the start position bit for bit and
    every wrap below sees its coordinate unrounded. One ulp below the lower face of x (-0.25) and of y (1), the
    remainder rounds to the period itself (1 - 2**-25 and 3 - 2**-24 are not float32 numbers).
    """
    origin = np.asarray(model.origin, np.float32)
    period = (np.asarray(model.grid_shape) * np.asarray(model.spacing, np.float32)).astype(np.float32)
    down, up = (lambda value: np.nextafter(value, np.float32(-np.inf))), (lambda value: np.nextafter(
        value, np.float32(np.inf)))
    faces = [origin, origin + period, origin - period, origin + 3 * period, origin - 5 * period]
    kinds = np.stack([*faces, *map(down, faces), *map(up, faces)])
    env, particle, axis = np.ogrid[:nenv, :model.nparticle, :3]
    position = kinds[(env + 3 * particle + 5 * axis) % len(kinds), axis]
    shape = (nenv, model.nparticle)
    mass = np.broadcast_to(np.arange(1, model.nparticle + 1, dtype=np.float32), shape).copy()
    zeros = np.zeros((*shape, 3), np.float32)
    dt = (1 + np.arange(nenv) % 3).astype(np.float32) / 4
    counts = np.broadcast_to([-(1 << 45), (1 << 48) - 1, -1], zeros.shape).astype(np.int64)
    return position, mass, zeros, np.zeros((*shape, 3, 3), np.float32), np.ones(shape, bool), dt, counts


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('spacing,shape', [
    pytest.param(KERNEL_SPACING, (2, 3, 4), id='binary'),
    pytest.param((.1, .3, .7), (7, 5, 3), id='tenths'),
    pytest.param((.2, .6, 1.3), (7, 5, 3), id='odd')])
def test_seams(level, spacing, shape, tmp_path, monkeypatch):
    """Spacings and periods that are not float32 numbers (0.1 and 0.7, 1.3 and 9.1) put a face several periods out
    within an ulp of the float32 product turns * period: the exact remainder there is a period minus an ulp, the
    kernel's float32 one 0. The reference computes the kernel's; the old one (np.divmod) left 207 of 2322
    coordinates of either case a period from the kernel's, their crossing counts one apart (simulator, 2026-12-28)."""
    from neuron_sim.mpm.domain.mpm_periodic_transfer import kernel

    model = kernel.Grid(6, KERNEL_ORIGIN, spacing, shape, ALL)
    fields = _seam_state(model, 129)
    position, mass, velocity, affine, valid, dt, counts = fields
    program = kernel.build(model)
    result = _execute(level, program, kernel.pack(model, *fields), tmp_path, monkeypatch)
    expected = numpy_ref.run(position, mass, velocity, affine, valid, KERNEL_ORIGIN, spacing,
                             model.grid_shape, model.periodic, dt, counts)
    actual = kernel.unpack(result)
    assert actual.updated.all()
    np.testing.assert_array_equal(actual.particle_velocity_new, 0)
    _compare(actual, expected, _sum_scales(model, expected, *fields[:5]), 1, model)
    np.testing.assert_array_equal(actual.particle_position, expected.particle_position, strict=True)
    np.testing.assert_array_equal(actual.crossings, expected.crossings, strict=True)
    origin = np.float32(KERNEL_ORIGIN)
    period = (np.asarray(model.grid_shape) * np.float32(spacing)).astype(np.float32)
    wrapped = actual.particle_position
    assert ((wrapped >= origin) & (wrapped < origin + period)).all()
    unwrapped = (wrapped - origin).astype(float) + (actual.crossings - counts) * period
    error = np.abs(unwrapped - (position - origin).astype(float))
    assert (error <= np.spacing(np.maximum(np.abs(position - origin), period))).all()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_single_support(level, tmp_path, monkeypatch):
    from neuron_sim.mpm.domain.mpm_periodic_transfer import kernel

    model = kernel.Grid(2, KERNEL_ORIGIN, KERNEL_SPACING, (2, 3, 4), (False, True, False))
    fields = _state(model, 129, [(-1.23, .8, 1.2), (.22, .8, 1.1)])
    position, mass, velocity, affine, valid, dt, counts = fields
    position[:, 0, 0] = np.linspace(-.99, -.53, 129)
    program = kernel.build(model, G=2)
    data = kernel.pack(model, *fields)
    result = _execute(level, program, data, tmp_path, monkeypatch)
    expected = numpy_ref.run(position, mass, velocity, affine, valid, KERNEL_ORIGIN, KERNEL_SPACING,
                             model.grid_shape, model.periodic, dt, counts)
    scales = _sum_scales(model, expected, position, mass, velocity, affine, valid)
    actual = kernel.unpack(result)
    _compare(actual, expected, scales, 1, model)
    np.testing.assert_array_equal(actual.particle_affine_new[:, 0, :, 0], 0)


@pytest.mark.parametrize('periodic', [(False, False, False), (True, False, False)])
@pytest.mark.parametrize('spacing', [2.**-10, .1, .001])
@pytest.mark.parametrize('level', ['numpy', pytest.param('nki', marks=pytest.mark.simulator)])
def test_subnormal_node_mass(level, spacing, periodic, monkeypatch):
    """The particles of the mixed-boundary case (a stencil that just reaches the far corner node, masses 1e-12 to
    1 kg): 10 node masses are subnormal at every spacing here. A node at or below the floor (eps**3 of the lightest
    scattering particle, at least the smallest normal number) is empty, velocity 0, on every device. Before the
    floor the NKI simulator gave 75 infinite grid and particle values in each of these cases, where the reference
    divided (2026-12-28)."""
    from neuron_sim.mpm.core.mpm_grid_update.static import node_floor
    from tests.mpm.domain.test_mpm_mixed_boundary import _light_inputs

    inputs = list(_light_inputs(spacing))
    inputs[8] = periodic
    position, mass, velocity, affine, valid, origin, h, shape, _, dt = inputs
    expected = numpy_ref.run(*inputs)
    grid = expected.grid_mass
    floor = node_floor(mass, expected.updated)
    assert ((grid > 0) & (grid < np.finfo(np.float32).tiny)).sum() >= 9
    assert not grid[-1].any() and np.isinf(floor[-1]).all()
    empty = grid <= floor
    assert_array_equal(expected.grid_velocity[empty], 0, strict=False)
    np.testing.assert_array_equal(expected.grid_velocity[~empty], expected.grid_momentum[~empty] / grid[~empty][:, None])
    actual = expected
    if level == 'nki':
        from neuron_sim.mpm.domain.mpm_periodic_transfer import kernel

        monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('device path called reference'))
        actual = kernel.run(*inputs)
        model = kernel.Grid(mass.shape[1], origin, h, shape, periodic)
        _compare(actual, expected, _sum_scales(model, expected, position, mass, velocity, affine, valid), 1, model)
        assert_array_equal(actual.grid_velocity[empty], 0, strict=False)
    for name in actual._fields:
        value = getattr(actual, name)
        if value.dtype == np.float32:
            assert np.isfinite(value).all(), name


def _fold_cases():
    from tests.mpm.domain.test_mpm_mixed_boundary import FOLDS

    return FOLDS


@pytest.mark.parametrize('shape,periodic,origin,spacing', _fold_cases())
@pytest.mark.parametrize('level', ['numpy', pytest.param('nki', marks=pytest.mark.simulator)])
def test_seam_fold(level, shape, periodic, origin, spacing, monkeypatch):
    """The seam-fold particles of the mixed-boundary unit (crossing, landing on and starting on the seam of one
    periodic axis while standing at walls on the others): every device puts them in [origin, origin + period) with
    the bounded coordinates' bits kept, and the kernel matches the reference, stencils included. In TFF-tenths
    three particles stand at local x 0.65 with spacing 0.1, a half-node: the quotient 0.65 / 0.1 of the old
    reference and the kernel's product with the rounded reciprocal of the spacing are an ulp apart (6.5 and
    6.4999995), so their stencils were a node apart (simulator, 2026-12-28); the reference now forms the kernel's
    product."""
    from tests.mpm.domain.test_mpm_mixed_boundary import _fold_inputs

    inputs = _fold_inputs(shape, periodic, origin, spacing)
    position, mass, velocity, affine, valid, origin, h, _, _, dt = inputs
    expected = numpy_ref.run(*inputs)
    actual = expected
    if level == 'nki':
        from neuron_sim.mpm.domain.mpm_periodic_transfer import kernel

        monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('device path called reference'))
        actual = kernel.run(*inputs)
        model = kernel.Grid(mass.shape[1], origin, h, shape, periodic)
        _compare(actual, expected, _sum_scales(model, expected, position, mass, velocity, affine, valid), 1, model)
        np.testing.assert_array_equal(actual.node_index, expected.node_index)
    axis = periodic.index(True)
    period = np.float32(shape[axis] * np.broadcast_to(h, (3,))[axis])
    local = actual.particle_position[..., axis] - origin[axis]
    assert actual.updated.all() and ((local >= 0) & (local < period)).all()
    bounded = np.arange(3) != axis
    assert_array_equal(actual.particle_position[..., bounded], position[..., bounded], strict=True)
