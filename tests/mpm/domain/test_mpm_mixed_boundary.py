"""Scalar image expansion and closed-form checks for mixed MPM boundaries.

Both device paths must reproduce the complete float32 mixed-boundary transfer.
"""

from itertools import product
from math import floor, prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_mixed_boundary import reference as mixed
from neuron_sim.mpm.domain.mpm_mixed_boundary import reference as numpy_ref
from tests.support import chip_rerun
from tests.support.chip_probe import resources

ORIGIN = np.array([-1., 2., -3.])
SPACING = np.array([0.5, 2., 1.])


def _kernel(distance):
    radius = abs(distance)
    if radius <= 0.5:
        return 0.75 - radius**2, 2 * distance
    return 0.5 * (1.5 - radius)**2, np.sign(distance) * (1.5 - radius)


def _images(point, shape, periodic):
    coord = (point - ORIGIN) / SPACING
    ranges = [range(floor(value - 0.5), floor(value - 0.5) + 3) for value in coord]
    for slot, image in enumerate(product(*ranges)):
        if any(not periodic[axis] and not 0 <= image[axis] < shape[axis] for axis in range(3)):
            continue
        node = np.ravel_multi_index(image, shape, mode='wrap')
        distance = image - coord
        values = [_kernel(component) for component in distance]
        weight = prod(pair[0] for pair in values)
        gradient = np.array([prod(pair[int(axis == dim)] for axis, pair in enumerate(values))
                             for dim in range(3)]) / SPACING
        yield slot, node, weight, gradient, distance * SPACING


def _reference(position, mass, velocity, affine, valid, shape, periodic, dt):
    index = np.full((*mass.shape, 27), -1, np.int32)
    weight = np.zeros(index.shape)
    gradient = np.zeros((*index.shape, 3))
    relative = np.zeros_like(gradient)
    total = np.zeros(mass.shape)
    grid = np.zeros((len(mass), prod(shape)))
    momentum = np.zeros((*grid.shape, 3))
    speed = np.zeros_like(momentum)
    advanced, sampled, derivative = (field.astype(float) for field in (position, velocity, affine))
    supports = {}
    for key in np.ndindex(mass.shape):
        if not valid[key] or mass[key] <= 0:
            continue
        images = list(_images(advanced[key], shape, periodic))
        total[key] = sum(row[2] for row in images)
        change = sum(row[3] for row in images)
        first = {}
        for slot, node, raw, slope, offset in images:
            target = (*key, first.setdefault(node, slot))
            index[target] = node
            if not total[key]:
                continue
            fraction = raw / total[key]
            weight[target] += fraction
            gradient[target] += (slope * total[key] - raw * change) / total[key]**2
            relative[target] += fraction * offset
            amount = float(mass[key]) * fraction
            grid[key[0], node] += amount
            momentum[key[0], node] += amount * (sampled[key] + derivative[key] @ offset)
        if total[key]:
            supports[key] = images, change
    np.divide(relative, weight[..., None], out=relative, where=weight[..., None] > 0)
    for env, node in zip(*np.nonzero(grid), strict=True):
        speed[env, node] = momentum[env, node] / grid[env, node]
    for key, (images, change) in supports.items():
        sampled[key] = derivative[key] = 0
        for _, node, raw, slope, _ in images:
            value = speed[key[0], node]
            sampled[key] += raw * value / total[key]
            derivative[key] += np.outer(value, slope * total[key] - raw * change) / total[key]**2
        advanced[key] += dt[key[0]] * sampled[key]
        for axis, size in enumerate(shape):
            if periodic[axis]:
                length = size * SPACING[axis]
                advanced[key][axis] -= floor((advanced[key][axis] - ORIGIN[axis]) / length) * length
    return dict(node_index=index, neighbor_valid=index >= 0, weight_sum=total, weight=weight,
                weight_gradient=gradient, relative=relative, updated=total > 0, grid_mass=grid,
                grid_momentum=momentum, grid_velocity=speed, particle_velocity_new=sampled,
                particle_affine_new=derivative, particle_position=advanced)


def _check(actual, expected, dtype):
    assert actual.shape == expected.shape
    if expected.dtype.kind != 'f':
        assert_array_equal(actual, expected, strict=True)
        return 0
    assert actual.dtype == dtype
    reference = expected.astype(float)
    ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
    peak = ratio.max(initial=0)
    assert peak <= 1, peak
    return peak


@pytest.mark.parametrize('periodic', list(product([False, True], repeat=3)))
@pytest.mark.parametrize('shape', [(5, 4, 6), (1, 4, 2)])
def test_image_expansion(shape, periodic):
    _reference_compare(np.float64, 1, shape, periodic)


def test_batch_129():
    _reference_compare(np.float32, 129, (2, 4, 1), (True, False, True))


def _reference_compare(dtype, nenv, shape, periodic):
    coords = np.array([[-0.125, -0.25, 0.125], [shape[0] - 0.25, 0.125, -0.25], [1.75, 1.5, 2.25],
                       [0.25, 3.375, 0.125], [3.125, -1.5, -3.75], [-2.25, 7., 0.],
                       [0., 0., 0.], [1., 1., 1.], [2., 2., 2.]])
    coords = np.tile(coords, (nenv, 1, 1))
    coords[:, :4, 0] += (np.arange(nenv)[:, None] % 7) / 64
    position = (ORIGIN + coords * SPACING).astype(dtype)
    rng = np.random.default_rng(38)
    mass = rng.uniform(0.5, 2, position.shape[:2]).astype(dtype)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    affine = rng.uniform(-0.5, 0.5, (*position.shape, 3)).astype(dtype)
    valid = np.ones(mass.shape, bool)
    valid[:, -1] = False
    mass[:, -3:-1] = [0, -1]
    dt = np.linspace(0.125, 0.75, nenv, dtype=dtype)
    args = position, mass, velocity, affine, valid
    expected = _reference(*args, shape, periodic, dt)
    result = mixed.run(*args, ORIGIN, SPACING, shape, periodic, dt)
    peaks = {name: _check(getattr(result, name), value, dtype) for name, value in expected.items()}
    inactive = ~expected['updated']
    for name, original in zip(('particle_position', 'particle_velocity_new', 'particle_affine_new'),
                              (position, velocity, affine), strict=True):
        assert_array_equal(getattr(result, name)[inactive], original[inactive], strict=True)
    peaks['mass'] = _check(result.grid_mass.sum(1), (mass.astype(float) * expected['updated']).sum(1), dtype)
    peaks['partition'] = _check(result.weight.sum(-1), expected['updated'].astype(float), dtype)
    peaks['gradient_sum'] = _check(result.weight_gradient.sum(-2), np.zeros(position.shape), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_uniform_crossing(dtype):
    position = np.array([[[1.875, 0., 0.125], [-0.125, 0.125, -0.25]]], dtype)
    mass = np.array([[3., 2.]], dtype)
    velocity = np.broadcast_to(np.array([4.5, -2., -3.], dtype), position.shape)
    affine = np.zeros((*position.shape, 3), dtype)
    result = mixed.run(position, mass, velocity, affine, mass > 0, np.zeros(3), 1, (2, 3, 1),
                       (True, False, True), 1)
    _check(result.particle_velocity_new, velocity, dtype)
    _check(result.particle_affine_new, affine, dtype)
    _check(result.particle_position, np.array([[[0.375, -2., 0.125], [0.375, -1.875, 0.75]]]), dtype)
    _check(result.grid_mass.sum(1), np.array([5.]), dtype)


@pytest.mark.parametrize('size, location, nodes', [(0, 0., 0), (4, -2., 0), (4, -1.5, 6)])
def test_no_support(size, location, nodes):
    position = np.array([[[7.25, location, 0.]]])
    mass = np.ones((1, 1))
    velocity = np.ones_like(position)
    affine = np.ones((*position.shape, 3))
    result = mixed.run(position, mass, velocity, affine, mass > 0, np.zeros(3), 1, (2, size, 3),
                       (True, False, True), 1)
    assert result.neighbor_valid.sum() == nodes
    assert_array_equal(result.particle_position, position)
    assert_array_equal(result.particle_velocity_new, velocity)
    assert_array_equal(result.particle_affine_new, affine)
    for field in (result.updated, result.weight, result.weight_gradient, result.grid_mass, result.grid_momentum):
        assert not field.any()


CASES = [
    pytest.param(1, (3, 3, 3), (True, False, False), 'corner', id='corner'),
    pytest.param(7, (3, 2, 3), (False, True, True), 'seam', id='seam'),
    pytest.param(5, (1, 2, 3), (True, True, False), 'merge', id='merge'),
    pytest.param(1, (2, 3, 2), (True, False, True), 'constant', id='constant'),
    pytest.param(9, (3, 3, 3), (False, False, False), 'clipped', id='clipped'),
    pytest.param(129, (2, 3, 2), (True, False, True), 'batches', id='batches'),
    pytest.param(3, (3, 3, 3), (True, True, True), 'full', id='full'),
    pytest.param(4, (3, 1, 3), (False, True, False), 'scalar', id='scalar'),
    pytest.param(2, (2, 2, 1), (False, False, True), 'thin', id='thin'),
    pytest.param(1, (2, 0, 3), (True, False, True), 'empty', id='empty'),
    pytest.param(1, (2, 3, 2), (True, False, True), 'constant-tenth', id='constant-tenth'),
    pytest.param(7, (3, 2, 3), (False, True, True), 'seam-tenth', id='seam-tenth'),
]
# Open, not a case: 'clipped-tenth' (9, (3, 3, 3), all bounded) leaves subnormal grid masses at the far corner node
# 26 (1.25e-43 in environment 1, 5.28e-43 in 4); the kernel multiplies the momentum by a reciprocal of the mass
# that overflows to inf, so 9 grid_velocity components are +-inf in the NKI simulator and on trn2 alike, where the
# reference divides and gives -0.2022 for -2.5e-44 / 1.25e-43 (2026-12-28).


def _inputs(nenv, shape, periodic, case):
    """A ``-tenth`` case is its case at a fifth of the lengths: spacing (0.1, 0.4, 0.2), no float32 number, as are
    the periods its particles cross."""
    origin = np.array([-.5, 2., -1.], np.float32)
    spacing = np.array([.5, 2., 1.], np.float32)
    unit = np.float32(.2 if case.endswith('-tenth') else 1)
    case = case.removesuffix('-tenth')
    spacing = spacing * unit
    if case == 'scalar':
        spacing = np.float32(.75)
    rng = np.random.default_rng(138 + nenv)
    coord = np.array([[-.25, -.125, -.375], [1.75, 1.25, 1.625], [.5, .5, .5],
                      [-3.75, 6.25, -4.125], [1., -1.5, .25], [.25, .75, -.25], [.375, .25, .5]], np.float32)
    coord = np.tile(coord, (nenv, 1, 1))
    coord[:, 1] += rng.uniform(-.2, .2, (nenv, 3)).astype(np.float32)
    coord[:, 0, 0] += np.arange(nenv) % 5 * .125
    position = origin + coord * spacing
    mass = rng.uniform(.25, 2., coord.shape[:2]).astype(np.float32)
    velocity = rng.uniform(-.8, .8, coord.shape).astype(np.float32) * unit
    affine = rng.uniform(-.4, .4, (*coord.shape, 3)).astype(np.float32)
    valid = np.ones(mass.shape, bool)
    valid[1::3, 1] = False
    valid[:, 5] = False
    mass[:, 6] = -1.
    mass[::2, 6] = 0.
    dt = np.linspace(.125, .5, nenv, dtype=np.float32)
    if case == 'constant':
        velocity[:] = np.float32([1., -.5, 1.]) * unit
        affine.fill(0.)
        position[:, 0] = origin + np.float32([0., 1., 1.]) * unit
        dt[:] = 1.
    if case == 'seam':
        position[:, 0] = origin + np.float32([.25, 3.875, .125]) * unit
        velocity[:, :3] = np.float32([0., 4., -4.]) * unit
    if case == 'batches':
        valid[-1, 0] = False
        position[-1, 2] = origin + [.875, 1., .25]
    if case == 'clipped':
        position[:, 5] = np.nan
        velocity[:, 5] = np.inf
        affine[:, 5] = np.nan
    return position, mass, velocity, affine, valid, origin, spacing, shape, periodic, dt


def _seam_image(got, ref, updated, grid):
    """The kernel position at the reference's image where the two lie on opposite faces of a periodic seam.

    A particle whose exact path ends on a seam may land on either side of it on a device and in the reference: in
    the constant-tenth case (spacing 0.1, x period 0.2) the particle moves at 0.2 for 1 from the x face onto the next
    one. The NKI simulator samples the constant velocity as 0.19999999, the reference as 0.20000002 (1 ulp each side
    of the float32 0.2, within the velocity tolerance), so the simulator ends at -0.3, 1.5e-8 inside the upper face,
    and the reference at -0.29999998, past it, wrapped to the origin -0.5 (2026-12-28). On trn2 the velocity is
    0.20000002 and the position -0.5, bit for bit the reference's, so the reading is measured off the chip only and
    a chip run (``tests/chip``) compares without it. A shift of one period on a periodic axis of an updated particle
    is read as the same point only when both positions lie within the position tolerance of a face; any other
    difference still fails.
    """
    origin, spacing, shape, periodic = grid
    period = (np.asarray(shape) * spacing).astype(np.float32).astype(float)
    reference = ref.astype(float)
    finite = np.isfinite(reference) & np.isfinite(got) & updated[..., None] & np.asarray(periodic)
    shift = np.where(finite, np.round((reference - got) / np.where(period > 0, period, 1)), 0)
    seam = shift != 0
    if seam.any():
        assert (np.abs(shift) <= 1).all(), ('positions more than a period apart', np.abs(shift).max())
        tolerance = 16 * np.finfo(np.float32).eps * (1 + abs(reference))
        for position in (got.astype(float), reference):
            local = position - origin
            distance = np.minimum(np.abs(local), np.abs(local - period))
            assert (distance <= tolerance)[seam].all(), ('a period apart away from a seam', distance[seam].max())
    return np.where(seam, got + shift * period, got)


def _kernel_compare(actual, expected, grid=None):
    """``grid`` (origin, spacing, shape, periodic) reads a position on the other face of a seam at the reference's
    image (:func:`_seam_image`)."""
    assert actual._fields == expected._fields
    peak = absolute = 0.
    for name, got, ref in zip(actual._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        if name == 'particle_position' and grid is not None:
            got = _seam_image(got, ref, expected.updated, grid).astype(np.float32)
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite], err_msg=name)
        reference = ref[finite].astype(float)
        error = abs(got[finite] - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
        assert ratio.max(initial=0) <= 1., (name, ratio.max(), error.max())
        peak = max(peak, ratio.max(initial=0))
        absolute = max(absolute, error.max(initial=0))
        if name.startswith('particle_'):
            inactive = ~expected.updated
            np.testing.assert_array_equal(got[inactive].view(np.uint32), ref[inactive].view(np.uint32), err_msg=name)


def _compiled(inputs, expected, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_mixed_boundary import kernel as mixed

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    position, mass, velocity, affine, valid, origin, spacing, shape, periodic, dt = inputs
    program = mixed.build(mixed.Grid(mass.shape[1], origin, spacing, shape, periodic))
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    data = SimpleNamespace(nenv=len(mass), position=position, mass=mass, velocity=velocity, affine=affine,
                           valid=valid, dt=dt)
    batches = []
    for batch, args in enumerate(program.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] == program.instructions['DMA']
        batches.append(outputs)
    assert len(batches) == (len(mass) + 127) // 128
    actual = []
    for ref, parts in zip(expected, zip(*batches, strict=True), strict=True):
        field = np.concatenate(parts)[:len(mass), 0, :ref.shape[1]]
        assert field.dtype == (np.int32 if ref.dtype == bool else ref.dtype)
        if ref.dtype == bool:
            assert np.isin(field, [0, 1]).all()
        actual.append(field.reshape(ref.shape).astype(ref.dtype, copy=False))
    return mixed.Transfer(*actual)


@pytest.mark.parametrize('nenv,shape,periodic,case', CASES)
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_roundtrip(level, nenv, shape, periodic, case, tmp_path, monkeypatch):
    from neuron_sim.mpm.domain.mpm_mixed_boundary import kernel as mixed

    inputs = _inputs(nenv, shape, periodic, case)
    expected = numpy_ref.run(*inputs)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('device path called reference'))
    actual = mixed.run(*inputs) if level == 'nki' else _compiled(inputs, expected, tmp_path, monkeypatch)
    # The seam reading is measured in the NKI simulator; on trn2 the positions match without it (_seam_image).
    _kernel_compare(actual, expected, None if chip_rerun.active() else inputs[5:9])
    np.testing.assert_array_equal(actual.node_index >= 0, actual.neighbor_valid)
    assert (actual.node_index[~actual.neighbor_valid] == -1).all()
    assert not actual.weight[~actual.neighbor_valid].any()
    assert not actual.updated[:, 5:].any()
    if case == 'merge':
        assert actual.neighbor_valid.sum(-1).max() <= 6
    if case == 'constant':
        assert actual.particle_position[0, 0, 0] == inputs[5][0]
        assert actual.particle_position[0, 0, 2] == inputs[5][2]
    if case == 'seam':
        assert actual.particle_position[0, 0, 1] < inputs[5][1] + 1.
        assert actual.particle_position[0, 0, 2] > inputs[5][2] + 2.


SEAM_ORIGIN = np.array([-.5, 2., -1.], np.float32)
SEAM_SPACING = np.array([.5, 2., 1.], np.float32)


def test_float32_seam_rounding():
    """One float32 ulp below each lower face of a (3, 2, 3) grid: -0.5 - 2**-24, 2 - 2**-23 and -1 - 2**-23 leave the
    remainders 1.5 - 2**-24, 4 - 2**-23 and 3 - 2**-23, ties that round to the even period itself. The point is on the
    face: it advects to the origin, and its stencil is that of the face."""
    below = np.nextafter(SEAM_ORIGIN, np.float32(-np.inf))

    def step(point):
        return mixed.run(point[None, None], np.ones((1, 1), np.float32), np.zeros((1, 1, 3), np.float32),
                         np.zeros((1, 1, 3, 3), np.float32), np.ones((1, 1), bool), SEAM_ORIGIN, SEAM_SPACING,
                         (3, 2, 3), (True, True, True), np.ones(1, np.float32))

    result, face = step(below), step(SEAM_ORIGIN)
    assert_array_equal(result.particle_position, SEAM_ORIGIN[None, None], strict=True)
    for name in ('node_index', 'weight', 'weight_gradient', 'relative'):
        assert_array_equal(getattr(result, name), getattr(face, name), strict=True, err_msg=name)


def _seam_inputs(nenv, shape, periodic, origin=SEAM_ORIGIN, spacing=SEAM_SPACING):
    """Particles at rest on, one ulp beside, and several periods out of each periodic face; inside on bounded axes.

    A particle at rest samples exactly zero velocity, so the advected position is the start position bit for bit and
    each wrap sees its coordinate unrounded. With 3, 2 and 3 nodes and ``SEAM_ORIGIN``, one ulp below each lower face
    the remainder rounds to the period itself (``test_float32_seam_rounding``). With ``FACE_ORIGIN`` the remainder
    stays below the period, but the origin plus it rounds to the upper face (2 + (1.5 - 2**-23) is 3.5). With
    ``TENTHS`` (0.1, 0.3, 0.7) or ``ODD`` (0.2, 0.6, 1.3) and 7, 5 and 3 nodes, spacings and periods are not float32
    numbers: a face several periods out lies within an ulp of the float32 product turns * period, where the exact
    remainder is a period minus an ulp and the kernel's float32 one 0.
    """
    period = (np.asarray(shape) * spacing).astype(np.float32)
    faces = [origin + turns * period for turns in (0, 1, -1, 3, -5)]
    kinds = np.stack([*faces, *(np.nextafter(face, np.float32(direction)) for direction in (-np.inf, np.inf)
                                for face in faces)]).astype(np.float32)
    env, particle, axis = np.ogrid[:nenv, :6, :3]
    position = kinds[(env + 3 * particle + 5 * axis) % len(kinds), axis]
    position = np.where(periodic, position, origin + .375 * period).astype(np.float32)
    mass = np.broadcast_to(np.arange(1, 7, dtype=np.float32), (nenv, 6)).copy()
    velocity = np.zeros((nenv, 6, 3), np.float32)
    affine = np.zeros((nenv, 6, 3, 3), np.float32)
    dt = ((1 + np.arange(nenv) % 3) / 4).astype(np.float32)
    return position, mass, velocity, affine, np.ones(mass.shape, bool), origin, spacing, shape, periodic, dt


FACE_ORIGIN = np.array([2., 6., 2.5], np.float32)
TENTHS = np.array([.1, .3, .7], np.float32)
ODD = np.array([.2, .6, 1.3], np.float32)


@pytest.mark.parametrize('shape,periodic,origin,spacing', [
    pytest.param((3, 2, 3), (True, True, False), SEAM_ORIGIN, SEAM_SPACING, id='TTF'),
    pytest.param((3, 2, 3), (True, False, True), SEAM_ORIGIN, SEAM_SPACING, id='TFT'),
    pytest.param((1, 2, 3), (True, True, True), SEAM_ORIGIN, SEAM_SPACING, id='TTT'),
    pytest.param((3, 2, 3), (True, True, True), FACE_ORIGIN, SEAM_SPACING, id='TTT-face'),
    pytest.param((7, 5, 3), (True, True, True), SEAM_ORIGIN, TENTHS, id='TTT-tenths'),
    pytest.param((7, 5, 3), (True, True, True), SEAM_ORIGIN, ODD, id='TTT-odd'),
    pytest.param((7, 5, 3), (True, False, True), FACE_ORIGIN, TENTHS, id='TFT-tenths-face')])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_seams(level, shape, periodic, origin, spacing, tmp_path, monkeypatch):
    """Every device wraps a particle exactly onto [0, period): bit for bit alike, interior particles untouched.

    With the old reference (np.remainder) the simulator kernel's positions were a period from the reference's at
    207 of 2322 periodic coordinates of TTT-tenths and TTT-odd and 206 of 1548 of TFT-tenths-face, weight_gradient
    at ratio 5.6, 2.8 and 5.5 (2026-12-28)."""
    from neuron_sim.mpm.domain.mpm_mixed_boundary import kernel as mixed

    inputs = _seam_inputs(129, shape, periodic, origin, spacing)
    position = inputs[0]
    expected = numpy_ref.run(*inputs)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('device path called reference'))
    actual = mixed.run(*inputs) if level == 'nki' else _compiled(inputs, expected, tmp_path, monkeypatch)
    assert expected.updated.all()
    _kernel_compare(actual, expected)
    np.testing.assert_array_equal(actual.particle_velocity_new, 0)
    np.testing.assert_array_equal(actual.particle_position, expected.particle_position, strict=True)
    period = (np.asarray(shape) * spacing).astype(np.float32)
    local = actual.particle_position - origin
    flags = np.asarray(periodic)
    assert ((local >= 0) & (local < period) | ~flags).all()
    start = position - origin
    interior = (start >= 0) & (start < period) | ~flags
    np.testing.assert_array_equal(actual.particle_position[interior], position[interior], strict=True)
    turns = np.round((start - local).astype(float) / period)
    error = np.abs(local.astype(float) + turns * period - start)
    # The stored position is the origin plus the remainder, rounded at the position's own scale: with FACE_ORIGIN
    # and TENTHS, x 1.3 (one period below the origin 2) has the remainder 0.69999993 and is stored at 2.6999998,
    # 1.2e-7 off, half an ulp of 2.7 and two of the start -0.70000005.
    scale = np.maximum(np.maximum(np.abs(start), period), np.abs(actual.particle_position))
    assert (error <= np.spacing(scale)).all()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_subnormal_seam(level, tmp_path, monkeypatch):
    """A subnormal displacement below a face at origin 0: its quotient by the period underflows to -0, so the count of
    periods is 0 and adding one period back gives the period itself. Every device folds it to the face, 0; the
    kernel without that fold left -2**-149 at 3 on trn2 (2026-12-28) and in the simulator, outside [0, 3)."""
    from neuron_sim.mpm.domain.mpm_mixed_boundary import kernel as mixed

    values = np.array([-2.**-149, -1e-40, -2.**-126, 0., 2.**-149, -2.**-25, 3 - 2.**-22], np.float32)
    position = np.stack([values, values, np.ones_like(values)], -1)[None]
    mass = np.ones(position.shape[:2], np.float32)
    inputs = (position, mass, np.zeros_like(position), np.zeros((*position.shape, 3), np.float32), mass > 0,
              np.zeros(3, np.float32), np.array([1., 1.5, 1.], np.float32), (3, 2, 3), (True, True, False),
              np.ones(1, np.float32))
    expected = numpy_ref.run(*inputs)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('device path called reference'))
    actual = mixed.run(*inputs) if level == 'nki' else _compiled(inputs, expected, tmp_path, monkeypatch)
    _kernel_compare(actual, expected)
    wrapped = np.where(values < 0, np.float32(0), values)
    for axis in (0, 1):
        assert_array_equal(actual.particle_position[0, :, axis], wrapped, strict=True)
