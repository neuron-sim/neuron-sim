"""Independent sliced Gauss integrals and world-space nodal transfers.

The kernel cases execute both backends and compare all moving-domain ports to the reference.
"""

import subprocess
from importlib.util import find_spec
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_moving_domain import static as ports
from neuron_sim.mpm.domain.mpm_moving_domain import reference as moving
from neuron_sim.mpm.domain.mpm_moving_domain.reference import Frame, Transfer, run
from tests.support import compiled
from tests.support.chip_probe import resources

SHAPE = (7, 5, 4)
STEP = np.array([0.5, 1, 2])
NODES = np.indices(SHAPE).reshape(3, -1).T * STEP
REST = moving.Frame([0, 0, 0], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0])
ROTATION = np.eye(3)[[2, 0, 1]]
TURN = moving.Frame([2, -1, 3], [.5, .5, .5, .5], [.5, -.25, .125], [.25, 0, -.125])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected):
    assert actual.shape == np.shape(expected)
    assert actual.dtype in (np.float32, np.float64)
    error = np.abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1)


def _reference_case(dtype, centers, batch=1):
    size = (batch, len(centers))
    position = np.broadcast_to(np.array(centers, dtype), (*size, 3)).copy()
    axes = np.array([[.5, .25, 0], [0, .75, 0], [0, 0, .875]], dtype)
    mass = np.broadcast_to(np.arange(1, len(centers) + 1, dtype=dtype), size).copy()
    affine = np.array([[.125, .25, -.125], [0, .25, .125], [-.25, 0, .125]], dtype)
    return dict(position=position, half_axes=np.broadcast_to(axes, (*size, 3, 3)).copy(), mass=mass,
                velocity=mass[..., None] * np.array([.375, -.25, .25], dtype),
                affine=mass[..., None, None] * affine, valid=np.ones(size, bool), frame=REST, frame_out=REST,
                spacing=STEP, grid_shape=SHAPE, dt=.125)


def _gauss(lower, upper, cuts):
    if lower >= upper:
        return
    breaks = sorted({lower, upper, *(cut for cut in cuts if lower < cut < upper)})
    for left, right in pairwise(breaks):
        half = (right - left) / 2
        for sign in (-1, 1):
            yield (left + right) / 2 + sign * half / np.sqrt(3), half


def _slices(center, axes):
    """Slice a sheared box by y, splitting where either x edge meets a knot."""
    width, height, depth = axes.diagonal()
    shear = axes[0, 1] / height
    knots = [np.unique(column) for column in NODES.T]
    cuts = list(knots[1])
    if shear:
        for edge in (center[0] - width, center[0] + width):
            cuts.extend(center[1] + (knots[0] - edge) / shear)
    for second, dy in _gauss(max(0, center[1] - height), min(knots[1][-1], center[1] + height), cuts):
        mid = center[0] + shear * (second - center[1])
        for first, dx in _gauss(max(0, mid - width), min(knots[0][-1], mid + width), knots[0]):
            for third, dz in _gauss(max(0, center[2] - depth), min(knots[2][-1], center[2] + depth), knots[2]):
                yield (first, second, third), dx * dy * dz


def _reference(samples):
    points, measure = zip(*samples, strict=True)
    fraction = np.asarray(measure) / sum(measure)
    distance = np.array(points)[:, None] - NODES
    hats = np.maximum(0, 1 - np.abs(distance) / STEP)
    slopes = np.where(hats > 0, -np.sign(distance) / STEP, 0)
    gradient = slopes * np.roll(hats, 1, axis=-1) * np.roll(hats, 2, axis=-1)
    return fraction @ hats.prod(axis=-1), np.einsum('q,qna->na', fraction, gradient)


def _support(result, particle, weight, gradient):
    live = result.neighbor_valid[0, particle]
    nodes = np.flatnonzero((weight > 0) | (gradient != 0).any(axis=1))
    np.testing.assert_array_equal(result.node_index[0, particle, live], nodes)
    np.testing.assert_array_equal(result.node_index[0, particle, ~live], -1)
    np.testing.assert_array_equal(result.weight[0, particle, ~live], 0)
    np.testing.assert_array_equal(result.weight_gradient[0, particle, ~live], 0)
    _check(result.weight[0, particle, live], weight[nodes])
    _check(result.weight_gradient[0, particle, live], gradient[nodes])


@pytest.mark.parametrize('center', [(1.375, 1.625, 2.5), (-.125, .375, 1.75), (2.75, 3.75, 5.75)])
def test_sliced_box(dtype, center):
    case = _reference_case(dtype, [center])
    result = moving.run(**case)
    weight, gradient = _reference(_slices(np.array(center), case['half_axes'][0, 0].astype(float)))
    _support(result, 0, weight, gradient)
    _check(result.grid_mass[0], weight)
    _check(result.weight.sum(axis=2), np.ones((1, 1)))
    _check(result.weight_gradient.sum(axis=2), np.zeros((1, 1, 3)))
    _check(result.particle_affine_new, case['affine'])
    average = case['velocity'][0, 0] + case['affine'][0, 0] @ (weight @ NODES - center)
    _check(result.particle_velocity_new[0, 0], average)


def _diamond():
    mid = np.sqrt(2)
    radius = mid / 2
    cuts = [mid, *np.unique(NODES[:, 1])]
    for knot in np.unique(NODES[:, 0]):
        reach = radius - abs(knot - mid)
        if reach > 0:
            cuts.extend((mid - reach, mid + reach))
    for second, dy in _gauss(mid - radius, mid + radius, cuts):
        width = radius - abs(second - mid)
        for first, dx in _gauss(mid - width, mid + width, np.unique(NODES[:, 0])):
            for third, dz in _gauss(1.5, 3.5, [2]):
                yield (first, second, third), dx * dy * dz


def test_rotated_square(dtype):
    case = _reference_case(dtype, [[0, 2, 2.5]])
    frame = REST._replace(quat=[np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
    case.update(half_axes=np.array([[[.5, .5, 1]]], dtype), frame=frame, frame_out=frame)
    result = moving.run(**case)
    _support(result, 0, *_reference(_diamond()))
    _check(result.particle_velocity_new, case['velocity'])
    _check(result.particle_affine_new, case['affine'])
    _check(result.particle_position, case['position'] + case['dt'] * case['velocity'])


def test_oblique_three_axes(dtype):
    case = _reference_case(dtype, [[1.25, 1.5, 3]])
    axes = np.array([[.125, -.0625, .03125], [.0625, .25, .125], [-.25, .125, .5]])
    case['half_axes'][0, 0] = axes
    samples = ((case['position'][0, 0] + axes @ signs / np.sqrt(3), 1) for signs in product((-1, 1), repeat=3))
    _support(moving.run(**case), 0, *_reference(samples))


def test_static_axis_aligned(dtype):
    case = _reference_case(dtype, [[1.5, 2, 3]])
    case['half_axes'] = np.array([[[1.5, 2, 3]]], dtype)
    result = moving.run(**case, nneighbor=len(NODES))
    _support(result, 0, *_reference(_slices(np.array([1.5, 2, 3]), np.diag([1.5, 2, 3]))))
    np.testing.assert_array_equal(result.node_index[0, 0], np.arange(len(NODES)))
    _check(result.particle_velocity_new, case['velocity'])
    _check(result.particle_affine_new, case['affine'])
    with pytest.raises(ValueError, match='nneighbor'):
        moving.run(**case, nneighbor=len(NODES) - 1)


def test_world_nodes(dtype):
    centers = np.array([[1.375, 1.625, 2.5], [1.625, 2.125, 2.75]])
    case = _reference_case(dtype, centers)
    axes = case['half_axes'][0].astype(float)
    output = moving.Frame([-1, 1, 2], [.5, -.5, -.5, -.5], [.25, .5, -.25], [0, .25, .125])
    case.update(frame=TURN, frame_out=output)
    case['position'][0] = centers @ ROTATION.T + TURN.origin
    case['half_axes'][0] = ROTATION @ axes
    result = moving.run(**case)
    np.testing.assert_array_equal(result.local_position[0], centers)
    np.testing.assert_array_equal(result.local_half_axes[0], axes)
    drift = TURN.velocity + np.cross(TURN.omega, case['position'][0] - TURN.origin)
    slip = (case['velocity'][0] - drift) @ ROTATION
    np.testing.assert_array_equal(result.relative_velocity[0], slip)
    spin_in = np.cross(TURN.omega, np.eye(3)).T
    np.testing.assert_array_equal(result.relative_affine[0], ROTATION.T @ (case['affine'][0] - spin_in) @ ROTATION)
    world = NODES @ ROTATION.T + TURN.origin
    transport = TURN.velocity + np.cross(TURN.omega, world - TURN.origin)
    mass = np.zeros(len(world))
    momentum = np.zeros_like(world)
    integrals = []
    for particle, center in enumerate(centers):
        weight, gradient = _reference(_slices(center, axes[particle]))
        _support(result, particle, weight, gradient)
        integrals.append((weight, gradient))
        amount = weight * case['mass'][0, particle]
        arm = world - case['position'][0, particle]
        velocity = case['velocity'][0, particle] + arm @ case['affine'][0, particle].T
        mass += amount
        momentum += amount[:, None] * velocity
    relative = (momentum - mass[:, None] * transport) @ ROTATION
    speed = np.divide(relative, mass[:, None], out=np.zeros_like(relative), where=mass[:, None] > 0)
    _check(result.grid_mass[0], mass)
    _check(result.grid_momentum[0], relative)
    _check(result.grid_velocity[0], speed)
    _check(result.grid_momentum.sum(axis=1)[0], case['mass'][0] @ slip)
    for particle, (weight, gradient) in enumerate(integrals):
        local = centers[particle] + case['dt'] * (weight @ speed)
        arm = ROTATION.T @ local
        _check(result.particle_position[0, particle], output.origin + arm)
        _check(result.particle_velocity_new[0, particle],
               output.velocity + np.cross(output.omega, arm) + ROTATION.T @ (weight @ speed))
        spin = np.cross(output.omega, np.eye(3)).T
        _check(result.particle_affine_new[0, particle], spin + ROTATION.T @ (speed.T @ gradient) @ ROTATION)


def test_rigid_transport(dtype):
    case = _reference_case(dtype, [[1, 2, 3]])
    case.update(frame=TURN, frame_out=REST)
    case['position'][0, 0] = TURN.origin + ROTATION @ np.array([1, 2, 3])
    case['velocity'][:] = TURN.velocity + np.cross(TURN.omega, case['position'] - TURN.origin)
    case['affine'][:] = np.cross(TURN.omega, np.eye(3)).T
    result = moving.run(**case)
    np.testing.assert_array_equal(result.particle_position, [[[1, 2, 3]]])
    for field in (result.grid_momentum, result.grid_velocity, result.particle_velocity_new, result.particle_affine_new):
        np.testing.assert_array_equal(field, 0)


def test_crossing_rebuild(dtype):
    case = _reference_case(dtype, [[.875, 1.625, 2.5]])
    case['affine'].fill(0)
    case['velocity'][:] = [2, 0, 0]
    case.update(dt=1, frame=REST._replace(velocity=[1, 0, 0]),
                frame_out=REST._replace(origin=[1, 0, 0], velocity=[1, 0, 0]))
    first = moving.run(**case)
    _check(first.particle_position, np.array([[[2.875, 1.625, 2.5]]]))
    _check(first.particle_velocity_new, case['velocity'])
    case.update(position=first.particle_position, velocity=first.particle_velocity_new,
                affine=first.particle_affine_new, frame=case['frame_out'],
                frame_out=case['frame_out']._replace(origin=[2, 0, 0]))
    second = moving.run(**case)
    np.testing.assert_array_equal(second.node_index, first.node_index + 2 * SHAPE[1] * SHAPE[2])
    _check(second.particle_position, np.array([[[4.875, 1.625, 2.5]]]))
    np.testing.assert_array_equal(second.grid_mass[:, :2 * SHAPE[1] * SHAPE[2]], 0)


def test_knot_point(dtype):
    case = _reference_case(dtype, [[0, 1, 2]])
    case['half_axes'].fill(0)
    result = moving.run(**case)
    weight = np.zeros(len(NODES))
    gradient = np.zeros_like(NODES)
    weight[5] = 1
    gradient[[5, 25], 0] = [-2, 2]
    gradient[[1, 9], 1] = [-.5, .5]
    gradient[[4, 6], 2] = [-.25, .25]
    _support(result, 0, weight, gradient)
    np.testing.assert_array_equal(result.grid_velocity[0, weight == 0], 0)
    np.testing.assert_array_equal(result.particle_velocity_new, case['velocity'])


def test_no_response(dtype):
    case = _reference_case(dtype, [[-.75, 1, 2], [1, 1, 1], [1, 2, 2]])
    case['mass'][0, 1] = 0
    case['valid'][0, 2] = False
    case['frame_out'] = TURN
    for name in ('position', 'velocity', 'affine', 'half_axes'):
        case[name][0, 2] = np.nan
    result = moving.run(**case)
    assert result.node_index.shape == (1, 3, 0)
    assert not result.updated.any()
    np.testing.assert_array_equal(result.grid_mass, 0)
    for actual, key in zip(result[-3:], ('position', 'velocity', 'affine'), strict=True):
        assert actual.tobytes() == case[key].tobytes()


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_environment_isolation(dtype, batch):
    case = _reference_case(dtype, [[1.25, 1.5, 3], [1.25, 1.5, 3]], batch)
    case['half_axes'] = np.full_like(case['position'], .125)
    case['affine'].fill(0)
    shift = np.arange(batch, dtype=dtype)[:, None] * np.array([.125, -.25, .5], dtype)
    case['frame'] = REST._replace(origin=shift, velocity=shift)
    case['frame_out'] = REST._replace(origin=shift * 1.125, velocity=shift)
    case['position'] += shift[:, None]
    case['velocity'] += shift[:, None]
    case['valid'][-1, 1] = False
    result = moving.run(**case, nneighbor=12)
    np.testing.assert_array_equal(result.updated, case['valid'])
    np.testing.assert_array_equal(result.grid_mass.sum(axis=1), np.where(np.arange(batch) == batch - 1, 1, 3))
    expected = np.broadcast_to(np.array([.625, -5 / 12, 5 / 12]), (batch, 3)).copy()
    expected[-1] = [.375, -.25, .25]
    _check(result.particle_velocity_new[:, 0], expected + shift)
    _check(result.particle_position[:, 0], case['position'][:, 0] + .125 * (expected + shift))
    assert result.node_index.dtype == np.int32
    assert result.neighbor_valid.dtype == result.updated.dtype == np.bool_
    assert all(field.dtype == dtype for field in result if field.dtype.kind == 'f')
    np.testing.assert_array_equal(result.node_index[..., 8:], -1)
    np.testing.assert_array_equal(result.neighbor_valid, result.node_index >= 0)


def test_binding():
    assert moving.BINDING is ports.BINDING
    assert ports.STAGES == ()
    assert ports.BINDING.writes == moving.Transfer._fields


STATIC = Frame((0, 0, 0), (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))
END = Frame((.5, -.25, .125), (.8, .6, 0, 0), (-.25, .125, .375), (.125, 0, -.25))
LIMIT = 16 * np.finfo(np.float32).eps


def _kernel_case(name, size):
    from neuron_sim.mpm.domain.mpm_moving_domain import kernel as domain

    GRID = domain.Grid(2, (1., .75, 1.25), (3, 2, 2))
    env = np.arange(size, dtype=np.float32)
    position = np.tile(np.array([[.92, .38, .66], [1.41, .26, .45]], np.float32), (size, 1, 1))
    axes = np.tile(np.diag(np.array([.28, .14, .21], np.float32)), (size, 2, 1, 1))
    mass = np.tile(np.array([1.25, .75], np.float32), (size, 1))
    velocity = np.tile(np.array([[.5, -.25, .375], [-.25, .125, .25]], np.float32), (size, 1, 1))
    affine = np.tile(np.array([[.125, .25, -.375], [.375, -.25, .125], [.25, 0, -.125]], np.float32),
                     (size, 2, 1, 1))
    affine[:, 1] *= -.5
    valid = mass > 0
    frame, end = STATIC, END
    if name in ('skew', 'clip', 'rotation', 'batch'):
        axes[:, 0] = [[.24, -.11, .06], [.08, .16, -.05], [-.04, .09, .19]]
        axes[:, 1, 1, 0] = -.07
    if name == 'static':
        end = STATIC
    elif name == 'diamond':
        position[:, 0] = [1., .375, .625]
        position[:, 0, 0] = [1., .875, .75, .5, 1.125, 1.25, 1.5, 1.]
        axes[:, 0] = [[.25, .25, 0], [-.25, .25, 0], [0, 0, .25]]
        axes[-1, 0] = np.diag([.25, .25, 0])
    elif name == 'point':
        axes.fill(0)
        position[:, 0] = [1., 0., .625]
    elif name == 'clip':
        position[:, 0] = [1.09, .07, 1.18]
        position[:, 1, 0] = 2.5
    elif name == 'rotation':
        frame = Frame((.1, -.2, .05), (1., 1., 1., 1.), (.25, -.5, .125), (.125, -.25, .375))
        position[:] = position[..., [2, 0, 1]] + frame.origin
    elif name == 'oblique':
        frame = Frame((.25, -.42, 0.), (2., 0., 0., .45), (.25, 0., -.125), (.25, .125, -.25))
    elif name == 'invalid':
        valid[::2, 0] = False
        mass[1::2, 1] = 0.
        mass[0, 1] = -1.
        position[~valid] = [-0., np.inf, np.nan]
        axes[~valid] = np.nan
        velocity[mass <= 0] = [-np.inf, -0., np.nan]
        affine[mass <= 0] = np.nan
    elif name == 'batch':
        origin = np.stack((env / 512, (env % 5) / 64, (env % 7) / 128), axis=1)
        frame = STATIC._replace(origin=origin, velocity=origin * .75, omega=-origin)
        end = END._replace(origin=-origin, velocity=origin)
        position[:, 0, 0] += (env % 11) / 32
        axes[:, 0, 0, 1] -= env / 4096
        velocity[:, 1, 0] += env / 256
        valid[:, 1] = env % 3 != 0
    elif name == 'switch':
        position[:, 0, 0] = .48
    elif name == 'subnormal':
        # point particles of 2**-100 kg 2**-12 cells past node (1, 0, 0) on every axis: node (2, 1, 1) gets weights
        # 2**-36 of their masses, a subnormal 2**-136 kg
        axes.fill(0)
        spacing = np.array(GRID.spacing, np.float32)
        position[:] = np.array([1., 0., 0.], np.float32) * spacing + np.float32(2.**-12) * spacing
        mass *= np.float32(2.**-100)
    elif name != 'skew':
        raise ValueError(name)
    return position, axes, mass, velocity, affine, valid, frame, end, GRID.spacing, GRID.grid_shape, (env % 4 + 1) / 32


@pytest.fixture(scope='module')
def program():
    from neuron_sim.mpm.domain.mpm_moving_domain import kernel as domain
    from neuron_sim.runtime.conv import CAPACITY

    GRID = domain.Grid(2, (1., .75, 1.25), (3, 2, 2))
    kernel = domain.build(GRID)
    assert kernel.writes == Transfer._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    return kernel


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory, program):
    from nki import _config

    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(args):
            with simulator_only():
                return program.simulate_batch(*args)
        return simulate
    folder = tmp_path_factory.mktemp('moving_domain')
    compile_trn2 = compiled.namespace()['compile_trn2']
    initial = next(program.batches(_data(program, _kernel_case('skew', 7))))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        path, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak
    assert stats['instructions']['DMA'] == program.instructions['DMA'] == 27
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(first))]

    def replay(args):
        for name, value in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
                        '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                        '--act-root-json', package / 'pwp/pwp_bin_trainium/act_info.json',
                        '--dve-root-json', package / 'dve/dve_bin_gen3/dve_info.json'],
                       cwd=work, check=True, timeout=60)
        return tuple(np.load(output) for output in outputs)

    for value, reference in zip(replay(initial), first, strict=True):
        np.testing.assert_array_equal(value, reference, strict=True)
    return replay


def _data(program, inputs):
    from neuron_sim.mpm.domain.mpm_moving_domain import kernel as domain

    size = len(inputs[0])
    return SimpleNamespace(nenv=size, **dict(zip(program.reads[:6], inputs[:6], strict=True)),
                           frame=domain.pack_frame(inputs[6], size), frame_out=domain.pack_frame(inputs[7], size),
                           dt=inputs[-1])


def _execute(program, launch, inputs):
    from neuron_sim.mpm.domain.mpm_moving_domain import kernel as domain

    GRID = domain.Grid(2, (1., .75, 1.25), (3, 2, 2))
    size = len(inputs[0])
    data = _data(program, inputs)
    expected = run(*inputs, nneighbor=int(np.prod(GRID.grid_shape)))
    batches = [launch(args) for args in program.batches(data)]
    assert len(batches) == (size + 127) // 128
    worst = (0., '')
    actual = []
    for field, chunks, reference in zip(program.writes, zip(*batches, strict=True), expected, strict=True):
        values = np.concatenate(chunks).reshape(-1, *reference.shape[1:])
        np.testing.assert_array_equal(values[size:], np.broadcast_to(values[0], values[size:].shape))
        value = values[:size]
        actual.append(value)
        if reference.dtype.kind != 'f':
            assert value.dtype == np.int32
            np.testing.assert_array_equal(value, reference, err_msg=field)
            continue
        assert reference.dtype == value.dtype == np.float32
        if field in ('particle_position', 'particle_velocity_new', 'particle_affine_new'):
            keep = ~expected.updated
            np.testing.assert_array_equal(value[keep].view(np.uint32), reference[keep].view(np.uint32), err_msg=field)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite], err_msg=field)
        target = reference[finite].astype(np.float64)
        ratio = np.abs(value[finite] - target) / ((1 + np.abs(target)) * LIMIT)
        maximum = float(ratio.max(initial=0.))
        assert maximum <= 1., (field, maximum, value[finite][ratio.argmax()], target[ratio.argmax()])
        worst = max(worst, (maximum, field))
    return Transfer(*actual)


@pytest.mark.parametrize('name,size', [('static', 1), ('point', 1), ('skew', 7), ('clip', 1), ('rotation', 7),
                                       ('oblique', 1), ('invalid', 7), ('batch', 129), ('switch', 1), ('diamond', 8),
                                       ('subnormal', 7)])
def test_transfer(program, launch, name, size):
    inputs = _kernel_case(name, size)
    first = _execute(program, launch, inputs)
    if name == 'subnormal':
        subnormal = (first.grid_mass > 0) & (first.grid_mass <= np.finfo(np.float32).tiny)
        assert subnormal.sum() == size
        np.testing.assert_array_equal(first.grid_velocity[subnormal], 0)
    if name == 'switch':
        frame = Frame((-.68, 0., 0.), (1., 0., 0., 0.), (.25, -.125, 0.), (0., .125, -.25))
        second = _execute(program, launch, (*inputs[:6], frame, STATIC, *inputs[8:]))
        assert not np.array_equal(first.node_index, second.node_index)
        assert not np.array_equal(first.particle_velocity_new, second.particle_velocity_new)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): relative
    velocity 0, and the particles' gather is finite. The kernel multiplied its momentum by a reciprocal that
    overflows (an infinite grid velocity, sampled into the particles); the kernel case 'subnormal' checks the device
    (2026-12-28)."""
    spacing = np.array([1., .75, 1.25], np.float32)
    position = np.tile(np.array([1., 0., 0.], np.float32) * spacing + np.float32(2.**-12) * spacing, (3, 2, 1))
    axes = np.zeros((3, 2, 3, 3), np.float32)
    mass = np.tile(np.array([1.25, .75], np.float32) * np.float32(2.**-100), (3, 1))
    velocity = np.tile(np.array([[.5, -.25, .375], [-.25, .125, .25]], np.float32), (3, 1, 1))
    affine = np.zeros((3, 2, 3, 3), np.float32)
    result = run(position, axes, mass, velocity, affine, mass > 0, STATIC, END, spacing, (3, 2, 2), np.float32(.03),
                 nneighbor=12)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 3
    np.testing.assert_array_equal(result.grid_velocity[subnormal], 0)
    for field in result:
        assert np.isfinite(field).all()
