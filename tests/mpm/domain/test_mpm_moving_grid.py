"""World-space and closed-form checks for moving-grid affine transfer.

The kernel cases compare every runtime transfer field, including the physical tail batch.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_domain_transfer import reference as domain
from neuron_sim.mpm.domain.mpm_moving_grid.reference import Frame, Transfer, run

ZERO = (0, 0, 0)
STATIC = Frame(ZERO, (1, 0, 0, 0), ZERO, ZERO)
MOVING = Frame((3, -2, 1), (0.5, 0.5, 0.5, 0.5), (1, -1, 2), (0.5, 1, -0.25))
SHAPE = (5, 4, 6)
SPACING = np.array([0.5, 2, 1])
GRADIENT = np.array([[1, -0.5, 0.25], [0, 0.5, -1], [0.25, 0, -0.5]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _rotation(frame):
    matrix = np.empty((3, 3))
    for column, axis in enumerate(np.eye(3)):
        rotated = np.empty(3)
        mujoco.mju_rotVecQuat(rotated, axis, np.asarray(frame.quat, float))
        matrix[:, column] = rotated
    return matrix


def _spin(frame):
    first, second, third = frame.omega
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def _particles(dtype, points, velocity=ZERO, gradient=GRADIENT):
    position = np.array([points], dtype)
    mass = np.ones(position.shape[:2], dtype)
    speed = np.broadcast_to(np.asarray(velocity, dtype), position.shape).copy()
    affine = np.broadcast_to(np.asarray(gradient, dtype), (*position.shape, 3)).copy()
    return position, mass, speed, affine, mass > 0


def _check(actual, reference, dtype):
    assert actual.dtype == dtype
    assert actual.shape == reference.shape
    ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max(initial=0)


def test_static_full_affine(dtype):
    fields = _particles(dtype, [[1, 2, 2]], (1, 2, -1))
    result = run(*fields, STATIC, STATIC, SPACING, SHAPE, 0.25)
    assert_array_equal(result.status, domain.INTERIOR)
    assert_array_equal(result.neighbor_valid, True)
    assert_array_equal(result.node_index[0, 0], [np.ravel_multi_index((xx, yy, zz), SHAPE)
                                                for xx in range(1, 4) for yy in range(3) for zz in range(1, 4)])
    assert_array_equal(result.grid_mass.sum(), 1)
    assert_array_equal(result.grid_momentum.sum(axis=1), fields[2][:, 0])
    assert_array_equal(result.relative_affine_new, fields[3])
    assert_array_equal(result.particle_velocity_new, fields[2])
    assert_array_equal(result.particle_position, fields[0] + fields[2] / 4)


def test_common_translation(dtype):
    frame = Frame((1, -3, 2), STATIC.quat, (2, -1, 3), ZERO)
    end = frame._replace(origin=(2, -3.5, 3.5))
    fields = _particles(dtype, [[2, -1, 4], [3, 1, 5]], frame.velocity, 0)
    result = run(*fields, frame, end, 1, SHAPE, 0.5)
    assert_array_equal(result.relative_velocity, 0)
    assert_array_equal(result.grid_momentum, 0)
    assert_array_equal(result.grid_mass.sum(), 2)
    assert_array_equal(result.particle_position, fields[0] + fields[2] / 2)
    assert_array_equal(result.particle_velocity_new, fields[2])


def test_rigid_rotation(dtype):
    local = np.array([[1, 2, 2], [1, 3, 2]])
    arms = local @ _rotation(MOVING).T
    fields = _particles(dtype, MOVING.origin + arms, MOVING.velocity + np.cross(MOVING.omega, arms), _spin(MOVING))
    end = Frame((-1, 2, 0), (0, 0, 1, 0), (-1, 1, 2), (1, 0.5, 0))
    result = run(*fields, MOVING, end, SPACING, SHAPE, 0.125)
    assert_array_equal(result.updated, True)
    assert_array_equal(result.local_position[0], local)
    assert_array_equal(result.relative_velocity, 0)
    assert_array_equal(result.relative_affine, 0)
    assert_array_equal(result.grid_momentum, 0)
    new_arms = local @ _rotation(end).T
    assert_array_equal(result.particle_position[0], end.origin + new_arms)
    assert_array_equal(result.particle_velocity_new[0], end.velocity + np.cross(end.omega, new_arms))
    assert_array_equal(result.particle_affine_new[0], [_spin(end)] * 2)


def _basis(distance):
    if distance <= 0.5:
        return 0.75 - distance**2
    return 0.5 * max(1.5 - distance, 0)**2


def test_world_node_reconstruction(dtype, record_property):
    end = Frame((-1, 3, 0), (0.8, 0, 0.6, 0), (1, 0, -2), (-0.5, 0.25, 1))
    rotation = _rotation(MOVING)
    points = np.array([[1, 2.5, 2], [1.25, 3, 2.25]]) @ rotation.T + MOVING.origin
    fields = _particles(dtype, points, [[1, -2, 0.5], [0, 1, 2]], [GRADIENT, -GRADIENT.T])
    fields[1][0, 1] = 2
    result = run(*fields, MOVING, end, SPACING, SHAPE, 0.25)
    nodes = np.array(list(np.ndindex(SHAPE))) * SPACING
    world_nodes = nodes @ rotation.T + MOVING.origin
    weights = np.zeros((2, len(nodes)))
    mass = np.zeros(len(nodes))
    momentum = np.zeros_like(nodes, dtype=float)
    for particle, point in enumerate(points):
        for node, world in enumerate(world_nodes):
            distance = abs((world - point) @ rotation / SPACING)
            weight = np.prod([_basis(radius) for radius in distance])
            weights[particle, node] = weight
            amount = weight * fields[1][0, particle]
            mass[node] += amount
            flow = fields[2][0, particle] + fields[3][0, particle] @ (world - point)
            transport = MOVING.velocity + np.cross(MOVING.omega, world - MOVING.origin)
            momentum[node] += amount * (flow - transport) @ rotation
    grid = np.divide(momentum, mass[:, None], out=np.zeros_like(momentum), where=mass[:, None] > 0)
    local = (points - MOVING.origin) @ rotation
    fitted = weights @ grid
    slope = np.array([grid.T @ (row[:, None] * (nodes - point)) * 4 / SPACING**2
                      for row, point in zip(weights, local, strict=True)])
    final = _rotation(end)
    arms = (local + fitted / 4) @ final.T
    expected = {
        'grid_mass': mass, 'grid_momentum': momentum, 'grid_velocity': grid,
        'relative_velocity_new': fitted, 'relative_affine_new': slope,
        'particle_position': arms + end.origin,
        'particle_velocity_new': end.velocity + np.cross(end.omega, arms) + fitted @ final.T,
        'particle_affine_new': final @ slope @ final.T + _spin(end),
    }
    peak = max(_check(getattr(result, name)[0], value, dtype) for name, value in expected.items())
    record_property('max_ratio', float(peak))


def test_clipped_fit(dtype, record_property):
    fields = _particles(dtype, [[0, 2, 2]], (1, 2, 3))
    result = run(*fields, STATIC, STATIC, SPACING, SHAPE, 0.5)
    assert_array_equal(result.status, domain.TRUNCATED)
    assert_array_equal(result.weight_sum, 7 / 8)
    assert_array_equal(result.node_index[~result.neighbor_valid], -1)
    assert_array_equal(result.weight[~result.neighbor_valid], 0)
    mass = result.grid_mass.reshape(SHAPE).sum(axis=(1, 2))
    peak = max(_check(mass, np.array([6, 1, 0, 0, 0]) / 7, dtype),
               _check(result.particle_affine_new, fields[3], dtype),
               _check(result.particle_velocity_new, fields[2], dtype))
    record_property('max_ratio', float(peak))


def test_single_plane(dtype):
    fields = _particles(dtype, [[-1, 1, 1]], (1, 2, 3))
    result = run(*fields, STATIC, STATIC, 1, (1, 3, 3), 0)
    assert_array_equal(result.status, domain.TRUNCATED)
    assert_array_equal(result.grid_mass.sum(), 1)
    assert_array_equal(result.relative_affine_new[..., 0], 0)
    assert_array_equal(result.relative_affine_new[..., 1:], fields[3][..., 1:])
    assert_array_equal(result.particle_velocity_new, fields[2] + GRADIENT[:, 0])


def test_single_node(dtype):
    fields = _particles(dtype, [[0.25, -0.5, 0]], (1, -2, 3))
    result = run(*fields, STATIC, MOVING, 1, (1, 1, 1), 0)
    assert_array_equal(result.grid_mass, 1)
    assert_array_equal(result.relative_velocity_new, fields[2] - fields[0] @ GRADIENT.T)
    assert_array_equal(result.relative_affine_new, 0)
    assert_array_equal(result.particle_affine_new[0, 0], _spin(MOVING))


def test_oblique_input(dtype, record_property):
    frame = MOVING._replace(quat=(0.8, 0.36, 0.48, 0))
    rotation = _rotation(frame)
    fields = _particles(dtype, [frame.origin + rotation @ [1, 1, 1]], (1, -1, 0))
    result = run(*fields, frame, STATIC, 1, SHAPE, 0.125)
    arm = fields[0].astype(float) - frame.origin
    relative = (fields[2] - frame.velocity - np.cross(frame.omega, arm)) @ rotation
    gradient = rotation.T @ (fields[3] - _spin(frame)) @ rotation
    assert_array_equal(result.status, domain.INTERIOR)
    peak = max(_check(result.local_position, arm @ rotation, dtype),
               _check(result.relative_velocity, relative, dtype),
               _check(result.relative_affine, gradient, dtype),
               _check(result.particle_affine_new, gradient, dtype),
               _check(result.particle_position, arm @ rotation + relative / 8, dtype))
    record_property('max_ratio', float(peak))


@pytest.mark.parametrize('shape', [SHAPE, (3, 0, 2)])
def test_no_commit(dtype, shape):
    fields = _particles(dtype, [[-1.5, 1, 1], [9, 1, 1], [1, 1, 1], [2, 1, 1]], (1, 0, 2))
    fields[1][0, 2] = 0
    fields[4][0, 3] = False
    fields[2][0, 3] = np.nan
    result = run(*fields, STATIC, MOVING, 1, shape, 1)
    first = domain.ZERO_WEIGHT if shape == SHAPE else domain.OUTSIDE
    assert_array_equal(result.status, [[first, domain.OUTSIDE, domain.INACTIVE, domain.INACTIVE]])
    assert_array_equal(result.updated, False)
    assert_array_equal(result.grid_mass, 0)
    assert_array_equal(result.grid_velocity, 0)
    for actual, original in zip(result[-3:], (fields[0], fields[2], fields[3]), strict=True):
        assert_array_equal(actual.view(np.uint8), original.view(np.uint8))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_frame_and_crossing(dtype, nenv):
    number = np.arange(nenv, dtype=dtype)
    origin = np.stack((number, -number, number / 2), axis=-1)
    velocity = origin / 4
    frame = Frame(origin, STATIC.quat, velocity, ZERO)
    end = Frame(origin + 1, MOVING.quat, velocity, ZERO)
    step = (number % 2 + 1) / 2
    position = (origin + np.array([1, 1, 1], dtype))[:, None]
    mass = number[:, None] + 1
    speed = (velocity + np.array([2, 0, 0], dtype))[:, None]
    affine = np.zeros((*position.shape, 3), dtype)
    result = run(position, mass, speed, affine, mass > 0, frame, end, 1, SHAPE, step)
    assert_array_equal(result.grid_mass.sum(axis=1), number + 1)
    assert_array_equal(result.grid_momentum[..., 0].sum(axis=1), 2 * (number + 1))
    expected = origin + 2
    expected[:, 1] += 2 * step
    assert_array_equal(result.particle_position[:, 0], expected)
    again = run(result.particle_position, mass, result.particle_velocity_new, result.particle_affine_new,
                mass > 0, end, end, 1, SHAPE, 0)
    assert_array_equal(again.node_index[..., 13], (1 + 2 * step[:, None]) * 24 + 7)
    assert_array_equal(again.particle_position, result.particle_position)
    assert_array_equal(position[:, 0], origin + 1)


KERNEL_STATIC = Frame((0, 0, 0), (1, 0, 0, 0), (0, 0, 0), (0, 0, 0))
END = Frame((-.5, .25, 1), (0, 1, 0, 0), (.25, -.5, .75), (.125, -.25, .5))
LIMIT = 16 * np.finfo(np.float32).eps


def _case(case, nenv):
    from neuron_sim.mpm.domain.mpm_moving_grid import kernel as moving

    GRID = moving.Grid(4, (1., .5, 2.), (3, 3, 3))
    env = np.arange(nenv, dtype=np.float32)
    position = np.tile(np.array([[1, .5, 2], [.75, .625, 2.25], [1.25, .375, 1.5], [.875, .5, 2.5]],
                                np.float32), (nenv, 1, 1))
    mass = np.tile(np.array([1, 2, .75, 1.25], np.float32), (nenv, 1))
    valid = mass > 0
    gradient = np.array([[.25, -.125, .375], [.5, 0, -.25], [-.25, .125, .25]], np.float32)
    affine = np.broadcast_to(gradient, (*position.shape, 3)).copy()
    velocity = position @ gradient.T + np.array([.125, -.25, .5], np.float32)
    frame, end = KERNEL_STATIC, END
    if case == 'translation':
        frame = KERNEL_STATIC._replace(origin=(.25, -.125, .5), velocity=(1, -2, .25))
        velocity[:] = frame.velocity
        affine.fill(0)
    elif case == 'rotation':
        frame = Frame((.25, -.5, .75), (1, 1, 1, 1), (.25, .5, -.5), (.125, -.25, .5))
        position[:] = position[..., [2, 0, 1]] + frame.origin
        velocity[:] = frame.velocity + np.cross(frame.omega, position - frame.origin)
        affine[:] = np.cross(frame.omega, np.eye(3)).T
    elif case == 'affine':
        end = KERNEL_STATIC
    elif case == 'boundary':
        position[:, :, 0] = [0., -1., -1.5, 3.75]
        position[:, 1, 1:] = [-.5, -2.]
        velocity[:, 0] *= -.5
    elif case == 'inactive':
        valid[:, 0] = False
        mass[:, 1:3] = [0, -1]
        position[:, 0] = [-0., np.nan, np.inf]
        velocity[:, 1] = [-np.inf, -0., np.nan]
        affine[:, 2] = np.nan
    elif case == 'oblique':
        frame = Frame((.125, -.25, .25), (2., 0., 0., .375), (.25, -.25, .125), (.25, 0., -.125))
        end = END._replace(quat=(.8, 0., .6, 0.))
        affine[:, 1] *= -1
        mass[:, 2] *= 2
    elif case == 'subnormal':
        # particles of 2**-60 kg or less 2**-12 cells past a half-node on every axis: the far node gets quadratic
        # weights 0.5 (2**-12)**2 per axis, 2**-75 in all, and a subnormal mass
        position[:] = np.array([.5, .25, 1.], np.float32) + np.float32(2.**-12) * np.array(GRID.spacing, np.float32)
        mass *= np.float32(2.**-61)
    elif case == 'batch':
        origin = np.stack(((env % 7) * .125, (env % 5) * .0625, env / 256), axis=1)
        frame = KERNEL_STATIC._replace(origin=origin, velocity=origin * .25, omega=origin * -.125)
        end = END._replace(origin=-origin, omega=origin * .5)
        position[:, 2, 0] += env / 128
        mass[:, 0] += env / 128
        valid[:, 3] = env % 3 != 0
        velocity[:, 1, 2] -= env / 64
        affine[:, 3, 0, 1] += env / 256
    else:
        raise ValueError(case)
    return position, mass, velocity, affine, valid, frame, end, GRID.spacing, GRID.grid_shape, (env % 5 + 1) / 32


def _kernel_check(actual, expected):
    worst = (0., '', 0)
    for name, result, reference in zip(Transfer._fields, actual, expected, strict=True):
        assert result.shape == reference.shape, name
        if reference.dtype.kind != 'f':
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, reference, err_msg=name)
            continue
        assert result.dtype == reference.dtype == np.float32
        if not reference.size:
            continue
        if name in ('particle_position', 'particle_velocity_new', 'particle_affine_new'):
            keep = ~expected.updated
            np.testing.assert_array_equal(result[keep].view(np.uint32), reference[keep].view(np.uint32), err_msg=name)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite], err_msg=name)
        ratio = np.zeros(reference.shape, np.float64)
        target = reference[finite].astype(np.float64)
        ratio[finite] = abs(result[finite] - target) / ((1 + abs(target)) * LIMIT)
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, result[index], reference[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.mpm.domain.mpm_moving_grid import kernel as moving
    from neuron_sim.runtime.conv import CAPACITY

    GRID = moving.Grid(4, (1., .5, 2.), (3, 3, 3))
    program = moving.build(GRID)
    assert program.writes == Transfer._fields
    assert 0 < program.sbuf_peak <= CAPACITY
    return program


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only

    def simulate(kernel, args):
        with simulator_only():
            return kernel.simulate_batch(*args)

    if request.param == 'nki':
        return simulate
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        gathers = 3 * kernel.G if 'grid_velocity' in kernel.output_names else 0
        assert instruction_counts(folder).get('GATHER', 0) == gathers
        return outputs

    return compiled


def _execute(kernel, launch, inputs):
    from neuron_sim.mpm.domain.mpm_moving_grid import kernel as moving

    position, mass, velocity, affine, valid, frame, end, _, _, dt = inputs
    nenv = len(mass)
    data = SimpleNamespace(nenv=nenv, position=position, mass=mass, velocity=velocity, affine=affine, valid=valid,
                           frame=moving.pack_frame(frame, nenv), frame_out=moving.pack_frame(end, nenv), dt=dt)
    expected = run(*inputs)
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    batch_size = 128 * kernel.G
    assert len(batches) == (nenv + batch_size - 1) // batch_size
    actual = []
    physical = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    for name, reference in zip(Transfer._fields, expected, strict=True):
        if name not in physical:
            assert name.startswith('grid_') and reference.size == 0
            actual.append(np.empty(reference.shape, np.float32))
            continue
        values = np.concatenate(physical[name]).reshape(-1, *reference.shape[1:])
        np.testing.assert_array_equal(values[nenv:], np.broadcast_to(values[0], values[nenv:].shape))
        actual.append(values[:nenv])
    result = Transfer(*actual)
    _kernel_check(result, expected)
    return result


@pytest.mark.parametrize('case,nenv', [('translation', 1), ('rotation', 7), ('affine', 1), ('boundary', 7),
                                       ('inactive', 1), ('oblique', 7), ('batch', 129), ('subnormal', 7)])
def test_transfer(kernel, launch, case, nenv):
    inputs = _case(case, nenv)
    result = _execute(kernel, launch, inputs)
    if case in ('translation', 'rotation'):
        np.testing.assert_array_equal(result.grid_momentum, 0)
        np.testing.assert_array_equal(result.relative_affine_new, 0)
    if case == 'boundary':
        np.testing.assert_array_equal(result.status[0], [3, 3, 2, 1])
        np.testing.assert_array_equal(result.relative_affine_new[:, 1], 0)
    if case == 'affine':
        np.testing.assert_allclose(result.relative_affine_new, inputs[3], atol=LIMIT, rtol=LIMIT)
    if case == 'subnormal':
        subnormal = (result.grid_mass > 0) & (result.grid_mass <= np.finfo(np.float32).tiny)
        assert subnormal.sum() == nenv
        np.testing.assert_array_equal(result.grid_velocity[subnormal], 0)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): velocity 0,
    and the fit is finite. The kernel multiplied its momentum by a reciprocal that overflows (an infinite grid
    velocity, sampled into the particles); the kernel case 'subnormal' checks the device (2026-12-28)."""
    spacing = np.array([1, .5, 2], np.float32)
    position = np.tile(np.array([.5, .25, 1.], np.float32) + np.float32(2.**-12) * spacing, (3, 4, 1))
    mass = np.tile(np.array([1, 2, .75, 1.25], np.float32) * np.float32(2.**-61), (3, 1))
    velocity = np.tile(np.array([.125, -.25, .5], np.float32), (3, 4, 1))
    affine = np.broadcast_to(np.float32(.25) * np.eye(3, dtype=np.float32), (3, 4, 3, 3)).copy()
    result = run(position, mass, velocity, affine, mass > 0, KERNEL_STATIC, END, spacing, (3, 3, 3), np.float32(.03))
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= np.finfo(np.float32).tiny)
    assert subnormal.sum() == 3
    np.testing.assert_array_equal(result.grid_velocity[subnormal], 0)
    for field in result:
        assert np.isfinite(field).all()


def test_rebind_frames_and_particles(kernel, launch):
    inputs = _case('affine', 1)
    first = _execute(kernel, launch, inputs)
    changed = list(inputs)
    changed[0] = inputs[0].copy()
    changed[0][0, 0, 0] = -.75
    changed[5] = KERNEL_STATIC._replace(origin=(.75, 0., 0.), velocity=(.25, -.125, 0.))
    changed[6] = END
    second = _execute(kernel, launch, changed)
    assert not np.array_equal(first.node_index, second.node_index)
    for index, field in ((5, 'local_position'), (6, 'particle_position')):
        stale = changed.copy()
        stale[index] = inputs[index]
        with pytest.raises(AssertionError, match=field):
            _kernel_check(second, run(*stale))


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(0, 3, 2), (1, 3, 4)])
def test_degenerate_grid(launch, shape):
    from neuron_sim.mpm.domain.mpm_moving_grid import kernel as moving

    inputs = list(_case('affine', 7))
    inputs[7:9] = 1., shape
    kernel = moving.build(moving.Grid(4, 1., shape), G=2)
    result = _execute(kernel, launch, inputs)
    np.testing.assert_array_equal(result.relative_affine_new[..., 0], 0)
    np.testing.assert_array_equal(result.status, 3 if shape[0] else 1)
