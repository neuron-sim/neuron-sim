"""Replay tetrahedra individually using scalar determinant cofactors.

Float32 full-step checks shared by the two NKI execution levels.

Compile and execute each physical batch in the trn2 instruction simulator.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_volume_step.reference import pbd_volume_step
from tests.support import compiled


def _element(points, weights):
    edges = points[1:] - points[0]
    cofactors = np.empty_like(edges)
    for row in range(3):
        first, second = edges[row - 2], edges[row - 1]
        for axis in range(3):
            cofactors[row, axis] = first[axis - 2] * second[axis - 1] - first[axis - 1] * second[axis - 2]
    volume = sum(edges[0] * cofactors[0]) / 6
    gradients = np.empty_like(points)
    gradients[1:] = cofactors / 6
    gradients[0] = -sum(gradients[1:])
    norm = sum(weight * sum(gradient**2) for weight, gradient in zip(weights, gradients, strict=True))
    return volume, gradients, norm


def _replay(timestep, position, velocity, acceleration, inv_mass, endpoints, rest_volume, strength, valid, iterations):
    final = position.copy()
    speed = np.zeros_like(position)
    residual = np.empty_like(rest_volume)
    solvable = np.zeros_like(valid)
    for env, nodes in enumerate(final):
        free = np.flatnonzero(inv_mass[env])
        for node in free:
            nodes[node] += timestep * (velocity[env, node] + timestep * acceleration[env, node])
        for round_id in range(iterations + 1):
            changes = np.zeros_like(nodes)
            counts = np.zeros(len(nodes), nodes.dtype)
            rows = []
            for cell, indices in enumerate(endpoints):
                weights = inv_mass[env, indices]
                volume, gradients, norm = _element(nodes[indices], weights)
                error = volume - rest_volume[env, cell]
                active = valid[env, cell] and norm > 0
                if round_id == iterations:
                    residual[env, cell] = error
                    solvable[env, cell] = active
                elif active:
                    counts[indices] += 1
                    rows.append((cell, indices, weights, error, gradients, norm))
            # Each element's strength is scaled by the reciprocal of the largest solved-row count among its nodes;
            # the plain sum over-shoots a node with several rows, which diverges on a mesh.
            for cell, indices, weights, error, gradients, norm in rows:
                scale = nodes.dtype.type(1) / counts[indices].max()
                multiplier = -error * (strength[env, cell] * scale) / norm
                for corner, node in enumerate(indices):
                    changes[node] += weights[corner] * multiplier * gradients[corner]
            nodes += changes
        speed[env, free] = (nodes[free] - position[env, free]) / timestep
    return final, speed, residual, solvable


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('scene,iterations', [
    ('predict', 0), ('shared', 1), ('shared', 4), ('flipped', 3), ('fixed', 2),
    ('line', 2), ('disabled', 1), ('empty', 2),
])
def test_replay(dtype, nenv, scene, iterations):
    endpoints = np.array([[0, 2, 1, 3], [2, 0, 1, 4]], dtype=np.int32)
    if scene == 'empty':
        endpoints = endpoints[:0]
    position = np.tile(np.array([[0, 0, 0], [0, 2, 0], [3, 0, 0], [1, 0, 2], [0, 1, -1], [4, 5, 6]],
                                dtype=dtype), (nenv, 1, 1))
    rng = np.random.default_rng(7)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    acceleration = rng.uniform(-2, 2, position.shape).astype(dtype)
    inv_mass = np.tile(np.array([0.5, 0, 2, 1, 0.25, 4], dtype=dtype), (nenv, 1))
    inv_mass[1::2, 1] = 1
    rest = np.tile(np.array([1, 1.5], dtype=dtype)[:len(endpoints)], (nenv, 1))
    strength = np.full_like(rest, 0.625)
    valid = np.ones(rest.shape, dtype=bool)
    if scene == 'flipped':
        position[:, 3, 2] = -1
        rest[:, 1] = -0.5
    elif scene == 'fixed':
        inv_mass.fill(0)
    elif scene == 'line':
        position[:, :, 0] = np.arange(6)
        position[:, :, 1:] = 0
        velocity.fill(0)
        acceleration.fill(0)
    elif scene == 'disabled':
        valid[::2, 0] = False
        strength[:, 1] = 0

    args = (dtype(0.125), position, velocity, acceleration, inv_mass, endpoints, rest, strength, valid, iterations)
    snapshots = [array.copy() for array in args[1:-1]]
    expected = _replay(*args)
    with np.errstate(all='raise'):
        result = pbd_volume_step(*args)
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)
    for array, original in zip(args[1:-1], snapshots, strict=True):
        np.testing.assert_array_equal(array, original, strict=True)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_final_solvability(dtype):
    position = np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [1, 0, 0]]], dtype=dtype)
    endpoints = np.array([[0, 1, 2, 3], [0, 3, 4, 1]])
    weights = np.array([[0, 0, 0, 1, 1]], dtype=dtype)
    rest = np.zeros((1, 2), dtype=dtype)
    still = np.zeros_like(position)
    # Each element's strength is scaled by the reciprocal of the largest solved-row count among its nodes; the
    # plain sum over-shoots a node with several rows, which diverges on a mesh. Nodes 0, 1 and 3 have two solved
    # rows, so both elements are scaled by 1/2: the first pulls node 3 by -2 at strength 2, scaled to -1, the flat
    # second by 0, which lands it on the origin, where the second element can no longer be solved.
    strength = np.array([[2, 1]], dtype=dtype)
    result = pbd_volume_step(0.25, position, still, still, weights, endpoints, rest,
                             strength, np.ones_like(rest, dtype=bool), 1)
    np.testing.assert_array_equal(result.position[0, 3], [0, 0, 0])
    np.testing.assert_array_equal(result.velocity[0, 3], [0, 0, -4])
    np.testing.assert_array_equal(result.residual, [[0, 0]])
    np.testing.assert_array_equal(result.valid, [[True, False]])


CASES = [
    ('predict', 7, 0), ('shared', 1, 1), ('shared', 7, 3), ('shared', 129, 2),
    ('flipped', 7, 3), ('fixed', 7, 2), ('line', 1, 2), ('disabled', 7, 2),
    ('zero_strength', 7, 2), ('withdraw', 7, 2), ('frames', 129, 3), ('collapse', 1, 1),
    ('empty', 7, 2), ('bad', 7, 1), ('reordered', 7, 2), ('balanced', 1, 2),
    ('single', 7, 1), ('bad_active', 7, 2),
]


def _scene(scene, nenv):
    nodes = np.array([[0, 2, 1, 3], [2, 0, 1, 4]], np.int32)
    position = np.tile(np.array([[0, 0, 0], [0, 2, 0], [3, 0, 0], [1, 0, 2], [0, 1, -1], [4, 5, 6]],
                                np.float32), (nenv, 1, 1))
    rng = np.random.default_rng(107)
    velocity = rng.uniform(-0.3, 0.3, position.shape).astype(np.float32)
    acceleration = rng.uniform(-0.5, 0.5, position.shape).astype(np.float32)
    mass = np.tile(np.array([0.5, 0, 2, 1, 0.25, 4], np.float32), (nenv, 1))
    mass[1::2, 1] = 1
    rest = np.tile(np.array([1, 1.5], np.float32), (nenv, 1))
    strength = rng.uniform(0.25, 0.75, rest.shape).astype(np.float32)
    valid = np.ones(rest.shape, bool)
    if scene == 'flipped':
        position[:, 3, 2] = -1
        rest[:, 1] = -0.5
    elif scene == 'fixed':
        mass.fill(0)
    elif scene == 'line':
        position[:, :, 1:] = 0
        velocity.fill(0)
        acceleration.fill(0)
    elif scene == 'disabled':
        valid.fill(False)
    elif scene == 'zero_strength':
        strength.fill(0)
    elif scene == 'collapse':
        nodes[:] = [[0, 2, 1, 3], [0, 3, 4, 2]]
        position[:, 3:5] = [[0, 0, 1], [1, 0, 0]]
        mass[:] = [0, 0, 0, 1, 1, 0]
        velocity.fill(0)
        acceleration.fill(0)
        rest.fill(0)
        # Both elements share nodes 0, 2 and 3 and are scaled by 1/2 (the plain sum over-shoots a node with several
        # rows, which diverges on a mesh): node 3 moves by half of -2 at strength 2, the flat second element adds 0,
        # which lands it on the origin, where the second element can no longer be solved.
        strength[:] = [2, 1]
    elif scene == 'empty':
        nodes, rest, strength, valid = nodes[:0], rest[:, :0], strength[:, :0], valid[:, :0]
    elif scene == 'single':
        nodes, rest, strength, valid = nodes[:1], rest[:, :1], strength[:, :1], valid[:, :1]
    elif scene == 'bad_active':
        rest[1, 0] = np.nan
        position[3, 3, 2] = np.inf
        acceleration[5, 4, 1] = -np.inf
    elif scene == 'bad':
        rest[1:4, 0] = [np.nan, np.inf, -np.inf]
        valid[1:4, 0] = False
        velocity[4:, 5, 2] = [np.nan, np.inf, -np.inf]
    elif scene == 'reordered':
        nodes = nodes[::-1, [1, 2, 0, 3]]
        valid[::2, 1] = False
    elif scene == 'balanced':
        velocity.fill(0)
        acceleration.fill(0)
        rest[:] = [2, 1]
    timestep = np.float32(0.25 if scene == 'single' else 0.5)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(timestep, (nenv, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=mass, rest_volume=rest,
                           strength=strength, valid=valid)
    return nodes, data


def _check(scene, frame, nodes, data, outputs, reference, same_input):
    np.testing.assert_array_equal(outputs[3], reference.valid.astype(np.int32), strict=True)
    responsive = np.zeros_like(data.inv_mass, bool)
    for cell, corners in enumerate(nodes):
        responsive[:, corners] |= (data.valid[:, cell] & (data.strength[:, cell] != 0))[:, None]
    exact = (data.inv_mass == 0) | ~responsive
    if scene in ('predict', 'line', 'balanced'):
        exact.fill(True)
    bad = np.zeros(data.nenv, bool)
    expected_bad = np.zeros_like(bad)
    for name, actual, target in zip(reference._fields[:3], outputs[:3], reference[:3], strict=True):
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        if not target.size:
            continue
        if name != 'residual':
            np.testing.assert_array_equal(actual[exact], getattr(same_input, name)[exact], strict=True)
        finite = np.isfinite(target)
        bad |= ~np.isfinite(actual).reshape(data.nenv, -1).all(axis=1)
        expected_bad |= ~finite.reshape(data.nenv, -1).all(axis=1)
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
        difference = np.zeros_like(target, dtype=np.float64)
        difference[finite] = np.abs(actual[finite].astype(np.float64) - target[finite])
        ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        bound = 16 * np.finfo(np.float32).eps
        summary = (f'{scene=} {frame=} {name} env={index[0]} component={index[1:]} '
                   f'ratio={ratio.max():.10g} fraction={ratio.max() / bound:.10g} max_abs={difference.max():.10g}')
        assert ratio.max() <= bound, summary
    np.testing.assert_array_equal(bad, expected_bad)


def run_case(scene, nenv, iterations, launch):
    from neuron_sim.pbd.core.pbd_volume_step.kernel import build
    from neuron_sim.runtime.conv import CAPACITY
    nodes, data = _scene(scene, nenv)
    kernel = build(nodes, data.position.shape[1], iterations)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == (12 if len(nodes) else 7)
    original, speed = data.position.copy(), data.velocity.copy()
    for frame in range(2 if scene in ('withdraw', 'frames') else 1):
        if frame and scene == 'withdraw':
            data.valid[::2, 0] = False
            data.valid[1::2, 1] = False
        with np.errstate(invalid='ignore'):
            inputs = (data.acceleration, data.inv_mass, nodes, data.rest_volume, data.strength, data.valid, iterations)
            reference = pbd_volume_step(data.timestep[0, 0], original, speed, *inputs)
            same_input = reference
            if frame:
                same_input = pbd_volume_step(data.timestep[0, 0], data.position, data.velocity, *inputs)
            batches = [launch(kernel, args, frame, batch) for batch, args in enumerate(kernel.batches(data))]
        assert len(batches) == (nenv + 127) // 128
        outputs = []
        for index, parts in enumerate(zip(*batches, strict=True)):
            tail = data.position.shape[1:] if index < 2 else (len(nodes), 1)
            assert all(part.shape == (128, 1, *tail) for part in parts)
            merged = np.concatenate(parts)[:nenv, 0]
            outputs.append(merged if index < 2 else merged[..., 0])
        if not len(nodes):
            outputs.extend((np.empty((nenv, 0), np.float32), np.empty((nenv, 0), np.int32)))
        assert len(outputs) == 4
        _check(scene, frame, nodes, data, outputs, reference, same_input)
        if scene == 'collapse':
            np.testing.assert_array_equal(outputs[3], [[1, 0]])
        original, speed = reference.position, reference.velocity
        data.position, data.velocity = outputs[:2]


@pytest.mark.simulator
@pytest.mark.parametrize('scene,nenv,iterations', CASES)
def test_simulated(scene, nenv, iterations):
    run_case(scene, nenv, iterations, lambda kernel, args, frame, batch: kernel.simulate_batch(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('scene,nenv,iterations', CASES)
def test_compiled(tmp_path, scene, nenv, iterations):
    compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(kernel, args, frame, batch):
        folder = tmp_path / f'{frame}-{batch}'
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert outputs is not None and len(outputs) == len(kernel.output_names)
        stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
        count = sum(int(cells[2]) for line in stats.splitlines()
                    if len(cells := line.split('│')) >= 3 and cells[2].strip().isdigit())
        assert count > 0
        return outputs

    run_case(scene, nenv, iterations, launch)
