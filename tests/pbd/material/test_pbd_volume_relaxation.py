"""Closed-form loading histories and determinant-based XPBD replay, then the kernel against the reference.

The kernel cases run the same dynamic material and particle histories through both NKI levels.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_volume_relaxation.reference import pbd_volume_relaxation
from tests.support import compiled

CASES = [
    ('shared', 129, 3, 2), ('fixed', 7, 3, 2), ('clock', 7, 0, 3), ('inverted', 1, 2, 1),
    ('flat', 7, 2, 1), ('invalid', 7, 2, 1), ('limits', 7, 1, 2), ('release', 7, 2, 2),
    ('locked', 1, 3, 1),
]


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected.astype(np.float64)))
    ratio = np.max(error / bound, initial=0)
    assert ratio <= 1


def _reference_case(dtype, environments=1, shared=False):
    vertices = [[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1]]
    cells = [[0, 1, 2, 3]]
    if shared:
        vertices.append([0.5, 0.25, -0.75])
        cells.append([0, 1, 2, 4])
    position = np.array([vertices] * environments, dtype=dtype)
    shape = (environments, len(cells))
    ones = np.ones(shape, dtype=dtype)
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.ones(position.shape[:2], dtype=dtype), endpoints=np.array(cells), rest_volume=ones.copy(),
                material_volume=ones.copy(), relaxation_time=ones.copy(), recovery_time=ones * 2, min_ratio=ones / 2,
                max_ratio=ones * 1.5, compliance=ones / 4, valid=np.ones(position.shape[:2], bool),
                constraint_valid=np.ones(shape, bool), reset=np.zeros(shape, bool), iterations=3, substeps=1)


def _run(data):
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = pbd_volume_relaxation(**data)
    for key, snapshot in snapshots.items():
        assert data[key].tobytes() == snapshot.tobytes()
    for field in result[:-1]:
        assert field.dtype == data['position'].dtype
        assert np.isfinite(field).all()
    assert result.solvable.dtype == bool
    fixed = data['valid'] & (data['inv_mass'] == 0)
    assert result.position[fixed].tobytes() == data['position'][fixed].tobytes()
    assert result.velocity[fixed].tobytes() == np.zeros_like(result.velocity[fixed]).tobytes()
    return result


def test_rest(dtype):
    data = _reference_case(dtype)
    data['substeps'] = 4
    result = _run(data)
    expected = (data['position'], data['position'], data['velocity'], data['rest_volume'],
                data['rest_volume'], np.zeros_like(data['rest_volume']))
    for actual, reference in zip(result[:-1], expected, strict=True):
        np.testing.assert_array_equal(actual, reference)
    assert result.solvable.all()


@pytest.mark.parametrize('iterations', [0, 1, 6])
@pytest.mark.parametrize('substeps', [1, 4])
def test_material_clock(dtype, iterations, substeps):
    data = _reference_case(dtype, 7)
    data.update(iterations=iterations, substeps=substeps)
    data['inv_mass'].fill(0)
    data['relaxation_time'][:, 0] = [1, 2, 4, 0.5, 1, 1, 2]
    data['recovery_time'][:, 0] = [2, 1, 1, 2, 4, 2, 4]
    data['rest_volume'][4:] = -1
    data['material_volume'][:] = data['rest_volume']
    rest = data['rest_volume'].astype(float)
    load = data['relaxation_time'].astype(float)
    recover = data['recovery_time'].astype(float)
    equilibrium = rest * (load + 0.375 * recover) / (load + recover)
    elapsed = 0.
    for duration in (0.25, 0.5, 1.):
        elapsed += duration
        data['timestep'] = duration
        data['position'][:, 3, 2] = rest[:, 0] * 0.375
        result = _run(data)
        expected = equilibrium + (rest - equilibrium) * np.exp(-elapsed * (1 / load + 1 / recover))
        _reference_check(result.material_volume, expected)
        assert not result.solvable.any()
        assert not result.multiplier.any()
        data['material_volume'] = result.material_volume
    data['position'][:, 3, 2] = rest[:, 0]
    data['timestep'] = 0.75
    released = _run(data)
    _reference_check(released.material_volume, rest + (expected - rest) * np.exp(-0.75 * (1 / load + 1 / recover)))
    assert (abs(released.material_volume - rest) < abs(result.material_volume - rest)).all()


@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_projection_clock_and_frames(dtype, iterations):
    data = _reference_case(dtype)
    data['iterations'] = iterations
    data['inv_mass'][0] = [0, 0, 0, 2]
    data['velocity'][0, 3, 2] = -0.75
    data['acceleration'][0, 3, 2] = 0.25
    height, speed, material = 1., -0.75, 1.
    for duration, count in ((0.5, 1), (1., 2), (0.25, 1)):
        data.update(timestep=duration, substeps=count)
        step = duration / count
        for _ in range(count):
            predicted = height + step * (speed + 0.25 * step)
            target = (2 * predicted + 1) / 3
            material = target + (material - target) * math.exp(-1.5 * step)
            impulse = (material - predicted) / (2 + 0.25 / step**2) if iterations else 0.
            final = predicted + 2 * impulse
            speed, height = (final - height) / step, final
        result = _run(data)
        for actual, expected in ((result.predicted_position[:, 3, 2], predicted), (result.material_volume, material),
                                 (result.volume, height), (result.position[:, 3, 2], height),
                                 (result.multiplier, impulse), (result.velocity[:, 3, 2], speed)):
            _reference_check(actual, np.full(actual.shape, expected))
        data.update(position=result.position, velocity=result.velocity, material_volume=result.material_volume)


def test_limits_reset_and_disable(dtype):
    data = _reference_case(dtype, 7)
    data['position'][:, 3, 2] = [0.125, 4, -0.125, -4, 0.5, 0.5, 0.5]
    data['rest_volume'][2:4] = -1
    data['material_volume'][:, 0] = [1, 1, -1, -1, 0.75, 0.75, 0.75]
    data['min_ratio'].fill(0.875)
    data['max_ratio'].fill(1.25)
    data['constraint_valid'][4:6] = False
    data['reset'][5:] = True
    data['iterations'] = 0
    data['substeps'] = 2
    result = _run(data)
    np.testing.assert_array_equal(result.material_volume[:, 0], [0.875, 1.25, -0.875, -1.25, 0.75, 1, 0.875])
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.solvable[:, 0], [True, True, True, True, False, False, True])


def test_reset_once_then_resume(dtype):
    data = _reference_case(dtype, 2)
    data['inv_mass'].fill(0)
    data['position'][:, 3, 2] = 0.625
    data['material_volume'][:, 0] = [np.nan, 0.875]
    data['reset'][0] = True
    data['constraint_valid'][1] = False
    data['substeps'] = 3
    result = _run(data)
    _reference_check(result.material_volume, np.array([[0.75 + 0.25 * math.exp(-0.75)], [0.875]]))
    data['material_volume'] = result.material_volume
    data['reset'].fill(False)
    data['constraint_valid'].fill(True)
    resumed = _run(data)
    _reference_check(resumed.material_volume,
                     np.array([[0.75 + 0.25 * math.exp(-1.5)], [0.75 + 0.125 * math.exp(-0.75)]]))


@pytest.mark.parametrize('empty', [False, True])
def test_no_constraints(dtype, empty):
    data = _reference_case(dtype)
    data['velocity'][0, 3, 2] = 0.5
    data['endpoints'][0, 1] = 0
    if empty:
        data['endpoints'] = data['endpoints'][:0]
        for key, array in data.items():
            if np.shape(array) == (1, 1):
                data[key] = array[:, :0]
    result = _run(data)
    np.testing.assert_array_equal(result.position, data['position'] + 0.5 * data['velocity'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.material_volume, data['material_volume'])
    for field in (result.volume, result.multiplier, result.solvable):
        assert field.shape == data['rest_volume'].shape
        assert not field.any()


def test_inversion_flat_and_inactive(dtype):
    data = _reference_case(dtype, 7)
    data['inv_mass'][:, :3] = 0
    data['compliance'].fill(0)
    data['material_volume'].fill(0.75)
    data['position'][:, 3, 2] = [-1, 0, 1, 0.25, 0.5, 0.5, 0.5]
    data['position'][2, :, 1:] = 0
    data['rest_volume'][3] = 0
    data['valid'][4, 3] = False
    data['constraint_valid'][5] = False
    data['rest_volume'][6] = -1
    data['material_volume'][6] = -0.75
    result = _run(data)
    np.testing.assert_array_equal(result.material_volume, data['material_volume'])
    np.testing.assert_array_equal(result.solvable[:, 0], [True, True, False, False, False, False, True])
    np.testing.assert_array_equal(result.multiplier[:, 0], [1.75, 0.75, 0, 0, 0, 0, -1.25])
    np.testing.assert_array_equal(result.volume[:, 0], [0.75, 0.75, 0, 0.25, 0, 0.5, -0.75])
    np.testing.assert_array_equal(result.velocity[:, 3, 2], 2 * result.multiplier[:, 0])
    assert not result.position[4, 3].any()
    np.testing.assert_array_equal(result.position[[2, 3, 5]], data['position'][[2, 3, 5]])


def _determinants(vertices):
    matrix = np.ones((*vertices.shape[:-1], 4))
    matrix[..., 1:] = vertices
    gradient = np.empty_like(vertices)
    for row in range(4):
        for column in range(1, 4):
            minor = np.delete(np.delete(matrix, row, axis=-2), column, axis=-1)
            gradient[..., row, column - 1] = (-1)**(row + column) * np.linalg.det(minor) / 6
    return np.linalg.det(matrix) / 6, gradient


@pytest.mark.parametrize('environments', [1, 7, 129])
@pytest.mark.parametrize(('iterations', 'substeps'), [(1, 1), (4, 2)])
def test_shared_replay(dtype, environments, iterations, substeps):
    data = _reference_case(dtype, environments, shared=True)
    data.update(iterations=iterations, substeps=substeps, timestep=1.)
    data['inv_mass'][:] = [0.5, 0, 0.25, 1, 2]
    data['rest_volume'][:] = [1.25, -1]
    data['material_volume'][:] = [1.125, -0.875]
    data['relaxation_time'][:] = [0.5, 2]
    data['recovery_time'][:] = [2, 1]
    data['compliance'][:] = [0.25, 0.5]
    data['constraint_valid'][1::4, 1] = False
    data['velocity'][:, 3, 2] = np.linspace(-0.125, 0.125, environments)
    data['acceleration'][:, 0] = [0.0625, -0.03125, 0.125]
    data['position'][:, 2, 0] = np.linspace(-0.25, 0.25, environments)
    position, velocity, material = (data[key].astype(float) for key in ('position', 'velocity', 'material_volume'))
    step = 1 / substeps
    cells = data['endpoints']
    enabled = data['constraint_valid']
    for _ in range(substeps):
        predicted = position + step * (velocity + step * data['acceleration'])
        volume, gradient = _determinants(predicted[:, cells])
        for cell, (rate, share, rest) in enumerate(((2.5, 0.8, 1.25), (1.5, 1/3, -1))):
            rows = enabled[:, cell]
            target = share * volume[rows, cell] + (1 - share) * rest
            material[rows, cell] = target + (material[rows, cell] - target) * math.exp(-rate * step)
        projected = predicted.copy()
        multiplier = np.zeros_like(material)
        for _ in range(iterations):
            moves = np.zeros_like(projected)
            counts = np.zeros(projected.shape[:2])
            responses = []
            for cell, nodes in enumerate(cells):
                normal = gradient[:, cell]
                weighted = normal * data['inv_mass'][:, nodes, None]
                response = np.einsum('eij,eij->e', normal, weighted)
                counts[:, nodes] += (enabled[:, cell] & (response > 0))[:, None]
                responses.append((weighted, response))
            # A cell's change is scaled by the reciprocal of the largest solved-cell count among its nodes, for the
            # multiplier and the motion alike: the plain sum over-shoots a node with several rows, which diverges on
            # a mesh, and scaling the motion alone would soften a compliant cell.
            for cell, (nodes, (weighted, response)) in enumerate(zip(cells, responses, strict=True)):
                alpha = float(data['compliance'][0, cell]) / step**2
                updated = (material[:, cell] - volume[:, cell] + response * multiplier[:, cell]) / (response + alpha)
                delta = np.where(enabled[:, cell], updated - multiplier[:, cell], 0.)
                delta /= np.maximum(counts[:, nodes].max(axis=1), 1)
                multiplier[:, cell] += delta
                moves[:, nodes] += weighted * delta[:, None, None]
            projected += moves
            volume, gradient = _determinants(projected[:, cells])
        velocity = (projected - position) / step
        position = projected
    result = _run(data)
    reference = (predicted, position, velocity, material, volume, multiplier)
    for actual, expected in zip(result[:-1], reference, strict=True):
        _reference_check(actual, expected)
    np.testing.assert_array_equal(result.solvable, enabled)
    np.testing.assert_array_equal(result.multiplier[~enabled], 0)
    np.testing.assert_array_equal(result.material_volume[~enabled], data['material_volume'][~enabled])


@pytest.mark.parametrize(('key', 'value'), [('timestep', 0), ('iterations', -1), ('substeps', 0),
                                          ('relaxation_time', 0), ('recovery_time', -1), ('min_ratio', 1.5),
                                          ('max_ratio', 0.5), ('compliance', -1)])
def test_invalid_parameters(dtype, key, value):
    data = _reference_case(dtype)
    if isinstance(data[key], np.ndarray):
        data[key].fill(value)
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_volume_relaxation(**data)


def _kernel_case(name, nenv, iterations, substeps):
    points = [[0, 0, 0], [2, 0, 0], [0, 1.5, 0], [0.25, 0.125, 0.625], [0.125, 0.25, -1.25]]
    position = np.tile(np.array(points, np.float32), (nenv, 1, 1))
    env = np.arange(nenv)
    position[:, 3, 2] += env / 512
    position[:, 4, 1] += (env % 7) / 32
    velocity = np.zeros_like(position)
    velocity[:, 1, 1] = 0.0625
    acceleration = np.zeros_like(position)
    acceleration[:, 3, 2] = -0.125
    mass = np.tile(np.array([0, 0.5, 1, 1.5, 1], np.float32), (nenv, 1))
    valid = np.ones_like(mass, bool)
    nodes = [[0, 1, 2, 3], [2, 0, 1, 4]]
    if name == 'invalid':
        nodes.append([0, 1, 1, 3])
    ones = np.ones((nenv, len(nodes)), np.float32)
    rest = ones / 2
    rest[:, 1] *= -1
    material = rest * 0.875
    relaxation = ones * 0.75
    recovery = ones * 2
    relaxation[:, 1] = 0.0625
    recovery[:, 1] = 0.25
    compliance = ones * 0.0625
    enabled = np.ones_like(rest, bool)
    reset = np.zeros_like(enabled)
    reset[::3, 0] = True
    if name in ('fixed', 'clock'):
        mass.fill(0)
        relaxation[:, 0] = [0.001, 0.1, 1, 5, 100, 1e4, 1e7]
        recovery[:, 0] = relaxation[::-1, 0].copy()
    elif name == 'inverted':
        position[:, 3, 2] *= -1
        compliance[:, 0] = 0
    elif name == 'flat':
        position[:, 3, 2] = 0
        velocity.fill(0)
        acceleration.fill(0)
        position[1, :, 1:] = 0
        position[2] = 0
    elif name == 'invalid':
        valid[0, 3] = False
        position[0, 3] = np.nan
        mass[0, 3] = np.nan
        rest[1, 1] = 0
        enabled[2:4, 0] = False
        reset[3, 0] = True
        relaxation[2:4, 0] = np.nan
        recovery[:, 2] = 0
        material[4, 2] = np.nan
        compliance[5, 2] = np.inf
    elif name == 'limits':
        material[::2] = rest[::2] * 3
        material[1::2] = -rest[1::2]
        position[:, 3, 2] = 0.125
        position[:, 4, 2] = -2.5
    elif name == 'locked':
        mass[:, :3] = 0
        compliance.fill(0)
        position[0, 0] = -0.
    return dict(timestep=np.float32(0.5), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, endpoints=np.array(nodes), rest_volume=rest, material_volume=material,
                relaxation_time=relaxation, recovery_time=recovery, min_ratio=ones * 0.75, max_ratio=ones * 1.25,
                compliance=compliance, valid=valid, constraint_valid=enabled, reset=reset,
                iterations=iterations, substeps=substeps)


def _execute(program, data, folder):
    nenv = len(data['position'])
    inputs = SimpleNamespace(nenv=nenv, **data)
    inputs.timestep = np.full(nenv, data['timestep'], np.float32)
    batches = []
    for index, args in enumerate(program.batches(inputs)):
        if folder is None:
            outputs = program.simulate_batch(*args)
        else:
            artifact = folder / str(index)
            artifact.mkdir(parents=True)
            compile_trn2 = compiled.namespace()['compile_trn2']
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(artifact), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            assert (artifact / 'sg00/instruction_stats.txt').stat().st_size > 0
        assert len(outputs) == 7
        for slot, output in enumerate(outputs):
            rows = data['position'].shape[1] if slot < 3 else len(data['endpoints'])
            assert output.shape == (128, program.G, rows, 3 if slot < 3 else 1)
            assert output.dtype == (np.int32 if slot == 6 else np.float32)
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    parts = [np.concatenate(group)[:nenv, 0] for group in zip(*batches, strict=True)]
    return (*parts[:3], *(part[..., 0] for part in parts[3:]))


def _kernel_check(data, actual):
    reference = pbd_volume_relaxation(**data)
    np.testing.assert_array_equal(actual[-1], reference.solvable.astype(np.int32), strict=True)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for slot in range(3):
        assert actual[slot][fixed].tobytes() == reference[slot][fixed].tobytes()
    inactive = ~data['constraint_valid'] | (data['rest_volume'] == 0)
    inactive |= ~data['valid'][:, data['endpoints']].all(axis=-1)
    inactive |= np.array([len(set(cell)) < 4 for cell in data['endpoints']])
    assert actual[3][inactive].tobytes() == reference.material_volume[inactive].tobytes()
    no_response = ~reference.solvable & (reference.multiplier == 0)
    assert actual[5][no_response].tobytes() == reference.multiplier[no_response].tobytes()
    for field, result, expected in zip(reference._fields[:-1], actual[:-1], reference[:-1], strict=True):
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(result[~finite], expected[~finite], strict=True)
        target = expected.astype(np.float64)
        ratio = np.zeros_like(target)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target[finite]))
        ratio[finite] = np.abs(result[finite] - target[finite]) / bound
        where = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        report = f'{field} ratio={ratio.max():.10g} at {where}'
        assert ratio.max() <= 1, report


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('name', 'nenv', 'iterations', 'substeps'), CASES, ids=[case[0] for case in CASES])
def test_step(level, name, nenv, iterations, substeps, tmp_path, monkeypatch):
    from neuron_sim.pbd.material.pbd_volume_relaxation import kernel
    from neuron_sim.runtime.conv import CAPACITY
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _kernel_case(name, nenv, iterations, substeps)
    program = kernel.build(data['endpoints'], data['position'].shape[1], iterations, substeps)
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.writes == ('predicted_position', 'position', 'velocity', 'material_volume',
                              'volume', 'multiplier', 'solvable')
    outputs = _execute(program, data, tmp_path / 'first' if level == 'trn2' else None)
    _kernel_check(data, outputs)
    if name == 'release':
        data.update(position=outputs[1].copy(), velocity=outputs[2].copy(), material_volume=outputs[3].copy())
        data['reset'].fill(False)
        data['timestep'] = np.float32(0.75)
        data['acceleration'][:, 3, 2] = 0.25
        data['recovery_time'][:, 0] = 0.375
        data['relaxation_time'][:, 1] = 2
        data['compliance'] *= 2
        resumed = _execute(program, data, tmp_path / 'second' if level == 'trn2' else None)
        _kernel_check(data, resumed)
        assert np.all(resumed[3][:, 0] > data['material_volume'][:, 0])
        data['material_volume'][-1, 0] = 0.4
        changed = _execute(program, data, tmp_path / 'changed' if level == 'trn2' else None)
        _kernel_check(data, changed)
        for before, after in zip(resumed, changed, strict=True):
            assert before[:-1].tobytes() == after[:-1].tobytes()
        for slot in (1, 2, 3):
            assert not np.array_equal(resumed[slot][-1], changed[slot][-1])


@pytest.mark.simulator
def test_nki_detect_repeated_age(monkeypatch):
    from neuron_sim.pbd.material.pbd_volume_relaxation import kernel
    data = _kernel_case('fixed', 7, 3, 2)
    age = kernel._age

    def age_per_round(*args):
        for _ in range(data['iterations']):
            age(*args)

    monkeypatch.setattr(kernel, '_age', age_per_round)
    wrong = kernel.build(data['endpoints'], 5, data['iterations'], data['substeps'])
    with pytest.raises(AssertionError, match='material_volume ratio='):
        _kernel_check(data, _execute(wrong, data, None))
