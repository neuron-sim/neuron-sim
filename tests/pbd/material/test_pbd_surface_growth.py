"""Analytic principal stretches and independent shared-edge kinematics.

The kernel cases exercise dynamic growth history in NKI and trn2 compiler simulation.
"""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_surface_growth.reference import SurfaceGrowthStep, pbd_surface_growth
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

NODES = np.array([[0, 1, 2], [0, 1, 3]], np.int32)
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, faces=1):
    position = np.tile(np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0], [-1, 0, 0]], dtype), (count, 1, 1))
    shape = count, faces
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=np.tile(np.array([0, 1, 2, 0.5], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                material=np.tile(np.array([[0, 0], [1, 0], [0, 1]], dtype), (*shape, 1, 1)),
                direction=np.tile(np.array([3, 0], dtype), (*shape, 1)), region=np.arange(faces)[::-1],
                growth_rate=np.zeros((*shape, 2), dtype), effective_time=np.ones(shape, dtype),
                lower=np.full(shape, 0.125, dtype), upper=np.full(shape, 4, dtype),
                triangles=np.array([[0, 1, 2], [0, 1, 3]], np.int32)[:faces],
                constraint_valid=np.ones(shape, bool), iterations=1)


def _run(data):
    before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_surface_growth(**data)
    for key, content in before.items():
        assert data[key].tobytes() == content
    for field in result:
        assert field.dtype == data['position'].dtype and np.isfinite(field).all()
    fixed = data['valid'] & (data['inv_mass'] == 0)
    stationary = fixed | ~data['valid']
    original = np.where(data['valid'][..., None], data['position'], 0)
    for field in (result.predicted_position, result.position):
        assert field[stationary].tobytes() == original[stationary].tobytes()
    assert result.velocity[stationary].tobytes() == np.zeros_like(original[stationary]).tobytes()
    assert result.reaction_force[~fixed].tobytes() == np.zeros_like(original[~fixed]).tobytes()
    return result


def reference_check(actual, expected, terms=None, rounds=1):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (1 + scale)
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('along,across', [(1.5, 1.5), (2, 1), (1, 0.5), (2, 0.5)])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_principal_growth(dtype, along, across, iterations):
    data = _case(dtype)
    data['iterations'] = iterations
    data['growth_rate'][:] = np.log([along, across]) / 2
    data['effective_time'][:] = 2
    result = _run(data)
    reference_check(result.material, [[[[0, 0], [along, 0], [0, across]]]])
    reference_check(result.rest_metric, [[np.diag([along**2, across**2])]])
    reference_check(result.rest_area, [[along * across / 2]])
    expected = data['position'].astype(float)
    if iterations:
        expected[0, 1, 2] = along
        first_height = along * across - along + 1
        expected[0, 2, 0] = first_height if iterations == 1 or first_height == 0 else across
    reference_check(result.position, expected)
    reference_check(result.velocity, 2 * (expected - data['position']))
    reference_check(result.reaction_force[0, 0], [-2 * (expected[0, 2, 0] - 1), 0, -4 * (expected[0, 1, 2] - 1)])


@pytest.mark.parametrize('sign', [-1, 1])
def test_oblique_metric_independent_of_positions(dtype, sign):
    data = _case(dtype)
    data['direction'][:] = [sign * 3, sign * 4]
    data['material'][:] = [[1, 2], [3, 2], [2, 3]]
    data['growth_rate'][:] = [np.log(2), 0]
    data['position'] *= 3
    data['inv_mass'].fill(0)
    data['iterations'] = 5
    result = _run(data)
    reference_check(result.material, [[[[1, 2], [3.72, 2.96], [2.84, 4.12]]]])
    reference_check(result.rest_metric, [[[[8.32, 7.04], [7.04, 7.88]]]])
    reference_check(result.rest_area, [[2]])
    np.testing.assert_array_equal(result.reaction_force, 0)


@pytest.mark.parametrize('timestep', [0.5, 1])
def test_diagonal_projection(dtype, timestep):
    data = _case(dtype)
    data['timestep'] = timestep
    data['direction'][:] = [1, 1]
    data['inv_mass'][0, 2] = 1
    data['growth_rate'][:] = [np.log(2), 0]
    result = _run(data)
    reference_check(result.position[0, 1:3], [[0.5, 0, 1.5], [1.5, 0, 0.5]])
    reference_check(result.velocity[0, 1:3], np.array([[0.5, 0, 0.5], [0.5, 0, 0.5]]) / timestep)
    reference_check(result.reaction_force[0, 0], np.array([-1, 0, -1]) / timestep**2)


@pytest.mark.parametrize('fixed', [1, 2])
def test_two_fixed(dtype, fixed):
    data = _case(dtype)
    data['inv_mass'][0, fixed] = 0
    data['growth_rate'][:] = [np.log(2), 0]
    result = _run(data)
    moving = 3 - fixed
    reference_check(result.position[0, moving], 2 * data['position'][0, moving])
    load = 4 / data['inv_mass'][0, moving]
    reference_check(result.reaction_force[0, 0], [-load, 0, -load])
    reference_check(result.reaction_force[0, fixed], load * data['position'][0, fixed])


def test_shared_region_two_steps(dtype):
    data = _case(dtype, faces=2)
    data['region'].fill(1)
    data['growth_rate'][0, 1] = [np.log(2), 0]
    data['direction'][0, 1] = [0, -2]
    data['upper'][0, 1] = 1.25
    data['iterations'] = 0
    first = _run(data)
    reference_check(first.rest_area, [[1, 1]])
    data['material'] = first.material
    data['position'] *= 5
    second = _run(data)
    reference_check(second.rest_area, [[2, 1.25]])
    reference_check(second.rest_metric, [[np.diag([16, 1]), np.diag([1, 6.25])]])


@pytest.mark.parametrize('factor,limit', [(4, 1), (0.25, 0.25)])
@pytest.mark.parametrize('uniform', [True, False])
def test_area_limit_and_restart(dtype, factor, limit, uniform):
    data = _case(dtype)
    data['growth_rate'][:] = np.log([factor, factor if uniform else 1])
    data['upper' if factor > 1 else 'lower'].fill(limit)
    data['iterations'] = 0
    across = np.sqrt(2 * limit) if uniform else 1
    along = 2 * limit / across
    for _ in range(2):
        result = _run(data)
        reference_check(result.rest_area, [[limit]])
        reference_check(result.material, [[[[0, 0], [along, 0], [0, across]]]])
        data['material'] = result.material
    data['growth_rate'] *= -0.125
    released = _run(data)
    reference_check(released.rest_area, [[limit * factor ** (-0.25 if uniform else -0.125)]])


@pytest.mark.parametrize('stop', ['time', 'rate'])
def test_stopped_growth_still_projects(dtype, stop):
    data = _case(dtype)
    data['material'][0, 0, 1, 0] = 1.5
    data['position'][0, 1, 2] = 2
    if stop == 'time':
        data['effective_time'].fill(0)
        data['growth_rate'].fill(2)
    result = _run(data)
    assert result.material.tobytes() == data['material'].tobytes()
    np.testing.assert_array_equal(result.rest_area, [[0.75]])
    reference_check(result.position[0, 1], [0, 0, 1.5])
    reference_check(result.velocity[0, 1], [0, 0, -1])
    reference_check(result.reaction_force[0, 0], [0, 0, 2])


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 3])
def test_shared_edge(dtype, count, iterations):
    data = _case(dtype, count, 2)
    data['iterations'] = iterations
    data['velocity'][:, 1, 2] = 0.125
    data['acceleration'][:, 2, 0] = 0.25
    data['velocity'][:, 0] = 99
    data['growth_rate'][:] = [[-0.125, 0.0625], [0.25, 0.125]]
    data['effective_time'][:, 0] = np.arange(count) % 5 / 4
    data['effective_time'][:, 1] = 1 - np.arange(count) % 7 / 8
    result = _run(data)
    durations = data['effective_time'].astype(float)
    target = np.stack((np.exp(0.25 * durations[:, 1]), np.exp(-0.125 * durations[:, 0])), axis=1)
    double_area = np.stack((np.exp(0.375 * durations[:, 1]), np.exp(-0.0625 * durations[:, 0])), axis=1)
    reference_check(result.rest_area, double_area / 2)
    predicted = data['position'].astype(float)
    predicted[:, 1, 2] += 1 / 16
    predicted[:, 2, 0] += 1 / 16
    reference_check(result.predicted_position, predicted)
    expected = predicted.copy()
    forces = np.zeros_like(expected)
    terms = np.zeros_like(expected)
    for _ in range(iterations):
        base = expected[:, 1, 2:3]
        heights = expected[:, 2:, 0] * [1, -1]
        elongation = target - base
        rise = (double_area - heights * target) / base
        # Both faces share nodes 0 and 1, so each face's load is halved, for every node it moves and the reaction
        # on node 0 alike: the plain sum over-shoots a node with several faces, which diverges on a mesh.
        expected[:, 2:, 0] += rise * [1, -1] / 2
        expected[:, 1, 2] += elongation.sum(axis=1) / 2
        for face, mass_sign in enumerate([0.5, -2]):
            load = -2 * np.stack((rise[:, face] * mass_sign, np.zeros(count), elongation[:, face]), axis=1)
            forces[:, 0] += load
            terms[:, 0] += abs(load)
    reference_check(result.position, expected)
    reference_check(result.velocity, 2 * (expected - data['position']), 2 * (abs(expected) + abs(data['position'])))
    reference_check(result.reaction_force, forces, terms, max(1, iterations))


@pytest.mark.parametrize('mode', ['disabled', 'padding', 'singular', 'direction', 'collapsed', 'fixed'])
def test_no_response(dtype, mode):
    data = _case(dtype)
    data['growth_rate'].fill(0.25)
    if mode == 'disabled':
        data['constraint_valid'].fill(False)
        data['growth_rate'].fill(np.nan)
    elif mode == 'padding':
        data['valid'][0, 2] = False
        data['inv_mass'][0, 2] = np.nan
    elif mode == 'singular':
        data['material'][0, 0, 2] = [2, 0]
    elif mode == 'direction':
        data['direction'].fill(0)
    elif mode == 'collapsed':
        data['position'].fill(0)
    else:
        data['inv_mass'].fill(0)
    result = _run(data)
    assert result.position.tobytes() == result.predicted_position.tobytes()
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.reaction_force, 0)
    if mode in ('collapsed', 'fixed'):
        reference_check(result.rest_area, [[np.exp(0.5) / 2]])
    else:
        assert result.material.tobytes() == data['material'].tobytes()


@pytest.mark.parametrize('field,value', [('timestep', 0), ('iterations', True), ('iterations', -1),
                                         ('lower', 5), ('upper', np.nan), ('region', 1), ('triangles', -1),
                                         ('growth_rate', np.inf), ('effective_time', -1), ('inv_mass', -1)])
def test_invalid_input(field, value):
    data = _case(np.float32)
    if isinstance(data[field], np.ndarray):
        data[field].fill(value)
    else:
        data[field] = value
    with pytest.raises(ValueError):
        pbd_surface_growth(**data)


def _frame(count=1):
    points = np.array([[-0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    position = np.tile(points, (count, 1, 1))
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.tile(np.array([0, 1, 2, .5], np.float32), (count, 1)),
                material=np.tile(points[:3, :2], (count, 2, 1, 1)),
                direction=np.tile(np.array([[1, 0], [0, -2]], np.float32), (count, 1, 1)),
                region=np.array([1, 0], np.int32), growth_rate=np.zeros((count, 2, 2), np.float32),
                effective_time=np.ones((count, 2), np.float32), lower=np.full((count, 2), .125, np.float32),
                upper=np.full((count, 2), 4, np.float32), triangles=NODES, valid=np.ones((count, 4), bool),
                constraint_valid=np.ones((count, 2), bool))


def kernel_check(data, iterations, actual):
    expected = pbd_surface_growth(**data, iterations=iterations)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    active = data['constraint_valid'] & data['valid'][:, NODES].all(axis=-1)
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(got), np.isfinite(ref), err_msg=name)
        finite = np.isfinite(ref)
        scale = abs(ref[finite].astype(float))
        ratio = abs(got[finite].astype(float) - ref[finite]) / (LIMIT * (1 + scale))
        assert ratio.max(initial=0) <= 1, (name, ratio.max(), got, ref)
        if name in ('predicted_position', 'position', 'velocity'):
            mask = fixed
        elif name == 'reaction_force':
            mask = ~fixed | ~data['valid']
        else:
            mask = ~active
        assert got[mask].tobytes() == ref[mask].tobytes(), name
    return actual


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.material.pbd_surface_growth.kernel import BINDING, GrowthModel, build

    compiled = request.param == 'trn2'
    if compiled:
        compiler = compiled_support.namespace()['compile_trn2']

    @lru_cache(None)
    def kernel_for(iterations):
        kernel = build(GrowthModel(4, NODES, 2, iterations))
        assert kernel.reads == BINDING.reads and kernel.writes == SurfaceGrowthStep._fields
        assert 0 < kernel.sbuf_peak <= CAPACITY
        return kernel

    def launch(data, iterations=2):
        kernel = kernel_for(iterations)
        count = len(data['position'])
        fields = {name: data[name] for name in kernel.reads}
        fields['region'] = np.broadcast_to(data['region'], (count, 2))
        fields['timestep'] = np.full((count, 3), data['timestep'], np.float32)
        batches = []
        for args in kernel.batches(SimpleNamespace(nenv=count, **fields)):
            if compiled:
                folder = tmp_path_factory.mktemp('surface_growth')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compiler(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                stats = resources(folder)
                assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
                assert stats['instructions']['DMA'] >= len(kernel.reads) + len(kernel.writes)
            else:
                outputs = kernel.simulate_batch(*args)
            assert [tile.shape[2:] for tile in outputs] == [(2, 6), (2, 4), (2, 1)] + [(4, 3)] * 4
            assert all(tile.shape[:2] == (128, 1) for tile in outputs)
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        values = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
        result = SurfaceGrowthStep(values[0].reshape(count, 2, 3, 2), values[1].reshape(count, 2, 2, 2),
                                   values[2][..., 0], *values[3:])
        return kernel_check(data, iterations, result)

    return launch


def test_principal_and_transverse(run):
    data = _frame(7)
    data['growth_rate'][:] = np.log([[1, .5], [1.5, 1]])
    data['velocity'][:, 2, 1] = .25
    data['acceleration'][:, 3, 2] = -.5
    result = run(data, 0)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.reaction_force, 0)
    assert np.all(result.material[:, 0, 1, 0] > 1) and np.all(result.material[:, 1, 1, 0] < 1)


def test_shared_edge_rebind(run):
    data = _frame()
    data['growth_rate'][:] = np.log([[1.25, 1], [1, .75]])
    first = run(data)
    data['region'][:] = 0
    data['growth_rate'][:, 0] = [.125, -.125]
    data['position'][:, 1, 0] = 1.125
    second = run(data)
    assert np.any(second.reaction_force[:, 0])
    assert not np.array_equal(first.position, second.position)
    with pytest.raises(AssertionError, match='material'):
        kernel_check(data, 2, first)


def test_stop_restart_history(run):
    data = _frame()
    data['growth_rate'][:] = np.log([[.25, 1], [2, 2]])
    data['lower'][:] = .25
    data['upper'][:] = 1
    first = run(data, 1)
    np.testing.assert_array_equal(first.rest_area, [[1., .25]])
    data.update(material=first.material, position=first.position, velocity=first.velocity)
    data['effective_time'][:] = 0
    stopped = run(data, 1)
    assert stopped.material.tobytes() == first.material.tobytes()
    data.update(material=stopped.material, position=stopped.position, velocity=stopped.velocity)
    data['effective_time'][:] = .25
    data['growth_rate'] *= -1
    restarted = run(data, 1)
    assert restarted.rest_area[0, 0] < 1 and restarted.rest_area[0, 1] > .25
    with pytest.raises(AssertionError, match='material'):
        kernel_check(data, 1, restarted._replace(material=first.material))
    repeated = dict(data, material=restarted.material)
    with pytest.raises(AssertionError, match='material'):
        kernel_check(repeated, 1, restarted)


def test_oblique_chart_fixed(run):
    data = _frame()
    data['inv_mass'][:] = 0
    data['direction'][:] = [3, 4]
    data['material'] += [2, -1]
    data['growth_rate'][:] = [.25, -.25]
    result = run(data)
    assert np.all(result.rest_metric[..., 0, 1] != 0)
    assert result.position.tobytes() == data['position'].tobytes()
    np.testing.assert_array_equal(result.reaction_force, 0)


def test_oblique_projection(run):
    data = _frame(7)
    data['direction'][:] = [[3, 4], [-4, 3]]
    data['material'][:, 0, 1] = [1, .25]
    data['position'][:, 1, 2] = .125
    data['velocity'][:, 2, 0] = .25
    data['acceleration'][:, 3, 1] = -.5
    data['growth_rate'][:] = [[.125, -.25], [.25, .0625]]
    data['effective_time'][:, 0] = np.arange(7, dtype=np.float32) / 8
    result = run(data, 1)
    assert np.any(result.velocity[:, 1, 1])


def test_outward_stop_still_projects(run):
    data = _frame()
    data['upper'][:, 0] = .5
    data['lower'][:, 1] = .625
    data['growth_rate'][:] = [[-.5, .25], [.5, -.25]]
    data['position'][:, 2, 1] = 1.5
    result = run(data, 1)
    assert result.material.tobytes() == data['material'].tobytes()
    np.testing.assert_array_equal(result.rest_area, .5)
    assert result.position[0, 2, 1] < result.predicted_position[0, 2, 1]


def test_invalid_and_padding(run):
    data = _frame(7)
    data['constraint_valid'][::2, 0] = False
    data['valid'][1::2, 3] = False
    data['material'][::2, 0] = np.nan
    data['inv_mass'][1::2, 3] = np.nan
    data['growth_rate'][:] = [.125, 0]
    result = run(data, 1)
    np.testing.assert_array_equal(result.rest_area[::2, 0], 0)
    np.testing.assert_array_equal(result.rest_metric[1::2, 1], 0)


def test_singular_and_directionless(run):
    data = _frame()
    data['material'][:, 0, 2] = [2, 0]
    data['direction'][:, 1] = 0
    data['position'][:, 1] = [2, .5, 0]
    data['growth_rate'][:] = .5
    result = run(data)
    assert result.material.tobytes() == data['material'].tobytes()
    assert result.position.tobytes() == data['position'].tobytes()


def test_rank_one_area_priority(run):
    data = _frame()
    data['constraint_valid'][:, 1] = False
    data['inv_mass'][:] = [0, 1, 0, 0]
    data['position'][:, 1, 0] = 2
    data['position'][:, 2, 1] = 2
    result = run(data, 1)
    assert result.position[0, 1, 0] == .5


def test_batch_tail(run):
    data = _frame(129)
    data['growth_rate'][:, 0, 0] = np.linspace(-.125, .125, 129)
    data['effective_time'][:, 1] = np.linspace(0, 1, 129)
    data['growth_rate'][:, 1, 1] = .25
    data['position'][:, 1, 0] += np.arange(129, dtype=np.float32) / 1024
    result = run(data)
    assert np.all(result.rest_area[-1] > result.rest_area[0])
