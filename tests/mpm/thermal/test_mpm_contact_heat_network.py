"""Closed-form calorimetry and an independent edge-incidence matrix iteration.

Check both simulator levels against the full contact heat network float32 interface.
"""

from itertools import count
from math import prod
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_contact_heat_network.reference import run
from neuron_sim.mpm.thermal.mpm_contact_heat_network.reference import run as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, particles=2, environments=1):
    shape = (environments, particles)
    return dict(mass=np.ones(shape, dtype), specific_heat=np.ones(shape, dtype),
                temperature=np.zeros(shape, dtype), material=np.tile(np.arange(particles), (environments, 1)),
                valid=np.ones(shape, bool), node_index=np.zeros((*shape, 1), np.int32),
                weight=np.ones((*shape, 1), dtype), neighbor_valid=np.ones((*shape, 1), bool),
                grid_shape=(1, 1, 1), resistance=np.ones((particles, particles), dtype), dt=1, rounds=3)


def _check(actual, expected, dtype, *, scale=None, steps=1):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    error = np.abs(actual.astype(np.float64) - expected)
    _bound(error, dtype, scale, steps)


def _bound(error, dtype, scale, steps):
    ratio = error / (16 * np.finfo(dtype).eps * steps * (scale + 1))
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('rounds', [1, 5])
def test_two_capacities(dtype, rounds):
    case = _case(dtype)
    case['mass'][0] = [2, 3]
    case['specific_heat'][0] = [1, 2]
    case['temperature'][0] = [10, 2]
    case.update(dt=.5, rounds=rounds, resistance=[[0, 1], [1, 0]])
    result = run(**case)
    transfer = 8 / (1 / .5 + 1 / 2 + 1 / 6)
    expected = [10 - transfer / 2, 2 + transfer / 6]
    for sweep in range(rounds):
        _check(result.round_pair_heat[0, sweep, 0], [[0, -transfer], [transfer, 0]], dtype)
        _check(result.round_temperature[0, sweep, 0], expected, dtype)
    _check(result.particle_temperature, [expected], dtype)
    _check(result.grid_heat_new, [[[20 - transfer, 12 + transfer]]], dtype)
    np.testing.assert_array_equal(case['temperature'], [[10, 2]])


def _matrix(capacity, initial, resistance, dt, rounds):
    incidence = np.array([[1., 1., 0.], [-1., 0., 1.], [0., -1., -1.]])
    upper = np.triu_indices(3, 1)
    matrix = np.diag(resistance[upper]) + dt * incidence.T @ np.diag(1 / capacity) @ incidence
    rhs = -dt * incidence.T @ initial
    solution = np.zeros(3)
    for _ in range(rounds):
        solution = np.linalg.solve(np.tril(matrix), rhs - np.triu(matrix, 1) @ solution)
        pair = np.zeros((3, 3))
        pair[upper] = solution
        yield pair - pair.T, initial + (incidence @ solution) / capacity


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_capacity_matrix(dtype, environments):
    case = _case(dtype, 3, environments)
    rng = np.random.default_rng(46)
    case['mass'][:] = rng.integers(1, 5, size=(environments, 3))
    case['specific_heat'][:] = [1, 2, .5]
    case['temperature'][:] = rng.uniform(0, 4, size=(environments, 3))
    case['dt'] = rng.uniform(.25, 1, size=environments).astype(dtype)
    case['resistance'][:] = [[0, .25, 1], [.25, 0, .5], [1, .5, 0]]
    case['rounds'] = 6
    result = run(**case)
    capacity = (case['mass'] * case['specific_heat']).astype(float)
    initial = case['temperature'].astype(float)
    pairs, temperatures = [], []
    for env in range(environments):
        trace = list(_matrix(capacity[env], initial[env], case['resistance'].astype(float),
                             float(case['dt'][env]), case['rounds']))
        pair, temperature = zip(*trace, strict=True)
        pairs.append(pair)
        temperatures.append(temperature)
    pairs, temperatures = np.array(pairs), np.array(temperatures)
    np.testing.assert_array_equal(result.round_pair_heat, -result.round_pair_heat.swapaxes(-1, -2))
    _check(result.round_pair_heat[:, :, 0], pairs, dtype)
    _check(result.round_temperature[:, :, 0], temperatures, dtype)
    _check(result.pair_heat[:, 0], pairs[:, -1], dtype)
    _check(result.contact_heat[:, 0], pairs[:, -1].sum(-1), dtype, scale=np.abs(pairs[:, -1]).sum(-1), steps=6)
    _check(result.grid_temperature_new[:, 0], temperatures[:, -1], dtype)
    _check(result.grid_heat_new[:, 0], temperatures[:, -1] * capacity, dtype)
    _check(result.particle_temperature, temperatures[:, -1], dtype)
    energy = (capacity[:, None] * result.round_temperature[:, :, 0]).sum(-1)
    original = (capacity * initial).sum(-1, keepdims=True)
    _bound(np.abs(energy - original), dtype,
           original + (capacity[:, None] * np.abs(temperatures)).sum(-1), np.arange(1, 7))


def test_material_faces_and_slot_return(dtype):
    case = _case(dtype, 4)
    case['mass'][0] = [2, 1, 2, 1]
    case['temperature'][0] = [8, 4, 0, 4]
    case['material'][0] = [0, 0, 1, 1]
    case.update(grid_shape=(1, 1, 2), conductance=[[0, 0, .5], [0, 0, .25]],
                resistance=[[[0, 1], [1, 0]], [[0, 2], [2, 0]]],
                node_index=np.array([[[0, 1, 0], [0, -1, 9], [0, 0, 0], [1, 1, 1]]]),
                weight=np.array([[[1, 2, 1], [3, -1, 5], [1, 0, 0], [1, 1, 0]]], dtype),
                neighbor_valid=np.ones((1, 4, 3), bool))
    case['neighbor_valid'][0, 1, 2] = False
    result = run(**case)
    expected = ([[2, 2], [1, 1]], [[12, 0], [8, 4]], [[6, 0], [8, 4]], [[1, 1], [-1, -1]])
    for field, target in zip(result[:4], expected, strict=True):
        np.testing.assert_array_equal(field[0], target)
    np.testing.assert_array_equal(result.contact_heat, [[[-3, 3], [-1, 1]]])
    np.testing.assert_array_equal(result.grid_heat_new, [[[10, 4], [6, 4]]])
    np.testing.assert_array_equal(result.particle_temperature, [[8 - .5 * 1 - .5 * 2, 3, 2, 4]])
    np.testing.assert_array_equal((case['mass'] * result.particle_temperature).sum(), 24)


@pytest.mark.parametrize('mode', ['equal', 'insulated', 'off', 'zero_dt', 'missing', 'unsupported'])
def test_no_response(dtype, mode):
    case = _case(dtype)
    case['temperature'][0] = [5, 5 if mode == 'equal' else -3]
    if mode == 'insulated':
        case['resistance'].fill(np.inf)
    elif mode == 'off':
        case['contact'] = False
    elif mode == 'zero_dt':
        case['dt'] = 0
    elif mode == 'missing':
        case['material'].fill(0)
    elif mode == 'unsupported':
        case['weight'][0, 1] = 0
        case['material'][0, 1] = -1
        case['node_index'][0, 1] = 8
    result = run(**case)
    np.testing.assert_array_equal(result.round_pair_heat, 0)
    np.testing.assert_array_equal(result.grid_heat_new, result.grid_heat)
    np.testing.assert_array_equal(result.particle_temperature, case['temperature'])


def test_disconnected_components_and_missing_phase(dtype):
    case = _case(dtype, 5)
    case['temperature'][0] = [9, 0, 1, 7, 40]
    case['resistance'][:2, 2:4] = np.inf
    case['resistance'][2:4, :2] = np.inf
    case['valid'][0, 4] = False
    result = run(**case, history=np.ones((1, 1, 5, 5), dtype))
    np.testing.assert_array_equal(result.particle_temperature, [[6, 3, 3, 5, 40]])
    np.testing.assert_array_equal(result.history[..., 4], 0)
    np.testing.assert_array_equal(result.history[..., :2, 2:4], 0)
    np.testing.assert_array_equal(result.grid_temperature_new, [[[6, 3, 3, 5, 0]]])


def test_node_local_contact(dtype):
    case = _case(dtype, 4)
    case['material'][0] = [0, 1, 0, 1]
    case['temperature'][0] = [9, 0, 0, 9]
    case['node_index'][0, 2:] = 1
    case.update(grid_shape=(2, 1, 1), resistance=np.ones((2, 2), dtype))
    mask = np.ones((1, 2, 2, 2), bool)
    mask[:, 1] = False
    first = run(**case, contact=mask)
    np.testing.assert_array_equal(first.particle_temperature, [[6, 3, 0, 9]])
    case['temperature'] = first.particle_temperature
    second = run(**case, contact=~mask, history=first.history)
    np.testing.assert_array_equal(second.particle_temperature, [[6, 3, 3, 6]])
    np.testing.assert_array_equal(second.history[0, :, 0, 1], [0, 3])


def test_contact_cycles_and_reset(dtype):
    case = _case(dtype, 2, 3)
    case['temperature'][:, 0] = 27
    first = run(**case)
    case['temperature'] = first.particle_temperature
    second = run(**case, contact=np.array([True, False, True])[:, None, None, None],
                 history=first.history, reset=[False, False, True])
    case['temperature'] = second.particle_temperature
    third = run(**case, history=second.history)
    for state, totals in [(first, [9, 9, 9]), (second, [12, 0, 3]), (third, [13, 3, 4])]:
        np.testing.assert_array_equal(state.history[:, 0, 1, 0], totals)
        np.testing.assert_array_equal(state.history, -state.history.swapaxes(-1, -2))
        np.testing.assert_array_equal(state.particle_temperature.sum(-1), 27)
    np.testing.assert_array_equal(third.particle_temperature, [[14, 13], [15, 12], [14, 13]])


@pytest.mark.parametrize('field', ['node_index', 'material'])
def test_active_index(dtype, field):
    case = _case(dtype)
    case[field].fill(-1)
    with pytest.raises(IndexError):
        run(**case)


@pytest.mark.parametrize('resistance', [[[0, 1], [2, 0]], [[0, 0], [0, 0]], [[0, np.inf], [1, 0]]])
def test_invalid_edge(dtype, resistance):
    case = _case(dtype)
    case['resistance'] = resistance
    with pytest.raises(ValueError):
        run(**case)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_contact_heat_network import kernel

    sequence = count()

    def execute(case):
        if request.param == 'nki':
            return kernel.run(**case)
        spec, data = kernel.bind(**case)
        leaf = kernel.build(spec)
        from tests.support.compiled import compile_trn2
        batches = []
        for args in leaf.batches(data):
            folder = tmp_path / str(next(sequence))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] <= leaf.instructions['DMA']
            batches.append(outputs)
        arrays = []
        for name, chunks in zip(leaf.writes, zip(*batches, strict=True), strict=True):
            arrays.append(np.concatenate(chunks)[:data.nenv].reshape(getattr(data, name).shape))
        return kernel.ContactHeat(*arrays)

    return execute


def case_for(envs=7, materials=3, rounds=3, shape=(1, 1, 1), particles=None, slots=1):
    rng = np.random.default_rng(146)
    size = (envs, particles or materials)
    stencil = (*size, slots)
    nodes = prod(shape)
    resistance = rng.uniform(.2, .9, (envs, nodes, materials, materials)).astype(np.float32)
    resistance += resistance.swapaxes(-1, -2)
    return dict(mass=rng.uniform(.5, 2, size).astype(np.float32),
                specific_heat=rng.uniform(.5, 2, size).astype(np.float32),
                temperature=rng.uniform(.2, 6, size).astype(np.float32),
                material=np.stack([rng.permutation(size[1]) % materials for _ in range(envs)]),
                valid=np.ones(size, bool), node_index=rng.integers(nodes, size=stencil),
                weight=rng.uniform(.1, 2, stencil).astype(np.float32), neighbor_valid=np.ones(stencil, bool),
                grid_shape=shape, resistance=resistance, dt=rng.uniform(.1, .5, envs).astype(np.float32),
                rounds=rounds, contact=np.ones(resistance.shape, bool))


def check(launch, case, prior=None):
    expected = reference(**(case if prior is None else dict(case, temperature=prior.particle_temperature,
                                                            history=prior.history)))
    actual = launch(case)
    assert actual._fields == expected._fields
    for name in expected._fields:
        got, goal = getattr(actual, name), getattr(expected, name)
        assert got.shape == goal.shape and got.dtype == goal.dtype == np.float32
        assert np.isfinite(got).all()
        error = abs(got.astype(np.float64) - goal)
        ratio = error / (16 * np.finfo(np.float32).eps * (abs(goal.astype(np.float64)) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], goal[worst])
    np.testing.assert_array_equal(actual.round_pair_heat, -actual.round_pair_heat.swapaxes(-1, -2))
    np.testing.assert_array_equal(actual.pair_heat, actual.round_pair_heat[:, -1])
    np.testing.assert_array_equal(actual.grid_temperature_new, actual.round_temperature[:, -1])
    return actual, expected


@pytest.mark.simulator
def test_reverse_flow(launch):
    case = case_for(1, 2, 1)
    case['material'][:] = [0, 1]
    case['mass'][:] = 1
    case['specific_heat'][:] = 1
    case['temperature'][:] = [8, 2]
    case.update(weight=np.ones((1, 2, 1), np.float32), dt=.5, resistance=[[0, 1], [1, 0]])
    result, _ = check(launch, case)
    np.testing.assert_allclose(result.pair_heat[0, 0], [[0, -1.5], [1.5, 0]], rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.simulator
@pytest.mark.parametrize('envs,rounds', [(7, 1), (7, 6), (129, 3)])
def test_competing_edges(launch, envs, rounds):
    case = case_for(envs, rounds=rounds)
    result, _ = check(launch, case)
    assert np.count_nonzero(result.pair_heat[-1]) == 6
    if rounds > 1:
        assert np.any(result.round_temperature[:, 0] != result.grid_temperature_new)


@pytest.mark.simulator
def test_disconnected(launch):
    case = case_for()
    case['contact'][:] = False
    case['history'] = np.ones_like(case['resistance'])
    case['temperature'][0, 1] = -0.
    result, expected = check(launch, case)
    np.testing.assert_array_equal(result.history, 0.)
    for name in ('round_pair_heat', 'history'):
        np.testing.assert_array_equal(getattr(result, name).view(np.uint32), getattr(expected, name).view(np.uint32))
    np.testing.assert_array_equal(result.particle_temperature.view(np.uint32), case['temperature'].view(np.uint32))


@pytest.mark.simulator
def test_separate_components(launch):
    case = case_for(materials=4, rounds=2)
    case['contact'][:, :, :2, 2:] = False
    case['contact'][:, :, 2:, :2] = False
    result, _ = check(launch, case)
    np.testing.assert_array_equal(result.pair_heat[:, :, :2, 2:], 0.)
    assert np.all(result.pair_heat[:, :, 0, 1] != 0)
    assert np.all(result.pair_heat[:, :, 2, 3] != 0)


@pytest.mark.simulator
def test_missing_and_insulated(launch):
    case = case_for()
    case['resistance'][::2, :, 0, 1] = case['resistance'][::2, :, 1, 0] = np.inf
    case['valid'][1::2, 0] = False
    case['mass'][2, 1] = 0
    case['specific_heat'][4, 2] = -1
    case['dt'][-1] = 0
    case['history'] = np.full_like(case['resistance'], .75)
    result, _ = check(launch, case)
    np.testing.assert_array_equal(result.history[::2, :, 0, 1], 0.)
    np.testing.assert_array_equal(result.particle_temperature[-1], case['temperature'][-1])


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(1, 1, 3), (2, 2, 1)])
def test_faces_and_slots(launch, shape):
    case = case_for(7, 2, 2, shape, particles=8, slots=3)
    case['conductance'] = [[.11, .07, .05], [.08, .09, .13]]
    case['node_index'][:, 0, 1] = case['node_index'][:, 0, 0]
    case['neighbor_valid'][:, 1, 2] = False
    case['node_index'][:, 1, 2] = -99
    case['weight'][:, 2, 0] = -1
    case['weight'][:, 3] = 0
    case['material'][:, 3] = 88
    case['contact'][::2, 0] = False
    result, _ = check(launch, case)
    assert np.any(result.conduction_heat)
    np.testing.assert_array_equal(result.particle_temperature[:, 3], case['temperature'][:, 3])


@pytest.mark.simulator
def test_continuous_switches(launch):
    case = case_for()
    prior = None
    for step in range(3):
        case['contact'][::2, :, 0, 2] = case['contact'][::2, :, 2, 0] = step != 1
        case['reset'] = (np.arange(7) % 3 == 1) & (step == 2)
        result, prior = check(launch, case, prior)
        if step == 1:
            np.testing.assert_array_equal(result.history[::2, :, 0, 2], 0.)
        if step == 2:
            np.testing.assert_array_equal(result.history[::2, :, 0, 2], result.pair_heat[::2, :, 0, 2])
            np.testing.assert_array_equal(result.history[1::3], result.pair_heat[1::3])
        case.update(temperature=result.particle_temperature, history=result.history)


def _subnormal_case():
    """Material 1 at the node holds only particle 1, of 2**-135 kg: a subnormal material capacity in contact with
    material 0."""
    case = case_for(7, 2, 3)
    case['material'][:] = [0, 1]
    case['mass'][:, 1] = 2.**-135
    case['specific_heat'][:, 1] = 1
    return case


def test_reference_subnormal_node_capacity():
    """A material node whose capacity is at or below the smallest normal float32 is empty
    (``mpm_grid_update.static.held``): no contact, and its particle keeps its temperature. Its reciprocal capacity
    overflowed to inf on every device before, so the contact sweep returned NaN (test_subnormal_node_capacity checks
    the device, 2026-12-28)."""
    case = _subnormal_case()
    result = reference(**case)
    assert (0 < result.grid_capacity[:, 0, 1]).all()
    assert (result.grid_capacity[:, 0, 1] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.pair_heat, 0)
    np.testing.assert_array_equal(result.particle_temperature[:, 1], case['temperature'][:, 1])
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
def test_subnormal_node_capacity(launch):
    case = _subnormal_case()
    actual, _ = check(launch, case)
    np.testing.assert_array_equal(actual.particle_temperature[:, 1], case['temperature'][:, 1])
