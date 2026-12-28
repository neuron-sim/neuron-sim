"""Dense transfer and graph Laplacian references for small thermal grids.

Identical thermal histories on the NKI and trn2 simulators.
"""

from math import prod
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_heat_transfer.reference import run
from neuron_sim.mpm.thermal.mpm_heat_transfer import reference as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, shape=(2, 2, 2), batch=1):
    count = prod(shape)
    fields = (batch, count)
    return dict(
        mass=np.ones(fields, dtype), specific_heat=np.full(fields, 2, dtype),
        temperature=np.arange(batch * count, dtype=dtype).reshape(fields) % 17,
        valid=np.ones(fields, bool), node_index=np.tile(np.arange(count)[None, :, None], (batch, 1, 1)),
        weight=np.ones((*fields, 1), dtype), neighbor_valid=np.ones((*fields, 1), bool),
        grid_shape=shape, conductance=(1, 2, 4), dt=1 / 8,
    )


def _matrix(case):
    shape = case['grid_shape']
    count = prod(shape)
    batch, particles = case['mass'].shape
    coords = np.array(list(np.ndindex(shape))).reshape(count, 3)
    distance = np.abs(coords[:, None] - coords[None, :])
    graph = (distance.sum(axis=-1) == 1) * (distance @ np.broadcast_to(case['conductance'], 3))
    steps = np.broadcast_to(case['dt'], batch)
    power = np.broadcast_to(case.get('boundary_power', 0), (batch, count))
    fixed = np.broadcast_to(case.get('fixed', False), (batch, count))
    target = np.broadcast_to(case.get('fixed_temperature', 0), (batch, count))
    rows = []
    for env in range(batch):
        basis = np.zeros((count, particles))
        capacities = case['mass'][env].astype(float) * case['specific_heat'][env]
        temp = case['temperature'][env].astype(float)
        for particle in range(particles):
            if not case['valid'][env, particle] or case['mass'][env, particle] <= 0 or capacities[particle] <= 0:
                continue
            for node in range(count):
                slots = case['neighbor_valid'][env, particle] & (case['node_index'][env, particle] == node)
                basis[node, particle] = sum(max(0., float(value)) for value in case['weight'][env, particle, slots])
            total = sum(basis[:, particle])
            if total:
                basis[:, particle] /= total
        capacity = basis @ capacities
        heat = basis @ (capacities * temp)
        live = capacity > 0
        inverse = np.diag([1 / value if value else 0 for value in capacity])
        initial = inverse @ heat
        held = fixed[env] & live
        adjacency = graph * np.outer(live, live)
        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        internal = -float(steps[env]) * laplacian @ np.where(held, target[env], initial)
        final_heat = np.where(held, target[env] * capacity, heat + internal + live * float(steps[env]) * power[env])
        external = final_heat - heat - internal
        final = inverse @ final_heat
        updated = temp + basis.T @ (final - initial)
        rows.append((capacity, heat, initial, internal, external, final_heat, final, updated))
    return tuple(np.stack(column) for column in zip(*rows, strict=True))


def _reference_check(case):
    expected = _matrix(case)
    result = run(**case)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == case['mass'].dtype
        np.testing.assert_array_equal(actual, reference)
    capacity = case['mass'] * case['specific_heat']
    change = (result.particle_temperature - case['temperature']) * capacity
    np.testing.assert_array_equal(change.sum(axis=1), result.boundary_heat.sum(axis=1))
    np.testing.assert_array_equal(result.conduction_heat.sum(axis=1), np.zeros(len(capacity)))
    return result


@pytest.mark.parametrize('shape', [(1, 1, 2), (2, 3, 4), (3, 1, 3)])
def test_face_laplacian(dtype, shape):
    case = _reference_case(dtype, shape)
    case['temperature'][0, 0] = 16
    _reference_check(case)


def test_capacity_weighted_shared_node(dtype):
    case = _reference_case(dtype, (1, 1, 3))
    case['node_index'][0, :, 0] = [0, 0, 1]
    case['mass'][0] = [1, 2, 1]
    case['specific_heat'][0] = [6, 1, 2]
    case['temperature'][0] = [12, 4, 2]
    result = _reference_check(case)
    np.testing.assert_array_equal(result.grid_temperature, [[10, 2, 0]])
    np.testing.assert_array_equal(result.particle_temperature, [[11.5, 3.5, 4]])


def test_truncated_duplicate_and_missing_slots(dtype):
    case = _reference_case(dtype, (1, 1, 4))
    case['node_index'] = np.array([[[0, 0, 1, -1], [1, 2, 2, 9], [-1] * 4, [3] * 4]])
    case['weight'] = np.array([[[1, 1, 2, 4], [2, 1, 1, 8], [1] * 4, [0] * 4]], dtype)
    case['neighbor_valid'] = (case['node_index'] >= 0) & (case['node_index'] < 4)
    case['temperature'][0] = [16, 0, 41, 12]
    result = _reference_check(case)
    np.testing.assert_array_equal(result.grid_capacity, [[1, 2, 1, 0]])
    np.testing.assert_array_equal(result.particle_temperature, [[14, 2, 41, 12]])


def test_insulated_gaps_and_inactive(dtype):
    case = _reference_case(dtype, (1, 1, 6))
    case['mass'][0, 1] = 0
    case['specific_heat'][0, 3] = -1
    case['valid'][0, 4] = False
    case['node_index'][0, 4] = -1
    result = _reference_check(case)
    np.testing.assert_array_equal(result.particle_temperature, case['temperature'])


def test_local_thermostat_and_flux(dtype):
    case = _reference_case(dtype, (1, 2, 3), 7)
    case['valid'][:, 3] = False
    case['fixed'] = np.zeros_like(case['valid'])
    case['fixed'][:, [1, 3]] = True
    case['fixed_temperature'] = np.arange(7, dtype=dtype)[:, None] + 5
    case['boundary_power'] = np.array([2, 10, -4, 9, 0, 0], dtype)
    case['dt'] = np.arange(1, 8, dtype=dtype) / 64
    result = _reference_check(case)
    np.testing.assert_array_equal(result.grid_temperature_new[:, 1], case['fixed_temperature'][:, 0])
    np.testing.assert_array_equal(result.boundary_heat[:, 3], np.zeros(7))


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_closed_cross_cell_history(dtype, batch):
    case = _reference_case(dtype, (1, 1, 4), batch)
    case['temperature'][-1] = [16, 0, 8, 4]
    initial = case['temperature'].copy()
    history = []
    for step in range(5):
        nodes = np.roll(np.arange(4), step // 2)
        support = np.stack((nodes, nodes ^ 1), axis=-1)
        case['node_index'] = np.broadcast_to(support, (batch, 4, 2))
        case['weight'] = np.broadcast_to(np.array([1, step % 2], dtype), (batch, 4, 2))
        case['neighbor_valid'] = np.ones((batch, 4, 2), bool)
        previous = case['temperature'].copy()
        result = _reference_check(case)
        np.testing.assert_array_equal(case['temperature'], previous)
        np.testing.assert_array_equal(result.particle_temperature.sum(axis=1), initial.sum(axis=1))
        history.append(result)
        case['temperature'] = result.particle_temperature
    np.testing.assert_array_equal(history[0].grid_heat, 2 * initial)
    assert not np.array_equal(history[-1].particle_temperature, initial)


def test_empty_grid(dtype):
    case = _reference_case(dtype, (1, 1, 2))
    case['grid_shape'] = (2, 0, 1)
    case['neighbor_valid'].fill(False)
    _reference_check(case)


def test_no_exchange_preserves_particle_contrast(dtype):
    case = _reference_case(dtype)
    case['node_index'].fill(0)
    case['dt'] = 0
    case['boundary_power'] = 10
    result = _reference_check(case)
    np.testing.assert_array_equal(result.particle_temperature, case['temperature'])


def test_random_matrix_float32():
    rng = np.random.default_rng(21)
    case = _reference_case(np.float32, (2, 2, 3), 129)
    for name in ('mass', 'specific_heat', 'temperature'):
        case[name] = rng.uniform(1, 4, case[name].shape).astype(np.float32)
    slots = (*case['mass'].shape, 5)
    case['node_index'] = rng.integers(12, size=slots)
    case['weight'] = rng.random(slots, dtype=np.float32)
    case['neighbor_valid'] = rng.random(slots) > 0.2
    case['conductance'] = 0.125
    case['boundary_power'] = rng.uniform(-0.25, 0.25, case['mass'].shape).astype(np.float32)
    case['dt'] = 0.001
    expected = _matrix(case)
    actual = run(**case)
    bound = 16 * np.finfo(np.float32).eps
    ratios = []
    for field, reference in zip(actual, expected, strict=True):
        assert field.dtype == np.float32
        ratios.append(np.max(np.abs(field.astype(float) - reference) / (1 + np.abs(reference)) / bound))
    capacity = case['mass'].astype(float) * case['specific_heat']
    before = capacity * case['temperature']
    after = capacity * actual.particle_temperature
    residual = (after - before).sum(axis=1) - actual.boundary_heat.astype(float).sum(axis=1)
    scale = (abs(before) + abs(capacity * expected[-1]) + abs(expected[4])).sum(axis=1)
    ratios.append(np.max(abs(residual) / (1 + scale) / bound))
    assert np.max(ratios) <= 1


def _kernel_case(scenario, nenv):
    env = np.arange(nenv)[:, None]
    particle = np.arange(8)[None, :]
    code = env + particle
    index = np.stack((code % 8, (code + 1) % 8, code % 8), axis=2)
    case = dict(mass=(1 + code % 3).astype(np.float32), specific_heat=(1 + code % 4).astype(np.float32),
                temperature=((3 * particle + env) % 17).astype(np.float32), valid=np.ones(code.shape, bool),
                node_index=index, weight=np.broadcast_to(np.array([1, 2, 1], np.float32), index.shape).copy(),
                neighbor_valid=np.ones(index.shape, bool), grid_shape=(2, 2, 2), conductance=(1, 2, 4),
                dt=((1 + env[:, 0] % 3) / 128).astype(np.float32))
    if scenario == 'capacity':
        case.update(grid_shape=(1, 1, 3), conductance=4, dt=1 / 8)
        index.fill(0)
        index[:, 2] = 1
        case['valid'][:, 3:] = False
        case['mass'][:, :3] = [1, 2, 1]
        case['specific_heat'][:, :3] = [6, 1, 2]
        case['temperature'][:, :3] = [12, 4, 2]
    elif scenario == 'subnormal':
        # the 'capacity' line, with particle 3 of 2**-135 kg alone on node 2: a subnormal node capacity
        case = _kernel_case('capacity', nenv)
        case['valid'][:, 3] = True
        case['mass'][:, 3] = 2.**-135
        case['specific_heat'][:, 3] = 1
        case['temperature'][:, 3] = 5
        case['node_index'][:, 3] = 2
    elif scenario == 'gaps':
        case['mass'][:, 1] = 0
        case['specific_heat'][:, 2] = -1
        case['valid'][:, 3] = False
        case['neighbor_valid'][:, 4] = False
        case['weight'][:, 5] = [0, -1, 0]
        case['temperature'][:, 5] = -0.
        index[:, 1:6] = [-1, 99, -2]
        case['neighbor_valid'][:, 0, 2] = False
        index[:, 0, 2] = -1
        case['boundary_power'] = 3
        case['fixed'] = code % 2 == 0
        case['fixed_temperature'] = 20
    elif scenario == 'thermostat':
        case['fixed'] = code % 3 == 0
        case['fixed_temperature'] = 8 + env / 4
        case['boundary_power'] = 2 * particle - 6
    elif scenario == 'insulated':
        case.update(dt=0, boundary_power=42)
        index.fill(0)
    elif scenario == 'random':
        rng = np.random.default_rng(121)
        for name in ('mass', 'specific_heat', 'temperature', 'weight'):
            case[name] = rng.uniform(.5, 4, case[name].shape).astype(np.float32)
        case['node_index'] = rng.integers(12, size=index.shape)
        case['neighbor_valid'] = rng.random(index.shape) > .25
        case.update(grid_shape=(2, 2, 3), boundary_power=rng.uniform(-1, 1, (nenv, 12)), conductance=.125)
    return case


def _compiled(program, data, folder):
    from neuron_sim.mpm.thermal.mpm_heat_transfer import kernel as heat
    from tests.support.compiled import compile_trn2

    batches = []
    for batch, inputs in enumerate(program.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(outputs) == len(numpy_ref.HeatTransfer._fields)
        for name, output in zip(program.writes, outputs, strict=True):
            assert output.shape == (128, 1, getattr(data, name).shape[1], 1)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    fields = []
    for chunks in zip(*batches, strict=True):
        physical = np.concatenate(chunks)[:, 0, :, 0]
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
        fields.append(physical[:data.nenv])
    return heat.HeatTransfer(*fields)


def _bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), strict=True)


def _kernel_check(actual, expected, case):
    assert actual._fields == expected._fields
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        assert np.isfinite(value).all()
        ratio = abs(value.astype(np.float64) - reference) / ((abs(reference.astype(np.float64)) + 1)
                                                            * 16 * np.finfo(np.float32).eps)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], reference[worst])
    occupied = expected.grid_capacity > 0
    np.testing.assert_array_equal(actual.grid_capacity > 0, occupied)
    for value, reference in zip(actual[:-1], expected[:-1], strict=True):
        _bits(value[~occupied], reference[~occupied])
    fixed = occupied & case.get('fixed', False)
    _bits(actual.grid_temperature_new[fixed], expected.grid_temperature_new[fixed])
    supported = (case['neighbor_valid'] & (case['weight'] > 0)).any(axis=-1)
    active = case['valid'] & (case['mass'] > 0) & (case['specific_heat'] > 0) & supported
    unchanged = ~active | (np.broadcast_to(case['dt'], (len(active),))[:, None] == 0)
    _bits(actual.particle_temperature[unchanged], case['temperature'][unchanged])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('scenario,nenv', [('capacity', 1), ('gaps', 7), ('thermostat', 7), ('insulated', 1),
                                            ('faces', 129), ('random', 7), ('history', 129), ('subnormal', 7)])
def test_transfer(level, scenario, nenv, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_heat_transfer import kernel as heat

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    case = _kernel_case(scenario, nenv)
    model, data = heat.prepare(**case)
    program = heat.build(model)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    assert program.writes == numpy_ref.HeatTransfer._fields
    history = []
    reference_temperature = case['temperature'].copy()
    for step in range(2 if scenario == 'history' else 1):
        if step:
            case['node_index'] = (case['node_index'] + 3) % 8
            case['weight'][:, :, 0] = 3
            case['temperature'] = history[-1].particle_temperature
            case['mass'][:, 0] += 1
            case['specific_heat'][:, 1] += 2
            case['conductance'] = (3, 1, 2)
            _, data = heat.prepare(**case)
        previous = case['temperature'].copy()
        expected = numpy_ref.run(**(case | {'temperature': reference_temperature}))
        if level == 'level1':
            result = program.simulate(data)
            actual = heat.HeatTransfer(*(getattr(result, name) for name in program.writes))
        else:
            actual = _compiled(program, data, tmp_path / str(step))
        _bits(case['temperature'], previous)
        _kernel_check(actual, expected, case)
        if scenario == 'capacity':
            np.testing.assert_allclose(actual.particle_temperature[0, :3], [11.5, 3.5, 4],
                                       rtol=16 * np.finfo(np.float32).eps, atol=0)
        if scenario == 'subnormal':
            np.testing.assert_array_equal(actual.grid_temperature[:, 2], 0)
            np.testing.assert_array_equal(actual.particle_temperature[:, 3], 5)
        if scenario == 'history':
            assert np.any(actual.particle_temperature[-1] != previous[-1])
            assert not np.shares_memory(actual.particle_temperature, case['temperature'])
        reference_temperature = expected.particle_temperature
        history.append(actual)


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    temperature 0, no exchange, and its light particle keeps its temperature. Conduction from its neighbour over
    that capacity overflowed on every device, and the kernel's reciprocal of it was inf even without conduction;
    test_transfer's 'subnormal' scenario checks the device (2026-12-28)."""
    result = numpy_ref.run(**_kernel_case('subnormal', 7))
    assert (0 < result.grid_capacity[:, 2]).all() and (result.grid_capacity[:, 2] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.grid_temperature[:, 2], 0)
    np.testing.assert_array_equal(result.particle_temperature[:, 3], 5)
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['nodes', 'particles', 'slots'])
def test_level1_empty_dimensions(empty):
    from neuron_sim.mpm.thermal.mpm_heat_transfer import kernel as heat

    case = _kernel_case('faces', 7)
    if empty == 'nodes':
        case['grid_shape'] = (2, 0, 1)
        case['neighbor_valid'].fill(False)
    elif empty == 'particles':
        for name in heat.BINDING.reads[:7]:
            case[name] = case[name][:, :0]
    else:
        for name in ('node_index', 'weight', 'neighbor_valid'):
            case[name] = case[name][:, :, :0]
    for value, reference in zip(heat.run(**case), numpy_ref.run(**case), strict=True):
        _bits(value, reference)


@pytest.mark.simulator
def test_level1_active_out_of_bounds():
    from neuron_sim.mpm.thermal.mpm_heat_transfer import kernel as heat

    case = _kernel_case('gaps', 1)
    case['neighbor_valid'][0, 0, 2] = True
    with pytest.raises(IndexError, match='active slot'):
        heat.run(**case)


NON_FINITE = [('temperature', np.nan), ('temperature', np.inf), ('mass', np.inf), ('specific_heat', np.nan)]


@pytest.mark.parametrize('field,bad', NON_FINITE)
@pytest.mark.parametrize('conductance', [0, (1, 2, 4)])
def test_non_finite_particle_leaves_only_itself_out(dtype, field, bad, conductance):
    case = _reference_case(dtype, (1, 2, 2), 2)
    nodes = np.arange(4)
    case['node_index'] = np.broadcast_to(np.stack((nodes, (nodes + 1) % 4), axis=-1), (2, 4, 2)).copy()
    case['weight'] = np.ones((2, 4, 2), dtype)
    case['neighbor_valid'] = np.ones((2, 4, 2), bool)
    case['conductance'] = conductance
    poisoned = case | {field: case[field].copy()}
    poisoned[field][0, 1] = bad
    dropped = case | {'valid': case['valid'].copy()}
    dropped['valid'][0, 1] = False
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    others = nodes != 1
    for name, value in zip(result._fields, result, strict=True):
        np.testing.assert_array_equal(value[1], getattr(clean, name)[1], err_msg=name)
        if name == 'particle_temperature':
            np.testing.assert_array_equal(value[0, others], left_out.particle_temperature[0, others])
            np.testing.assert_array_equal(value[0, 1], poisoned['temperature'][0, 1])
        else:
            np.testing.assert_array_equal(value[0], getattr(left_out, name)[0], err_msg=name)
            assert np.isfinite(value).all(), name
    assert np.isfinite(result.particle_temperature[0, others]).all()


@pytest.mark.simulator
@pytest.mark.parametrize('field,bad', NON_FINITE)
@pytest.mark.parametrize('conductance', [0, (1, 2, 4)])
def test_level1_non_finite_particle_leaves_only_itself_out(field, bad, conductance):
    from neuron_sim.mpm.thermal.mpm_heat_transfer import kernel as heat

    case = _kernel_case('faces', 2) | {'conductance': conductance}
    poisoned = case | {field: case[field].copy()}
    poisoned[field][0, 1] = bad
    dropped = case | {'valid': case['valid'].copy()}
    dropped['valid'][0, 1] = False
    clean, result, left_out = heat.run(**case), heat.run(**poisoned), heat.run(**dropped)
    expected = numpy_ref.run(**poisoned)
    others = np.arange(8) != 1
    for name, value in zip(result._fields, result, strict=True):
        _bits(value[1], getattr(clean, name)[1])
        if name == 'particle_temperature':
            _bits(value[0, others], left_out.particle_temperature[0, others])
            _bits(value[0, 1:2], poisoned['temperature'][0, 1:2])
        else:
            _bits(value[0], getattr(left_out, name)[0])
        reference = getattr(expected, name)
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(reference), err_msg=name)
        finite = np.isfinite(reference)
        bound = 16 * np.finfo(np.float32).eps
        np.testing.assert_allclose(value[finite], reference[finite], rtol=bound, atol=bound, err_msg=name)
