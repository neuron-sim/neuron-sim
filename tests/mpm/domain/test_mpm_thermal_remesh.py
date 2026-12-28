"""Independent piecewise integration and thermal lineage balances.

Run prescribed thermal lineage plans at both NKI execution levels.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_thermal_remesh import static
from neuron_sim.mpm.domain.mpm_thermal_remesh import reference as remesh
from neuron_sim.mpm.domain.mpm_thermal_remesh.static import BINDING
from neuron_sim.mpm.domain.mpm_thermal_remesh import reference as numpy_ref

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1):
    def batch(row, kind=dtype):
        return np.tile(np.asarray(row, kind), (nenv, 1))

    return dict(source_id=batch([7, 2, 9, 4], int), source_material=batch([0, 0, 1, 1], int),
                source_mass=batch([2, 6, 5, 3]), source_temperature=batch([-2, 10, 2, 14]),
                target_id=batch([9, 31, 7, -1], int), target_material=batch([1, 0, 0, -1], int),
                target_mass=batch([8, 4, .5, 0]), from_id=batch([2, 7, 4, 9, 7, -1], int),
                to_id=batch([31, 7, 9, 9, 31, -1], int), fraction=batch([.5, .25, 1, 1, .5, 0]),
                knot_temperature=np.array([[0, 2, 6], [1, 5, 9]], dtype),
                specific_heat=np.array([[1, 5, 3], [4, 2, 6]], dtype),
                reference_temperature=np.array([1, 5], dtype), reference_enthalpy=np.array([2, -7], dtype))


def _specific(case, material, temperature):
    knots = case['knot_temperature'][material].astype(float)
    capacity = case['specific_heat'][material].astype(float)
    start = float(case['reference_temperature'][material])
    low, high = sorted((start, temperature))
    points = [low, *knots[(knots > low) & (knots < high)], high]
    area = sum((right - left) * np.interp((left + right) / 2, knots, capacity)
               for left, right in zip(points[:-1], points[1:], strict=True))
    return float(case['reference_enthalpy'][material]) + (area if temperature >= start else -area)


def _check(case):
    result = remesh.run(**case)
    dtype = case['source_mass'].dtype
    expected = {name: np.zeros(field.shape, float) for name, field in result._asdict().items()}
    source = case['source_mass'].astype(float)
    expected['remaining_mass'][:] = source
    for env, masses in enumerate(source):
        for slot, mass in enumerate(masses):
            material = case['source_material'][env, slot]
            specific = _specific(case, material, float(case['source_temperature'][env, slot]))
            expected['remaining_enthalpy'][env, slot] = mass * specific
            for edge, share in enumerate(case['fraction'][env]):
                if not share or case['from_id'][env, edge] != case['source_id'][env, slot]:
                    continue
                target, = np.flatnonzero(case['target_id'][env] == case['to_id'][env, edge])
                for quantity, initial in [('mass', mass), ('enthalpy', mass * specific)]:
                    amount = initial * float(share)
                    expected['transfer_' + quantity][env, edge] = amount
                    expected['remaining_' + quantity][env, slot] -= amount
                    received = 'received_mass' if quantity == 'mass' else 'target_enthalpy'
                    expected[received][env, target] += amount
                    expected['moved_' + quantity][env] += amount
        for target, mass in enumerate(expected['received_mass'][env]):
            if not mass:
                continue
            material = case['target_material'][env, target]
            low, high = -100., 100.
            for _ in range(60):
                middle = (low + high) / 2
                if mass * _specific(case, material, middle) < expected['target_enthalpy'][env, target]:
                    low = middle
                else:
                    high = middle
            expected['target_temperature'][env, target] = (low + high) / 2
    worst = 0.
    for name, reference in expected.items():
        actual = getattr(result, name)
        assert actual.dtype == dtype
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
        assert np.all(ratio <= 1), (name, ratio.max())
        worst = max(worst, ratio.max(initial=0))
    return result


def test_binding():
    assert remesh.BINDING is static.BINDING
    assert static.STAGES == () and static.BINDING.segment == 'mpm_thermal_remesh'
    assert static.BINDING.reads == tuple(inspect.signature(remesh.run).parameters)
    assert static.BINDING.writes == remesh.Result._fields


def test_partial_and_mixed_temperatures(dtype):
    case = _reference_case(dtype)
    snapshot = {name: field.copy() for name, field in case.items()}
    result = _check(case)
    assert result.target_temperature[0, 0] != (5 * 2 + 3 * 14) / 8
    assert result.transfer_enthalpy[0, 1] == -1
    assert result.remaining_enthalpy[0, 0] == -1
    for name, field in case.items():
        np.testing.assert_array_equal(field, snapshot[name])


def test_new_table_same_ids(dtype):
    case = _reference_case(dtype)
    before = _check(case)
    case['specific_heat'][1] = [2, 6, 1]
    case['reference_enthalpy'][1] = 3
    after = _check(case)
    assert after.target_temperature[0, 0] != before.target_temperature[0, 0]
    np.testing.assert_array_equal(after.target_enthalpy[:, 1:], before.target_enthalpy[:, 1:])


def test_129_environments(dtype):
    case = _reference_case(dtype, 129)
    rng = np.random.default_rng(84)
    case['source_temperature'][:] = rng.integers(-4, 18, size=(129, 4))
    case['source_mass'][:] *= np.arange(1, 130)[:, None]
    case['target_mass'][:] *= np.arange(1, 130)[:, None]
    _check(case)


def test_split_then_merge(dtype):
    case = _reference_case(dtype)
    case.update(source_id=np.array([[40]]), source_material=np.array([[1]]),
                source_temperature=np.array([[3.125]], dtype), source_mass=np.array([[8]], dtype),
                target_id=np.array([[3, 5, 1]]), target_material=np.ones((1, 3), int),
                target_mass=np.array([[2, 1, 5]], dtype), from_id=np.array([[40, 40, 40]]),
                to_id=np.array([[1, 3, 5]]), fraction=np.array([[.625, .25, .125]], dtype))
    split = _check(case)
    case.update(source_id=case['target_id'], source_material=case['target_material'],
                source_mass=split.received_mass, source_temperature=split.target_temperature,
                target_id=case['source_id'], target_material=case['source_material'], target_mass=case['source_mass'],
                from_id=case['to_id'], to_id=case['from_id'], fraction=np.ones((1, 3), dtype))
    merged = _check(case)
    assert merged.target_temperature.item() == 3.125
    np.testing.assert_array_equal(merged.moved_enthalpy, split.moved_enthalpy)


def test_reference_identity(dtype):
    case = _reference_case(dtype)
    case.update(target_id=case['source_id'], target_material=case['source_material'], target_mass=case['source_mass'],
                from_id=case['source_id'], to_id=case['source_id'], fraction=np.ones((1, 4), dtype))
    result = _check(case)
    np.testing.assert_array_equal(result.target_temperature, case['source_temperature'])
    assert not result.remaining_mass.any()


@pytest.mark.parametrize('width', [0, 4])
def test_no_transfer(dtype, width):
    case = _reference_case(dtype)
    case['fraction'].fill(0)
    case['target_mass'].fill(0)
    for name in ('target_id', 'target_material', 'target_mass'):
        case[name] = case[name][:, :width]
    result = _check(case)
    np.testing.assert_array_equal(result.remaining_mass, case['source_mass'])
    assert not result.moved_enthalpy.any() and not result.target_temperature.any()


def test_zero_mass(dtype):
    case = _reference_case(dtype)
    case['source_mass'][0, 0] = 0
    case['source_temperature'][0, 0] = np.nan
    case['target_mass'][0, 1:3] = [3, 0]
    result = remesh.run(**case)
    assert result.target_temperature[0, 2] == result.remaining_enthalpy[0, 0] == 0
    assert result.target_temperature[0, 1] == 10
    assert all(np.isfinite(field).all() for field in result)


@pytest.mark.parametrize(('field', 'slot', 'value', 'reason'), [
    ('source_id', 0, 2, 'unique'), ('target_id', 0, 31, 'unique'),
    ('from_id', 0, 82, 'unknown'), ('to_id', 1, 31, 'duplicate'),
    ('target_material', 1, 1, 'incompatible'), ('fraction', 1, .75, 'consumed'),
    ('fraction', 0, -.1, 'fraction'), ('fraction', 3, np.nan, 'fraction'),
    ('source_mass', 1, -1, 'mass'), ('target_mass', 0, 9, 'target mass'),
    ('source_temperature', 0, np.inf, 'finite'), ('specific_heat', 1, 0, 'positive'),
])
def test_reference_invalid_plan(dtype, field, slot, value, reason):
    case = _reference_case(dtype)
    case[field][0, slot] = value
    with pytest.raises(ValueError, match=reason):
        remesh.run(**case)


def _kernel_case(nenv=1):
    def batch(row, dtype=np.float32):
        return np.tile(np.array(row, dtype), (nenv, 1))

    first = 2**28
    return dict(source_id=batch([first, first + 1, 17, 5, -1], np.int64),
                source_material=batch([0, 0, 1, 1, -1], np.int32), source_mass=batch([4, 8, 2, 6, 0]),
                source_temperature=batch([-3, 8, 1, 13, np.nan]), target_id=batch([5, 29, 30, -1], np.int32),
                target_material=batch([1, 0, 0, -1], np.int32), target_mass=batch([5, 6, 1, 0]),
                from_id=batch([first + 1, 17, first, 5, first, -1], np.int32),
                to_id=batch([29, 5, 30, 5, 29, -1], np.int32), fraction=batch([.5, 1, .25, .5, .5, 0]),
                knot_temperature=np.array([[0, 2, 6], [-2, 2, 10]], np.float32),
                specific_heat=np.array([[2, 6, 3], [5, 1, 7]], np.float32),
                reference_temperature=np.array([1, 3], np.float32), reference_enthalpy=np.array([-5, 11], np.float32))


def _compare(actual, expected):
    assert actual._fields == expected._fields == BINDING.writes
    peak = 0.
    for name, got, want in zip(BINDING.writes, actual, expected, strict=True):
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        np.testing.assert_array_equal(got[want == 0], 0, err_msg=name)
        reference = want.astype(float)
        ratio = abs(got - reference) / (LIMIT * (1 + abs(reference)))
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
            if ratio[index] > peak:
                peak = ratio[index]


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_thermal_remesh import kernel as device

    simulate = _conv.Kernel.simulate_batch
    launches = 0
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def launch(kernel, *args):
        nonlocal launches
        launches += 1
        assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
        assert kernel.instructions['DMA'] == 23 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(launches)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def execute(case):
        assert device.BINDING is BINDING
        snapshot = {name: value.copy() for name, value in case.items()}
        expected = numpy_ref.run(**case)
        before = launches
        with monkeypatch.context() as guard:
            guard.delattr(numpy_ref, 'run')
            actual = device.run(**case)
        assert launches - before == (len(case['fraction']) + 127) // 128
        for name, value in case.items():
            np.testing.assert_array_equal(value, snapshot[name])
        _compare(actual, expected)
        return actual

    return execute


def test_split_merge_partial(check):
    result = check(_kernel_case())
    np.testing.assert_array_equal(result.remaining_mass, [[1, 4, 0, 3, 0]])
    np.testing.assert_array_equal(result.transfer_mass, [[4, 2, 1, 3, 2, 0]])
    assert result.target_temperature[0, 2] == -3
    assert result.target_temperature[0, 0] != (2 * 1 + 3 * 13) / 5
    assert result.moved_mass.item() == 12


@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_lineage(check, nenv):
    case = _kernel_case(nenv)
    rng = np.random.default_rng(184 + nenv)
    case['source_temperature'][:, :4] = rng.uniform(-7, 16, (nenv, 4))
    factor = np.arange(1, nenv + 1)[:, None]
    case['source_mass'] *= factor
    case['target_mass'] *= factor
    for names in (BINDING.reads[:4], BINDING.reads[4:7], BINDING.reads[7:10]):
        order = rng.random(case[names[0]].shape).argsort(axis=1)
        for name in names:
            case[name] = np.take_along_axis(case[name], order, axis=1)
    result = check(case)
    np.testing.assert_array_equal(result.moved_mass, 12 * factor[:, 0])


def test_runtime_table(check):
    case = _kernel_case()
    first = check(case)
    case['specific_heat'][0] = [7, 2, 1]
    case['knot_temperature'][0] = [-4, 0, 4]
    case['reference_temperature'][0] = 7
    case['reference_enthalpy'][0] = 2**29
    second = check(case)
    assert first.target_temperature[0, 1] != second.target_temperature[0, 1]
    assert first.target_enthalpy[0, 0] == second.target_enthalpy[0, 0]


def test_material_switch(check):
    case = _kernel_case(7)
    for name in ('source_material', 'target_material'):
        case[name][1::2, :-1] ^= 1
    result = check(case)
    assert result.target_temperature[0, 0] != result.target_temperature[1, 0]


def test_zero_mass_donor(check):
    case = _kernel_case()
    case['source_mass'][0, 0] = 0
    case['source_temperature'][0, 0] = np.nan
    case['target_mass'][0, 1:3] = [4, 0]
    result = check(case)
    np.testing.assert_array_equal(result.target_temperature[:, 1:], [[8, 0, 0]])


def test_subnormal_received_mass(check):
    """Two donors of 2**-140 and 2**-139 kg merge into a target of subnormal mass. The kernel divides its heat by
    the mass with a rescaled division (prim_recip.emit_div), finite where a reciprocal of the mass would overflow;
    a guard of that, probed 2026-12-28 with the MPM subnormal-node-mass rule (nothing to fix here)."""
    case = _kernel_case()
    case['source_mass'][0, :2] *= np.float32(2.**-140)
    case['target_mass'][0, 1:3] = [np.float32(case['source_mass'][0, 1] * .5 + case['source_mass'][0, 0] * .5),
                                   np.float32(case['source_mass'][0, 0] * .25)]
    result = check(case)
    assert 0 < result.received_mass[0, 1] <= np.finfo(np.float32).tiny
    assert np.isfinite(result.target_temperature).all()


@pytest.mark.parametrize('empty', [False, True])
def test_no_edges(check, empty):
    case = _kernel_case()
    case['fraction'].fill(0)
    case['target_mass'].fill(0)
    if empty:
        for name in BINDING.reads[4:10]:
            case[name] = case[name][:, :0]
    result = check(case)
    np.testing.assert_array_equal(result.remaining_mass, case['source_mass'])
    assert not result.target_temperature.any()


def test_continuous_remesh(check):
    case = _kernel_case()
    first = check(case)
    case.update(source_id=case['target_id'], source_material=case['target_material'], source_mass=first.received_mass,
                source_temperature=first.target_temperature, target_id=np.array([[33, 1]]),
                target_material=np.array([[0, 1]]), target_mass=np.array([[7, 5]], np.float32),
                from_id=np.array([[30, 5, 29]]), to_id=np.array([[33, 1, 33]]), fraction=np.ones((1, 3), np.float32))
    second = check(case)
    np.testing.assert_array_equal(second.moved_mass, first.moved_mass)
    assert not second.remaining_mass.any()
    assert second.target_temperature[0, 1] == first.target_temperature[0, 0]


def test_kernel_identity(check):
    case = _kernel_case()
    case.update(target_id=case['source_id'], target_material=case['source_material'], target_mass=case['source_mass'],
                from_id=case['source_id'], to_id=case['source_id'], fraction=np.array([[1, 1, 1, 1, 0]], np.float32))
    result = check(case)
    np.testing.assert_array_equal(result.target_temperature[:, :4], case['source_temperature'][:, :4])
    assert not result.remaining_mass.any()


@pytest.mark.simulator
@pytest.mark.parametrize(('field', 'slot', 'value', 'reason'), [
    ('fraction', 2, .75, 'consumed'), ('target_mass', 1, 7, 'target mass'),
    ('from_id', 0, 25, 'unknown'), ('to_id', 2, 29, 'duplicate'), ('target_material', 0, 0, 'incompatible')])
def test_kernel_invalid_plan(field, slot, value, reason):
    from neuron_sim.mpm.domain.mpm_thermal_remesh import kernel as device

    case = _kernel_case()
    case[field][0, slot] = value
    for run in (numpy_ref.run, device.run):
        with pytest.raises(ValueError, match=reason):
            run(**case)
