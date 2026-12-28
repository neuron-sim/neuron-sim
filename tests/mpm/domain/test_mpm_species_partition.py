"""Closed-form and scalar checks for MPM interphase species exchange.

Run the same exchange and balance checks on NKI and lowered trn2 programs.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_species_partition import reference as partition
from neuron_sim.mpm.domain.mpm_species_partition import reference

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, mass, fraction, material, nodes):
    mass = np.array([mass], dtype)
    index = np.array(nodes, np.int32)[None, :, None]
    return dict(mass=mass, fraction=np.array([fraction], dtype), material=np.array([material]),
                valid=np.ones(mass.shape, bool), node_index=index, weight=np.ones(index.shape, dtype),
                neighbor_valid=np.ones(index.shape, bool), grid_shape=(1, 1, max(nodes) + 1),
                partition_ratio=1, transfer_coefficient=1, dt=1)


@pytest.mark.parametrize('ratio,initial,flux', [
    (2, [.5, .25], .1875), (.5, [.5, .75], -.125), (2, [.25, .5], 0),
    (2, [.75, 1], 0), (.5, [1, .75], 0), (2, [.5, .5], .125),
])
def test_reference_single_node(dtype, ratio, initial, flux):
    case = _case(dtype, [2, 4], initial, [0, 1], [0, 0])
    case.update(partition_ratio=ratio, transfer_coefficient=.5, dt=.5)
    result = partition.run(**case)
    expected = [initial[0] - flux / 2, initial[1] + flux / 4]
    np.testing.assert_array_equal(result.grid_mass, [[[2, 4]]])
    np.testing.assert_array_equal(result.grid_species, [[[2 * initial[0], 4 * initial[1]]]])
    np.testing.assert_array_equal(result.grid_fraction, [[initial]])
    np.testing.assert_array_equal(result.interface, [[True]])
    np.testing.assert_array_equal(result.flux, [[flux]])
    np.testing.assert_array_equal(result.grid_change, [[[-flux, flux]]])
    np.testing.assert_array_equal(result.grid_species_new, [[[2 * expected[0], 4 * expected[1]]]])
    np.testing.assert_array_equal(result.particle_fraction, [expected])


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('donor_limit', [False, True])
def test_shared_budget(dtype, reverse, donor_limit):
    phases = [1, 0, 1] if donor_limit else [0, 1, 0]
    if reverse:
        phases = [1 - phase for phase in phases]
    initial = [0, 1, .5] if donor_limit else [1, 0, .5]
    case = _case(dtype, [2, .75, 2], initial, phases, [0, 1, 2])
    result = partition.run(**case)
    expected = [.25, 0, .625] if donor_limit else [.75, 1, .375]
    np.testing.assert_array_equal(result.particle_fraction, [expected])
    np.testing.assert_array_equal(np.sort(abs(result.flux[result.interface])), [.25, .5])
    assert result.flux.sum() == (-.75 if reverse else .75)
    assert result.grid_change.sum() == 0


def test_no_relay(dtype):
    case = _case(dtype, [4, 1, 4], [1, .25, 0], [1, 0, 1], [0, 1, 2])
    case['dt'] = 8
    result = partition.run(**case)
    np.testing.assert_array_equal(result.particle_fraction, [[.8125, .75, .0625]])
    np.testing.assert_array_equal(np.sort(result.flux[result.interface]), [-.75, .25])


@pytest.mark.parametrize('disabled', ['dt', 'transfer_coefficient', 'empty_phase', 'empty_slots'])
def test_no_response(dtype, disabled):
    case = _case(dtype, [1, 2, 0, 1, 1], [.75, .25, .5, -2, -.0], [0, 1, 7, -1, 3], [0] * 5)
    case['valid'][0, 3] = False
    case['neighbor_valid'][0, 4] = False
    case['node_index'][0, 2:] = -1
    if disabled == 'empty_phase':
        case['material'][0, 1] = 0
    elif disabled == 'empty_slots':
        for name in ('node_index', 'weight', 'neighbor_valid'):
            case[name] = case[name][..., :0]
    else:
        case[disabled] = 0
    result = partition.run(**case)
    assert result.grid_mass.sum() == (0 if disabled == 'empty_slots' else 3)
    assert result.interface.item() == (disabled in ('dt', 'transfer_coefficient'))
    assert not result.flux.any() and not result.grid_change.any()
    assert result.particle_fraction.tobytes() == case['fraction'].tobytes()
    np.testing.assert_array_equal(result.grid_species_new, result.grid_species)


def _scalar(case, env, pairs):
    mass = case['mass'][env].astype(float)
    fraction = case['fraction'][env].astype(float)
    count = np.prod(case['grid_shape'])
    deposits = np.zeros((count, 2, len(mass)))
    for particle, phase in enumerate(case['material'][env]):
        if not case['valid'][env, particle] or mass[particle] <= 0:
            continue
        for slot, value in enumerate(case['weight'][env, particle]):
            if case['neighbor_valid'][env, particle, slot] and value > 0:
                node = case['node_index'][env, particle, slot]
                deposits[node, phase, particle] += float(value)
        total = deposits[:, :, particle].sum()
        if total:
            deposits[:, :, particle] *= mass[particle] / total
    stock = deposits * fraction
    space = deposits * (1 - fraction)
    capacity = deposits.sum(axis=2)
    species = stock.sum(axis=2)
    concentration = species / np.where(capacity > 0, capacity, 1)
    interface = np.zeros(len(pairs), bool)
    flux = np.zeros(len(pairs))
    requests = []
    ratio, coefficient, dt = (float(case[key][env]) for key in ('partition_ratio', 'transfer_coefficient', 'dt'))
    for edge, (first, second) in enumerate(pairs):
        left, right = (first, 0), (second, 1)
        if not capacity[left] or not capacity[right]:
            continue
        interface[edge] = True
        demand = (ratio * concentration[left] - concentration[right]) * coefficient * dt
        if demand:
            donor, receiver = (left, right) if demand > 0 else (right, left)
            requests.append((edge, donor, receiver, abs(demand)))
    change = np.zeros_like(species)
    for edge, donor, receiver, demand in requests:
        outgoing = sum(item[3] for item in requests if item[1] == donor)
        incoming = sum(item[3] for item in requests if item[2] == receiver)
        amount = min(demand, species[donor] * demand / outgoing, space[receiver].sum() * demand / incoming)
        flux[edge] = amount if donor[1] == 0 else -amount
        change[donor] -= amount
        change[receiver] += amount
    updated = fraction.copy()
    for index in np.ndindex(change.shape):
        if change[index]:
            source = stock[index] if change[index] < 0 else space[index]
            for particle in np.flatnonzero(source):
                updated[particle] += change[index] * source[particle] / source.sum() / mass[particle]
    return capacity, species, concentration, interface, flux, change, species + change, updated


def _reference_check(case):
    coords = np.array(list(np.ndindex(case['grid_shape'])))
    adjacent = np.abs(coords[:, None] - coords).sum(axis=-1) <= 1
    pairs = partition.interface_nodes(case['grid_shape']).T
    np.testing.assert_array_equal(sorted(map(tuple, pairs)), np.argwhere(adjacent))
    rows = [_scalar(case, env, pairs) for env in range(len(case['mass']))]
    reference = tuple(map(np.stack, zip(*rows, strict=True)))
    result = partition.run(**case)
    dtype = case['mass'].dtype
    limit = 16 * np.finfo(dtype).eps
    ratios = []
    for actual, expected in zip(result, reference, strict=True):
        assert actual.shape == expected.shape
        if expected.dtype == bool:
            np.testing.assert_array_equal(actual, expected, strict=True)
        else:
            assert actual.dtype == dtype
            ratios.append(np.max(abs(actual.astype(float) - expected) / (1 + abs(expected))) / limit)
    assert not result.flux[~result.interface].any()
    assert np.all((result.grid_species_new >= 0) & (result.grid_species_new <= result.grid_mass))
    assert np.all((result.particle_fraction >= 0) & (result.particle_fraction <= 1))
    mass = case['mass'].astype(float)
    original = mass * case['fraction']
    final = mass * result.particle_fraction
    for before, after in ((original.sum(axis=1), final.sum(axis=1)),
                          (reference[1].sum(axis=(1, 2)), result.grid_species_new.sum(axis=(1, 2), dtype=float))):
        ratios.append(np.max(abs(after - before) / (1 + 2 * before)) / limit)
    for phase, sign in enumerate((-1, 1)):
        mask = case['material'] == phase
        balance = ((final - original) * mask).sum(axis=1) - sign * result.flux.sum(axis=1, dtype=float)
        scale = ((original + mass * reference[-1]) * mask).sum(axis=1) + abs(reference[4]).sum(axis=1)
        ratios.append(np.max(abs(balance) / (1 + scale)) / limit)
    assert np.all(np.array(ratios) <= 1)
    return result


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_scalar_scatter_and_reset(dtype, batch):
    rng = np.random.default_rng(44)
    fields = batch, 13
    slots = *fields, 4
    case = dict(mass=rng.uniform(.25, 2, fields).astype(dtype), fraction=rng.uniform(.1, .9, fields).astype(dtype),
                material=rng.integers(2, size=fields), valid=np.ones(fields, bool),
                node_index=rng.integers(12, size=slots), weight=rng.uniform(.1, 1, slots).astype(dtype),
                neighbor_valid=np.ones(slots, bool), grid_shape=(2, 3, 2),
                partition_ratio=rng.uniform(.4, 2, batch).astype(dtype),
                transfer_coefficient=rng.uniform(.2, 1, batch).astype(dtype),
                dt=rng.uniform(.05, 1, batch).astype(dtype))
    initial = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    first = _reference_check(case)
    for key, value in initial.items():
        np.testing.assert_array_equal(case[key], value)
    case['fraction'] = first.particle_fraction.copy()
    case['node_index'] = (case['node_index'] + 3) % 12
    case['valid'][:, 1] = False
    case['node_index'][:, 1] = -7
    case['weight'][:, 2, :2] = [-1, 0]
    case['neighbor_valid'][:, 3, :] = False
    second = _reference_check(case)
    np.testing.assert_array_equal(second.particle_fraction[:, [1, 3]], case['fraction'][:, [1, 3]])
    case['fraction'] = second.particle_fraction.copy()
    continued = partition.run(**case)
    reset = np.arange(batch) % 3 == 0
    for key, value in initial.items():
        case[key][reset] = value[reset]
    third = _reference_check(case)
    for actual, fresh, other in zip(third, first, continued, strict=True):
        np.testing.assert_array_equal(actual[reset], fresh[reset])
        np.testing.assert_array_equal(actual[~reset], other[~reset])


def test_strong_exchange_bounds(dtype):
    rng = np.random.default_rng(123)
    fields = 129, 24
    slots = *fields, 5
    case = dict(mass=rng.random(fields).astype(dtype), fraction=rng.random(fields).astype(dtype),
                material=rng.integers(2, size=fields), valid=np.ones(fields, bool),
                node_index=rng.integers(12, size=slots), weight=rng.random(slots).astype(dtype),
                neighbor_valid=np.ones(slots, bool), grid_shape=(2, 3, 2),
                partition_ratio=np.ones(129, dtype), transfer_coefficient=np.full(129, 100, dtype),
                dt=np.ones(129, dtype))
    _reference_check(case)


@pytest.mark.parametrize('name,value,error', [
    ('partition_ratio', 0, ValueError), ('partition_ratio', np.inf, ValueError),
    ('transfer_coefficient', -1, ValueError), ('dt', np.nan, ValueError),
    ('material', 2, IndexError), ('node_index', -1, IndexError), ('fraction', 1.1, ValueError),
])
def test_bad_inputs(name, value, error):
    case = _case(np.float64, [1, 1], [1, 0], [0, 1], [0, 0])
    if isinstance(case[name], np.ndarray):
        case[name].flat[0] = value
    else:
        case[name] = value
    with pytest.raises(error):
        partition.run(**case)


def _line(fraction, material, mass=(2, .75, 2), ratio=1., dt=2.):
    return dict(mass=np.array([mass], np.float32), fraction=np.array([fraction], np.float32),
                material=np.array([material], np.int32), valid=np.ones((1, 3), bool),
                node_index=np.arange(3, dtype=np.int32).reshape(1, 3, 1), weight=np.ones((1, 3, 1), np.float32),
                neighbor_valid=np.ones((1, 3, 1), bool), grid_shape=(1, 1, 3), partition_ratio=ratio,
                transfer_coefficient=1., dt=dt)


def _mixed(batch):
    rng = np.random.default_rng(144)
    particles, slots = (batch, 11), (batch, 11, 4)
    case = dict(mass=rng.uniform(.2, 2, particles).astype(np.float32),
                fraction=rng.uniform(.05, .95, particles).astype(np.float32),
                material=rng.integers(2, size=particles), valid=rng.random(particles) > .1,
                node_index=rng.integers(8, size=slots), weight=rng.uniform(-.1, 1, slots).astype(np.float32),
                neighbor_valid=rng.random(slots) > .15, grid_shape=(2, 2, 2),
                partition_ratio=rng.uniform(.4, 2, batch).astype(np.float32),
                transfer_coefficient=rng.uniform(.1, 1, batch).astype(np.float32),
                dt=rng.uniform(.1, 1, batch).astype(np.float32))
    case['mass'][:, 0] = 0
    case['valid'][:, 1] = False
    case['neighbor_valid'][:, 2] = False
    case['node_index'][:, :3] = -1
    case['material'][:, :3] = 7
    case['fraction'][:, :3] = [-0., -2., 3.]
    case['dt'][0] = 0
    return case


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.mpm.domain.mpm_species_partition import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    programs = {}

    def run(case):
        model, data = device.prepare(**case)
        if model not in programs:
            programs[model] = device.build(model)
        program = programs[model]
        batches = []
        for args in program.batches(data):
            if request.param == 'nki':
                result = program.simulate_batch(*args)
            else:
                from tests.support.compiled import compile_trn2

                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, result = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert len(result) == 8
            assert result[3].dtype == np.int32 and np.isin(result[3], (0, 1)).all()
            batches.append(result)
        assert len(batches) == (data.nenv + 127) // 128
        outputs = []
        for name, chunks in zip(program.writes, zip(*batches, strict=True), strict=True):
            field = getattr(data, name)
            physical = np.concatenate(chunks).reshape(-1, *field.shape[1:])
            if len(physical) > data.nenv:
                tail = physical[data.nenv:]
                np.testing.assert_array_equal(tail, np.broadcast_to(physical[0], tail.shape))
            outputs.append(physical[:data.nenv].astype(field.dtype, copy=False))
        return device.SpeciesPartition(*outputs)

    return run


def _kernel_check(case, actual, expected):
    errors = {}
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'interface':
            np.testing.assert_array_equal(value, target)
        else:
            ratio = abs(value.astype(float) - target) / (BOUND * (1 + abs(target.astype(float))))
            errors[name] = ratio.max(initial=0.)
            assert errors[name] <= 1., (name, errors[name])
    unchanged = expected.particle_fraction == case['fraction']
    assert actual.particle_fraction[unchanged].tobytes() == case['fraction'][unchanged].tobytes()
    assert not actual.flux[~actual.interface].any()
    if not expected.flux.any():
        assert not actual.flux.any() and not actual.grid_change.any()
        np.testing.assert_array_equal(actual.grid_species, actual.grid_species_new)
    assert np.all((actual.grid_species_new >= 0) & (actual.grid_species_new <= actual.grid_mass))
    left, right = reference.interface_nodes(case['grid_shape'])
    balance = np.zeros_like(actual.grid_mass, dtype=float)
    magnitude = np.zeros_like(balance)
    env = np.arange(len(balance))[:, None]
    for phase, nodes, sign in ((0, left, -1), (1, right, 1)):
        np.add.at(balance, (env, nodes, phase), sign * actual.flux)
        np.add.at(magnitude, (env, nodes, phase), abs(expected.flux))
    throughput = np.zeros_like(balance)
    np.add.at(throughput, (env, left, 0), abs(actual.flux))
    np.add.at(throughput, (env, right, 1), abs(actual.flux))
    assert np.all((throughput - balance) / 2 <= actual.grid_species + BOUND * (1 + magnitude))
    assert np.all((throughput + balance) / 2 <= actual.grid_mass - actual.grid_species + BOUND * (1 + magnitude))
    assert np.all(abs(balance - actual.grid_change) <= BOUND * (1 + magnitude))
    assert np.all(abs(actual.grid_species.astype(float) + balance - actual.grid_species_new)
                  <= BOUND * (1 + expected.grid_species + magnitude))
    supported = case['valid'] & (case['mass'] > 0) & (case['neighbor_valid'] & (case['weight'] > 0)).any(axis=2)
    mass = np.where(supported, case['mass'], 0.).astype(float)
    assert np.all((actual.particle_fraction[supported] >= 0) & (actual.particle_fraction[supported] <= 1))
    for fraction, species in ((case['fraction'], actual.grid_species),
                              (actual.particle_fraction, actual.grid_species_new)):
        total = (mass * fraction).sum(axis=1)
        assert np.all(abs(total - species.sum(axis=(1, 2), dtype=float)) <= BOUND * (1 + total))
    delta = mass * (actual.particle_fraction.astype(float) - case['fraction'])
    for phase in range(2):
        change = np.where(case['material'] == phase, delta, 0.).sum(axis=1)
        assert np.all(abs(change - balance[:, :, phase].sum(axis=1)) <= BOUND * (1 + abs(expected.flux).sum(axis=1)))


@pytest.mark.parametrize('case', [
    _line([.5, .25, .75], [0, 0, 0]),
    _line([.25, .5, .25], [0, 1, 0], ratio=2.),
    _line([0, 1, .5], [1, 0, 1]),
    _line([1, 0, .5], [0, 1, 0]),
    _line([1, 1, .75], [0, 1, 0], ratio=2.),
    _line([0, 1, .5], [0, 1, 0]),
    _line([1, .25, 0], [1, 0, 1], mass=(4, 1, 4), dt=8.),
], ids=['single', 'equilibrium', 'shared_donor', 'shared_receiver', 'saturated', 'reverse', 'no_relay'])
def test_exchange(launch, case):
    _kernel_check(case, launch(case), reference.run(**case))


@pytest.mark.parametrize('slots', [0, 2])
def test_kernel_single_node(launch, slots):
    case = _line([.75, .25, .5], [0, 1, 0], dt=.125)
    case['grid_shape'] = (1, 1, 1)
    case['node_index'] = np.zeros((1, 3, slots), np.int32)
    case['weight'] = np.broadcast_to(np.array([1, 3], np.float32)[:slots], (1, 3, slots))
    case['neighbor_valid'] = np.ones((1, 3, slots), bool)
    _kernel_check(case, launch(case), reference.run(**case))


@pytest.mark.parametrize('batch', [7, 129])
def test_continuation(launch, batch):
    case = _mixed(batch)
    first = launch(case)
    expected = reference.run(**case)
    _kernel_check(case, first, expected)
    case['material'][:, 3:] ^= 1
    case['valid'][:, 4] ^= True
    case['node_index'][:, 3:] = (case['node_index'][:, 3:] + 1) % 8
    case['partition_ratio'] = case['partition_ratio'][::-1]
    case['mass'][:, 6] *= .25
    case['fraction'] = expected.particle_fraction
    second = reference.run(**case)
    case['fraction'] = first.particle_fraction
    _kernel_check(case, launch(case), second)


@pytest.mark.simulator
def test_missing_limiter(launch, monkeypatch):
    from neuron_sim.mpm.domain.mpm_species_partition import kernel as device

    def unlimited(cx, request, stock, room, edges):
        return cx.binary('fill', request, 1.)

    monkeypatch.setattr(device, '_limit', unlimited)
    case = _line([0, 1, .5], [1, 0, 1])
    actual = launch(case)
    with pytest.raises(AssertionError, match='flux'):
        _kernel_check(case, actual, reference.run(**case))


SUBNORMAL = {'mass': _line([1, .5, 0], [0, 1, 0], mass=(2, 2.**-130, 2)),
             'stock': _line([2.**-135, 1, 2.**-135], [0, 1, 0])}


def test_reference_subnormal_node_mass():
    """A node phase of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    fraction 0 and no interface, so its light particle keeps its fraction; a stock that small (phase 0 at nodes 0
    and 2, which gain) has no loss ratio. The kernel multiplied by reciprocals that overflow (inf and NaN);
    test_subnormal_node_mass checks the device (2026-12-28)."""
    tiny = np.finfo(np.float32).tiny
    result = reference.run(**SUBNORMAL['mass'])
    assert 0 < result.grid_mass[0, 1, 1] <= tiny
    np.testing.assert_array_equal(result.grid_fraction[0, 1, 1], 0)
    assert not result.interface.any() and not result.flux.any()
    np.testing.assert_array_equal(result.particle_fraction, SUBNORMAL['mass']['fraction'])
    result = reference.run(**SUBNORMAL['stock'])
    assert 0 < result.grid_species[0, 0, 0] <= tiny
    assert (result.particle_fraction[0, ::2] > .1).all()
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.parametrize('name', SUBNORMAL)
def test_subnormal_node_mass(launch, name):
    case = SUBNORMAL[name]
    _kernel_check(case, launch(case), reference.run(**case))
