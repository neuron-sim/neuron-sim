"""Dense particle and directed flux matrices for conservative species transport.

Compare both NKI execution paths with the reference and closed-form limiter cases.
"""

from math import prod
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from neuron_sim.mpm.domain.mpm_species_transport import reference as mpm_species_transport
from neuron_sim.mpm.domain.mpm_species_transport import reference as numpy_ref

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, mass, fraction, nodes, shape):
    mass = np.array([mass], dtype=dtype)
    indices = np.array(nodes, dtype=np.int32)[None, :, None]
    return dict(mass=mass, fraction=np.array([fraction], dtype=dtype), material=np.zeros(mass.shape, np.int32),
                valid=np.ones(mass.shape, bool), node_index=indices, weight=np.ones(indices.shape, dtype),
                neighbor_valid=np.ones(indices.shape, bool), grid_shape=shape, diffusivity=1, dt=1)


def _dense(case):
    shape = case['grid_shape']
    size = 2 * prod(shape)
    coords = np.array(list(np.ndindex(*shape, 2)))
    distance = np.abs(coords[:, None, :3] - coords[None, :, :3]).sum(axis=-1)
    adjacent = distance <= 1 if case['exchange'] else (distance == 1) & (coords[:, None, 3] == coords[None, :, 3])
    results = []
    for env, mass in enumerate(case['mass'].astype(float)):
        fraction = case['fraction'][env].astype(float)
        matrix = np.zeros((size, mass.size))
        for particle, phase in enumerate(case['material'][env]):
            if not case['valid'][env, particle] or mass[particle] <= 0:
                continue
            for slot, weight in enumerate(case['weight'][env, particle]):
                if case['neighbor_valid'][env, particle, slot] and weight > 0:
                    node = case['node_index'][env, particle, slot]
                    matrix[2 * node + phase, particle] += weight
        totals = matrix.sum(axis=0)
        matrix /= np.where(totals > 0, totals, 1)
        deposits = matrix * mass
        stock = deposits * fraction
        space = deposits * (1 - fraction)
        capacity = deposits.sum(axis=1)
        species = stock.sum(axis=1)
        concentration = species / np.where(capacity > 0, capacity, 1)
        graph = adjacent & np.outer(capacity > 0, capacity > 0)
        request = np.maximum(np.subtract.outer(concentration, concentration), 0) * graph
        request *= float(case['dt'][env]) * case['diffusivity']
        outgoing = request.sum(axis=1)
        incoming = request.sum(axis=0)
        supply = species / np.where(outgoing > 0, outgoing, 1)
        room = space.sum(axis=1) / np.where(incoming > 0, incoming, 1)
        flux = request * np.minimum(1, np.minimum.outer(supply, room))
        change = (flux.T - flux).sum(axis=1)
        allocation = np.where(change[:, None] < 0, stock, space)
        total = allocation.sum(axis=1, keepdims=True)
        allocation /= np.where(total > 0, total, 1)
        updated = fraction + (allocation.T @ change) / np.where(mass > 0, mass, 1)
        fields = (capacity, species, concentration, change, species + change)
        results.append((*[field.reshape(-1, 2) for field in fields], updated))
    return tuple(map(np.stack, zip(*results, strict=True)))


def _check(case):
    expected = _dense(case)
    actual = mpm_species_transport.run(**case)
    dtype = case['mass'].dtype
    limit = 16 * np.finfo(dtype).eps
    ratios = []
    for field, reference in zip(actual, expected, strict=True):
        assert field.dtype == dtype and field.shape == reference.shape
        ratios.append(np.max(np.abs(field.astype(float) - reference) / (1 + np.abs(reference))) / limit)
    assert np.all((actual.particle_fraction >= 0) & (actual.particle_fraction <= 1))
    mass = case['mass'].astype(float)
    original = (mass * case['fraction']).sum(axis=1)
    final = (mass * actual.particle_fraction).sum(axis=1)
    scattered = expected[1].sum(axis=(1, 2))
    remaining = actual.grid_species_new.sum(axis=(1, 2), dtype=float)
    for before, after in ((original, final), (scattered, remaining)):
        ratios.append(np.max(np.abs(after - before) / (1 + 2 * before)) / limit)
    assert np.max(ratios) <= 1
    return actual


@pytest.mark.parametrize('exchange', [False, True])
@pytest.mark.parametrize('batch', [1, 7, 129])
def test_dense_shared_nodes(dtype, batch, exchange):
    rng = np.random.default_rng(33)
    fields = (batch, 17)
    slots = (*fields, 5)
    case = dict(mass=rng.uniform(.25, 4, fields).astype(dtype), fraction=rng.uniform(.05, .95, fields).astype(dtype),
                material=rng.integers(2, size=fields), valid=rng.random(fields) > .1,
                node_index=rng.integers(12, size=slots), weight=rng.uniform(-.1, 1, slots).astype(dtype),
                neighbor_valid=rng.random(slots) > .2, grid_shape=(2, 3, 2), diffusivity=.5,
                dt=rng.uniform(.01, 2, batch).astype(dtype), exchange=exchange)
    original = case['fraction'].copy()
    _check(case)
    np.testing.assert_array_equal(case['fraction'], original)


def test_donor_budget(dtype):
    case = _case(dtype, [2, 1, 2], [0, .5, 0], [0, 1, 2], (1, 1, 3))
    case['dt'] = 8
    result = mpm_species_transport.run(**case)
    np.testing.assert_array_equal(result.grid_change[..., 0], [[.25, -.5, .25]])
    np.testing.assert_array_equal(result.grid_species_new[..., 0], [[.25, 0, .25]])
    np.testing.assert_array_equal(result.particle_fraction, [[.125, 0, .125]])


def test_receiver_budget(dtype):
    case = _case(dtype, [2, 1, 2], [1, .5, 1], [0, 1, 2], (3, 1, 1))
    result = mpm_species_transport.run(**case)
    np.testing.assert_array_equal(result.particle_fraction, [[.875, 1, .875]])


def test_shared_node_return_once(dtype):
    case = _case(dtype, [1, 3, 2, 2], [1, 0, 0, 1], [0, 0, 1, 1], (1, 2, 1))
    result = mpm_species_transport.run(**case)
    np.testing.assert_array_equal(result.grid_change[..., 0], [[.25, -.25]])
    np.testing.assert_array_equal(result.particle_fraction, np.array([[1, 1 / 12, 0, .875]], dtype))


def test_zero_step_duplicate_slots(dtype):
    case = _case(dtype, [1, 3], [1, 0], [0, 1], (1, 1, 2))
    case.update(dt=0, node_index=np.array([[[0, 0, 1], [1, 1, 0]]]),
                weight=np.array([[[1, 1, 2], [1, 2, 1]]], dtype), neighbor_valid=np.ones((1, 2, 3), bool))
    result = mpm_species_transport.run(**case)
    np.testing.assert_array_equal(result.grid_mass[..., 0], [[1.25, 2.75]])
    np.testing.assert_array_equal(result.grid_species[..., 0], [[.5, .5]])
    np.testing.assert_array_equal(result.grid_change, 0)
    np.testing.assert_array_equal(result.particle_fraction, case['fraction'])


@pytest.mark.parametrize(('field', 'value', 'error'), [('node_index', 2, IndexError), ('material', -1, IndexError),
                                                      ('fraction', 1.5, ValueError), ('fraction', np.nan, ValueError)])
def test_invalid_active_data(field, value, error):
    case = _case(np.float64, [1], [.5], [0], (1, 1, 2))
    case[field][:] = value
    with pytest.raises(error):
        mpm_species_transport.run(**case)


@pytest.mark.parametrize('second', [0, 1])
def test_material_switch(dtype, second):
    case = _case(dtype, [1, 2], [1, 0], [0, second], (1, 1, 2))
    case['material'][0, 1] = 1
    case['dt'] = .25
    np.testing.assert_array_equal(mpm_species_transport.run(**case).particle_fraction, case['fraction'])
    result = mpm_species_transport.run(**case, exchange=True)
    np.testing.assert_array_equal(result.particle_fraction, [[.75, .125]])


def test_masked_slots_and_empty_gap(dtype):
    case = _case(dtype, [1, 2, 0, 3, 4], [1, 0, .75, np.nan, .25], [0, 2, 99, -1, 99], (1, 1, 3))
    case['valid'][0, 3] = False
    case['neighbor_valid'][0, 4] = False
    case['weight'][0, 0] = .125
    case['material'][0, 2:] = -1
    with np.errstate(all='raise'):
        result = mpm_species_transport.run(**case)
    np.testing.assert_array_equal(result.grid_mass[..., 0], [[1, 0, 2]])
    np.testing.assert_array_equal(result.grid_fraction[..., 0], [[1, 0, 0]])
    np.testing.assert_array_equal(result.particle_fraction, case['fraction'])


def test_empty_grid(dtype):
    case = _case(dtype, [2], [.5], [-1], (0, 2, 1))
    case['neighbor_valid'][:] = False
    result = mpm_species_transport.run(**case, exchange=True)
    assert result.grid_mass.shape == (1, 0, 2)
    np.testing.assert_array_equal(result.particle_fraction, case['fraction'])


def test_cross_cells(dtype):
    case = _case(dtype, [1, 2, 3], [.875, .25, .5], [0, 1, 2], (7, 3, 3))
    case.update(exchange=True, dt=np.array([.015625], dtype))
    case['material'][0, 1] = 1
    position = np.array([[[.25, 1, 1], [2.5, 1, 1], [5.75, 1, 1]]], dtype)
    velocity = np.array([[[1, 0, 0], [.25, 0, 0], [-1, 0, 0]]], dtype)
    for _ in range(5):
        stencil = mpm_quadratic_transfer.run(position, case['mass'], velocity, case['valid'],
                                             (0, 0, 0), 1, case['grid_shape'], 1)
        case.update(node_index=stencil.node_index, weight=stencil.weight, neighbor_valid=stencil.neighbor_valid)
        case['fraction'] = _check(case).particle_fraction
        position += velocity


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_species_transport import kernel as transport
    from tests.support.kernel_contract_checks import simulator_only

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')

    def execute(case, frame=0):
        expected = numpy_ref.run(**case)
        if request.param == 'nki':
            with simulator_only():
                actual = transport.run(**case)
        else:
            from tests.support.compiled import compile_trn2, instruction_counts

            model, data = transport.prepare(**case)
            kernel = transport.build(model)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            batches = []
            for batch, args in enumerate(kernel.batches(data)):
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                stats = instruction_counts(folder)
                assert stats['TENSOR_REDUCE'] > 0
                batches.append(outputs)
            assert len(batches) == (data.nenv + 127) // 128
            fields = []
            for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
                physical = np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])
                tail = physical[data.nenv:]
                np.testing.assert_array_equal(tail, np.broadcast_to(physical[0], tail.shape))
                fields.append(physical[:data.nenv, :getattr(expected, name).shape[1]])
            actual = transport.SpeciesTransport(*fields)
        worst = 0.
        for name, result, reference in zip(expected._fields, actual, expected, strict=True):
            assert result.dtype == reference.dtype == np.float32 and result.shape == reference.shape
            np.testing.assert_array_equal(np.isnan(result), np.isnan(reference))
            finite = np.isfinite(reference)
            np.testing.assert_array_equal(result[~finite], reference[~finite])
            error = np.abs(result[finite].astype(float) - reference[finite])
            ratio = error / (LIMIT * (1 + np.abs(reference[finite].astype(float))))
            assert ratio.max(initial=0) <= 1, (name, ratio.max())
            worst = max(worst, ratio.max(initial=0))
        empty = expected.grid_mass == 0
        for grid in actual[:5]:
            np.testing.assert_array_equal(grid[empty], 0.)
        unchanged = expected.particle_fraction == case['fraction']
        np.testing.assert_array_equal(actual.particle_fraction[unchanged].view(np.uint32),
                                      case['fraction'][unchanged].view(np.uint32))
        mass = np.where(case['valid'] & (case['mass'] > 0), case['mass'], 0.).astype(float)
        before = (mass * np.nan_to_num(case['fraction'])).sum(axis=1)
        after = (mass * np.nan_to_num(actual.particle_fraction)).sum(axis=1)
        initial = expected.grid_species.sum(axis=(1, 2), dtype=float)
        final = actual.grid_species_new.sum(axis=(1, 2), dtype=float)
        for start, end in ((before, after), (initial, final)):
            ratio = np.abs(start - end) / (LIMIT * (1 + 2 * start))
            assert ratio.max() <= 1
            worst = max(worst, ratio.max())
        return actual

    return execute


def line(fractions, nodes=(0, 1, 2)):
    mass = np.array([[2, 1, 2]], np.float32)
    index = np.array(nodes, np.int32)[None, :, None]
    return dict(mass=mass, fraction=np.array([fractions], np.float32), material=np.zeros_like(mass, np.int32),
                valid=np.ones_like(mass, bool), node_index=index, weight=np.ones_like(index, np.float32),
                neighbor_valid=np.ones_like(index, bool), grid_shape=(1, 1, 3), diffusivity=2., dt=4.)


@pytest.mark.parametrize('donors', [1, 2])
def test_shared_budget(check, donors):
    case = line([0, .5, 0] if donors == 1 else [1, .5, 1])
    result = check(case)
    np.testing.assert_array_equal(result.grid_change[..., 0], np.array([[.25, -.5, .25]]) * (3 - 2 * donors))
    np.testing.assert_array_equal(result.particle_fraction, [[.125, 0, .125]] if donors == 1 else [[.875, 1, .875]])


@pytest.mark.parametrize('exchange', [False, True])
def test_material_boundary(check, exchange):
    case = line([1, 0, 0], (0, 0, 1))
    case['material'][0, 1:] = 1
    case.update(exchange=exchange, dt=.125)
    result = check(case)
    np.testing.assert_array_equal(result.particle_fraction, [[.75, .25, .125]] if exchange else [[1, 0, 0]])


def test_empty_gap(check):
    case = line([1, np.nan, 0], (0, -9, 2))
    case['valid'][0, 1] = False
    case['weight'][0, 1] = np.nan
    result = check(case)
    np.testing.assert_array_equal(result.grid_change, 0.)


def test_no_faces(check):
    case = line([1, 0, .5], (0, 0, 0))
    case['grid_shape'] = (1, 1, 1)
    result = check(case)
    np.testing.assert_array_equal(result.grid_mass, [[[5, 0]]])


@pytest.mark.parametrize('exchange', [False, True])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_slots(check, nenv, exchange):
    rng = np.random.default_rng(133)
    particles = (nenv, 11)
    slots = (*particles, 4)
    case = dict(mass=rng.uniform(.25, 3, particles).astype(np.float32),
                fraction=rng.uniform(.1, .9, particles).astype(np.float32),
                material=rng.integers(2, size=particles), valid=rng.random(particles) > .1,
                node_index=rng.integers(8, size=slots), weight=rng.uniform(-.2, 1, slots).astype(np.float32),
                neighbor_valid=rng.random(slots) > .15, grid_shape=(2, 2, 2), exchange=exchange,
                diffusivity=rng.uniform(.1, .8, nenv).astype(np.float32),
                dt=np.linspace(.125, 1., nenv, dtype=np.float32))
    case['mass'][:, -1] = 0
    case['neighbor_valid'][:, -2] = False
    case['node_index'][:, 0] = [0, 1, 1, 7]
    case['valid'][:, 0] = True
    case['neighbor_valid'][:, 0] = True
    case['weight'][:, 0] = [1, 2, 3, 0]
    if nenv > 1:
        case['dt'][1] = 0
    before = check(case)
    if nenv == 7:
        case['fraction'] = before.particle_fraction
        case['weight'][-1, 0] = [4, 1, 0, 2]
        case['node_index'][-1, 0, 0] = 3
        after = check(case, 1)
        np.testing.assert_array_equal(before.grid_mass[:-1], after.grid_mass[:-1])
        assert not np.array_equal(before.grid_mass[-1], after.grid_mass[-1])


def _subnormal_mass():
    """Particle 1, of 2**-130 kg, gives node 1 a subnormal mass between two normal nodes."""
    case = line([0, .5, 1])
    case['mass'][0, 1] = 2.**-130
    return case


def _subnormal_stock():
    """Particle 1 spans nodes 1 and 2 with a fraction of 2**-135: both hold a species stock of 2**-135 kg, whose
    reciprocal overflows; node 1 gains from node 0, node 2 neither gains nor loses."""
    mass = np.array([[2, 2]], np.float32)
    index = np.array([[[0, 0], [1, 2]]], np.int32)
    neighbors = np.array([[[True, False], [True, True]]])
    return dict(mass=mass, fraction=np.array([[1, 2.**-135]], np.float32), material=np.zeros_like(mass, np.int32),
                valid=np.ones_like(mass, bool), node_index=index, weight=np.ones_like(index, np.float32),
                neighbor_valid=neighbors, grid_shape=(1, 1, 3), diffusivity=2., dt=4.)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): fraction 0
    and no exchange, so its light particle keeps its fraction; a species stock that small has no loss ratio. The
    kernel multiplied by reciprocals that overflow; test_subnormal_node_mass and test_subnormal_stock check the
    device (2026-12-28)."""
    result = numpy_ref.run(**_subnormal_mass())
    assert 0 < result.grid_mass[0, 1, 0] <= np.finfo(np.float32).tiny
    np.testing.assert_array_equal(result.grid_fraction[0, 1], 0)
    np.testing.assert_array_equal(result.grid_change, 0)
    np.testing.assert_array_equal(result.particle_fraction, [[0, .5, 1]])
    result = numpy_ref.run(**_subnormal_stock())
    assert 0 < result.grid_species[0, 2, 0] <= np.finfo(np.float32).tiny
    np.testing.assert_array_equal(result.grid_change[0, :, 0], [-1, 1, 0])
    assert .4 < result.particle_fraction[0, 1] < .6


def test_subnormal_node_mass(check):
    """Before the rule the kernel's grid fraction there was inf or NaN."""
    result = check(_subnormal_mass())
    np.testing.assert_array_equal(result.grid_fraction[0, 1], 0)


def test_subnormal_stock(check):
    """Before the rule node 2's loss ratio was 0 times an infinite reciprocal, NaN, and particle 1 kept its
    fraction where it gains."""
    result = check(_subnormal_stock())
    assert .4 < result.particle_fraction[0, 1] < .6
