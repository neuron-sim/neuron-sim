"""Analytic plastic paths and independent dense heat balances for the plastic heat reference.

Compare physical launches against the independent plastic heat energy ledger.
"""

from itertools import count as sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_plastic_heat.reference import run
from neuron_sim.mpm.thermal.mpm_plastic_heat.reference import run as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, environments=1, count=1, slots=1):
    shape = (environments, count)
    support = (*shape, slots)
    old = np.zeros((*shape, 3, 3), dtype)
    old[..., 0, 0] = .25
    new = old.copy()
    new[..., 0, 0] += .125
    stress = np.zeros_like(old)
    stress[..., 0, 0] = 32
    return dict(plastic_strain_old=old, plastic_strain=new, stress=stress,
                volume=np.full(shape, 2, dtype), heat_fraction=np.full(shape, .5, dtype),
                mass=np.full(shape, 2, dtype), specific_heat=np.full(shape, 2, dtype),
                internal_energy=np.full(shape, 40, dtype), valid=np.ones(shape, bool),
                node_index=np.zeros(support, np.int32), weight=np.ones(support, dtype),
                neighbor_valid=np.ones(support, bool), grid_shape=(1, 1, 1))


@pytest.mark.parametrize(('stress', 'increment', 'fraction', 'work'), [
    (32, .125, .5, 8), (-16, -.25, 1, 8), (32, .125, 0, 8),
    (-32, .125, 1, 0), (0, .25, 1, 0), (16, 0, .75, 0),
])
def test_uniaxial(dtype, stress, increment, fraction, work):
    case = _case(dtype)
    case['stress'][..., 0, 0] = stress
    case['plastic_strain'][..., 0, 0] = .25 + increment
    case['heat_fraction'] = fraction
    heat = work * fraction
    energy = 40 + heat
    result = run(**case)
    expected = (work, heat, 4, heat, energy, energy / 4, heat, heat, energy, energy / 4)
    for field, target in zip(result[:-1], expected, strict=True):
        assert field.dtype == dtype
        np.testing.assert_array_equal(field, target)
    np.testing.assert_array_equal(result.bad_env, [False])


def test_shear_and_opposing_normal_work(dtype):
    case = _case(dtype)
    case['stress'][:] = [[-8, 6, 0], [6, 0, 0], [0, 0, 0]]
    case['plastic_strain'][:] = [[.375, .25, 0], [.25, 0, 0], [0, 0, 0]]
    result = run(**case)
    np.testing.assert_array_equal(result.dissipation, [[2 * (6 * .5 - 8 * .125)]])
    np.testing.assert_array_equal(result.particle_energy, [[42]])


def test_load_unload_reload(dtype):
    case = _case(dtype, count=2)
    case['internal_energy'][:] = [40, 8]
    case['plastic_strain'][0, 1, 0, 0] = .25
    for strain, stress, energy in [(.375, 32, [42, 10]), (.375, -8, [42, 10]), (.25, -32, [44, 12])]:
        case['plastic_strain'][0, 0, 0, 0] = strain
        case['stress'][0, 0, 0, 0] = stress
        result = run(**case)
        np.testing.assert_array_equal(result.particle_energy, [energy])
        np.testing.assert_array_equal(result.particle_temperature, np.array([energy]) / 4)
        case['internal_energy'] = result.particle_energy
        case['plastic_strain_old'] = case['plastic_strain'].copy()


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_dense_ledger(dtype, environments):
    case = _case(dtype, environments, 3, 4)
    case['grid_shape'] = (2, 1, 2)
    case['node_index'][:] = [[0, 3, 3, -1], [1, 0, 3, 1], [3, 1, 99, 0]]
    case['weight'][:] = [[2, 1, 4, 8], [3, 2, 4, 1], [1, 5, 0, -1]]
    case['neighbor_valid'][:, 0, 3] = False
    rng = np.random.default_rng(40)
    for name in ('mass', 'specific_heat', 'volume', 'internal_energy'):
        case[name][:] = rng.uniform(.3, 7, (environments, 3))
    case['heat_fraction'][:] = [.85, .35, 0]
    case['stress'][..., 0, 0] = rng.uniform(1, 30, (environments, 3))
    before = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    result = run(**case)
    for key, value in before.items():
        np.testing.assert_array_equal(case[key], value)
    np.testing.assert_array_equal(result.bad_env, np.zeros(environments, bool))
    mapping = np.array([[2/7, 0, 0, 5/7], [2/10, 4/10, 0, 4/10], [0, 5/6, 0, 1/6]])
    capacity = before['mass'].astype(float) * before['specific_heat']
    initial = before['internal_energy'].astype(float)
    work = before['stress'][..., 0, 0].astype(float) * .125 * before['volume']
    source = work * before['heat_fraction']
    grid_capacity = capacity @ mapping
    grid_heat = source @ mapping
    grid_energy = (initial + source) @ mapping
    divisor = np.where(grid_capacity > 0, grid_capacity, 1)
    rise = grid_heat / divisor
    received = capacity * (rise @ mapping.T)
    updated = initial + received
    slots = np.zeros((environments, 3, 4))
    slots[:, 0, :3] = rise[:, [0, 3, 3]] * [2, 1, 4] / 7
    slots[:, 1] = rise[:, [1, 0, 3, 1]] * [3, 2, 4, 1] / 10
    slots[:, 2, :2] = rise[:, [3, 1]] * [1, 5] / 6
    expected = (work, source, grid_capacity, grid_heat, grid_energy, grid_energy / divisor,
                slots * capacity[..., None], received, updated, updated / capacity)
    ratios = []

    def check(actual, target, scale):
        ratio = np.abs(actual.astype(float) - target) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.all(ratio <= 1), ratio.max()
        ratios.append(ratio.max())

    for field, target in zip(result[:-1], expected, strict=True):
        assert field.dtype == dtype and field.shape == target.shape
        check(field, target, target)
        np.testing.assert_array_equal(field[target == 0], 0)
    total = source.sum(axis=1)
    check(result.grid_heat.sum(axis=1), total, total)
    check(result.particle_heat.sum(axis=1), total, total)
    check((result.particle_energy.astype(float) - initial).sum(axis=1), total, (updated + initial).sum(axis=1))


@pytest.mark.parametrize('field', ['mass', 'volume', 'specific_heat', 'valid'])
def test_reference_disabled(dtype, field):
    case = _case(dtype, count=2)
    case[field][0, 0] = 0
    case['stress'][0, 0] = np.nan
    case['node_index'][0, 0] = -1
    case['internal_energy'][0, 0] = -0.
    result = run(**case)
    np.testing.assert_array_equal(result.bad_env, [False])
    np.testing.assert_array_equal(result.dissipation, [[0, 8]])
    np.testing.assert_array_equal(result.grid_capacity, [[4]])
    np.testing.assert_array_equal(result.particle_temperature, [[0, 11]])
    assert np.signbit(result.particle_energy[0, 0])


@pytest.mark.parametrize('slots', [0, 3])
def test_no_support(dtype, slots):
    case = _case(dtype, slots=slots)
    case['grid_shape'] = (1, 0, 1)
    case['weight'].fill(0)
    result = run(**case)
    assert result.grid_heat.shape == (1, 0)
    np.testing.assert_array_equal(result.particle_energy, [[44]])
    np.testing.assert_array_equal(result.particle_temperature, [[11]])
    np.testing.assert_array_equal(result.slot_heat, 0)


def test_bad_environment_isolation(dtype):
    case = _case(dtype, 129, 2)
    case['stress'][1, 0, 2, 2] = np.nan
    case['plastic_strain_old'][11, 1] = np.inf
    case['weight'][31, 1] = np.nan
    case['node_index'][64, 0] = -1
    case['heat_fraction'][100, 0] = 1.1
    case['internal_energy'][127, 1] = np.nan
    case['mass'][128, 0] = np.nan
    bad = np.isin(np.arange(129), [1, 11, 31, 64, 100, 127, 128])
    with np.errstate(all='raise'):
        result = run(**case)
    np.testing.assert_array_equal(result.bad_env, bad, strict=True)
    for name, field in zip(result._fields[:-1], result[:-1], strict=True):
        np.testing.assert_array_equal(field[bad], case['internal_energy'][bad] if name == 'particle_energy' else 0)
    np.testing.assert_array_equal(result.particle_energy[~bad], 44)
    np.testing.assert_array_equal(result.grid_heat[~bad], 8)


def test_empty_particles(dtype):
    result = run(**_case(dtype, 7, 0, 8))
    assert result.particle_energy.shape == (7, 0)
    np.testing.assert_array_equal(result.grid_temperature, np.zeros((7, 1), dtype), strict=True)
    np.testing.assert_array_equal(result.bad_env, False)


def test_reference_overflow_rollback(dtype):
    case = _case(dtype, 7, 2, 2)
    limit = np.finfo(dtype).max
    case['mass'][1, 0] = limit
    case['volume'][2, 1] = limit
    case['weight'][3, 0] = limit
    case['internal_energy'][4] = limit
    with np.errstate(all='raise'):
        result = run(**case)
    np.testing.assert_array_equal(result.bad_env, [False, True, True, True, True, False, False])
    np.testing.assert_array_equal(result.grid_capacity[:, 0], [8, 0, 0, 0, 0, 8, 8])
    np.testing.assert_array_equal(result.particle_energy[1:5], case['internal_energy'][1:5])
    np.testing.assert_array_equal(result.particle_temperature[~result.bad_env], 11)


BOUND = 16 * np.finfo(np.float32).eps


def particles(nenv):
    rng = np.random.default_rng(140)
    shape = (nenv, 4)
    old = rng.uniform(-.1, .1, (*shape, 3, 3)).astype(np.float32)
    new = old.copy()
    new[..., 0, 0] += .25
    stress = rng.uniform(2, 20, old.shape).astype(np.float32)
    index = np.tile(np.array([[0, 1, 1], [2, 1, 0], [1, 2, 0], [0, 0, 2]], np.int32), (nenv, 1, 1))
    index[:, 1, 1] = np.arange(nenv) % 3
    return dict(plastic_strain_old=old, plastic_strain=new, stress=stress,
                volume=rng.uniform(.3, 2, shape).astype(np.float32),
                heat_fraction=np.tile(np.array([.75, .35, 0., 1.], np.float32), (nenv, 1)),
                mass=rng.uniform(.4, 4, shape).astype(np.float32),
                specific_heat=np.tile(np.array([3., .5, 12., 1.], np.float32), (nenv, 1)),
                internal_energy=rng.uniform(10, 100, shape).astype(np.float32), valid=np.ones(shape, bool),
                node_index=index, weight=rng.uniform(.1, 3, index.shape).astype(np.float32),
                neighbor_valid=np.ones(index.shape, bool), grid_shape=(2, 1, 2))


def compare(actual, expected, initial):
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.bad_env, expected.bad_env, strict=True)
    peak = 0.
    for name, value, target in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        exact = target == 0
        if name == 'particle_energy':
            unchanged = expected.particle_heat == 0
            np.testing.assert_array_equal(value[unchanged].view(np.uint32), initial[unchanged].view(np.uint32))
        np.testing.assert_array_equal(value[exact & finite].view(np.uint32), target[exact & finite].view(np.uint32))
        goal = target[finite].astype(float)
        ratio = np.abs(value[finite].astype(float) - goal) / (BOUND * (np.abs(goal) + 1))
        maximum = ratio.max(initial=0.)
        assert maximum <= 1, (name, maximum)
        peak = max(peak, maximum)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_plastic_heat import kernel

    programs = {}
    folders = sequence()

    def check(case, prior=None):
        nenv, count, width = case['weight'].shape
        nodes = int(np.prod(case['grid_shape']))
        spec = (count, width, nodes)
        if spec not in programs:
            programs[spec] = kernel.build(nparticle=count, nneighbor=width, nnode=nodes)
        program = programs[spec]
        data = SimpleNamespace(nenv=nenv, **case)
        data.heat_fraction = np.broadcast_to(data.heat_fraction, data.mass.shape)
        results = []
        for args in program.batches(data):
            if request.param == 'nki':
                outputs = program.simulate_batch(*args)
            else:
                from tests.support import compiled

                compile_trn2 = compiled.namespace()['compile_trn2']
                folder = tmp_path / str(next(folders))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert report['instructions']['DMA'] <= program.instructions['DMA']
            assert tuple(field.dtype for field in outputs) == (np.float32,) * 10 + (np.int32,)
            assert np.isin(outputs[-1], [0, 1]).all()
            results.append(outputs)
        expected = reference(**case)
        fields = []
        for chunks, target in zip(zip(*results, strict=True), expected, strict=True):
            physical = np.concatenate(chunks).reshape(-1, *target.shape[1:])
            assert len(physical) == 128 * len(results)
            np.testing.assert_array_equal(physical[nenv:], np.broadcast_to(physical[0], physical[nenv:].shape))
            fields.append(physical[:nenv].astype(target.dtype, copy=False))
        actual = kernel.PlasticHeat(*fields)
        compare(actual, expected, case['internal_energy'])
        if prior is not None:
            compare(actual, reference(**dict(case, internal_energy=prior)), case['internal_energy'])
        return actual, expected

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_materials(launch, nenv):
    actual, _ = launch(particles(nenv))
    assert np.all(actual.generated_heat[:, 2] == 0)
    assert np.all(actual.particle_heat[:, 2] > 0)
    source = actual.generated_heat.sum(axis=1, dtype=float)
    for field in (actual.grid_heat, actual.particle_heat):
        assert np.all(np.abs(field.sum(axis=1, dtype=float) - source) <= BOUND * (source + 1))


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['unload', 'shear', 'unsupported', 'masked', 'broadcast'])
def test_transfer(launch, mode):
    case = particles(7)
    if mode == 'unload':
        case['stress'] *= -1
    elif mode == 'shear':
        case['plastic_strain'][:] = case['plastic_strain_old']
        case['plastic_strain'][..., 0, 1] += .4
        case['plastic_strain'][..., 1, 0] += .4
        case['plastic_strain'][..., 2, 2] -= .02
    elif mode == 'unsupported':
        case['weight'][:, 0] = [0., -2., 0.]
        case['neighbor_valid'][:, 1] = False
    elif mode == 'masked':
        case['neighbor_valid'][:, 0, 1] = False
        case['weight'][:, 0, 1] = np.nan
        case['node_index'][:, 0, 1] = -1
        case['weight'][:, 2, 2] = -1
        case['node_index'][:, 2, 2] = 999
    else:
        case['heat_fraction'] = .625
    launch(case)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['mass', 'specific_heat', 'volume', 'valid'])
def test_kernel_disabled(launch, field):
    case = particles(7)
    case[field][:, 0] = 0
    case['stress'][:, 0] = np.nan
    case['internal_energy'][:, 0] = -0.
    case['node_index'][:, 0] = -1
    launch(case)


@pytest.mark.simulator
def test_bad_isolation(launch):
    case = particles(7)
    case['stress'][0, 1, 0, 1] = np.nan
    case['heat_fraction'][1, 0] = 1.1
    case['node_index'][2, 1, 1] = -1
    case['weight'][3, 0, 1] = np.inf
    case['internal_energy'][4, 1] = np.nan
    case['mass'][5, 2] = np.nan
    actual, _ = launch(case)
    np.testing.assert_array_equal(actual.bad_env, np.arange(7) < 6)


@pytest.mark.simulator
def test_kernel_overflow_rollback(launch):
    case = particles(7)
    limit = np.finfo(np.float32).max
    case['mass'][1, 0] = limit
    case['volume'][2, 1] = limit
    case['stress'][2, 1, 0, 0] = 16
    case['weight'][3, 0] = limit
    case['internal_energy'][4] = limit
    case['node_index'][4] = 1
    with np.errstate(over='ignore', invalid='ignore'):
        actual, _ = launch(case)
    np.testing.assert_array_equal(actual.bad_env, [False, True, True, True, True, False, False])


@pytest.mark.simulator
def test_single_node(launch):
    case = particles(1)
    case['grid_shape'] = (1, 1, 1)
    for name in ('weight', 'node_index', 'neighbor_valid'):
        case[name] = case[name][:, :, :1].copy()
    case['node_index'].fill(0)
    launch(case)


@pytest.mark.simulator
@pytest.mark.parametrize('change', ['stress', 'material'])
def test_reissue(launch, change):
    case = particles(7)
    first, expected = launch(case)
    case['internal_energy'] = first.particle_energy
    case['plastic_strain_old'] = case['plastic_strain'].copy()
    case['plastic_strain'][..., 0, 0] += .125
    if change == 'stress':
        case['stress'][1::2] *= -2
    else:
        case['specific_heat'][:, 1] *= 3
        case['heat_fraction'][:, 2] = .9
        case['node_index'][:, 2, 0] = 3
    second, _ = launch(case, expected.particle_energy)
    assert np.any(second.generated_heat != first.generated_heat)


@pytest.mark.simulator
@pytest.mark.parametrize('axis', ['particles', 'slots', 'normal'])
def test_nki_array_entry(axis):
    from neuron_sim.mpm.thermal.mpm_plastic_heat import kernel

    case = particles(7)
    if axis == 'particles':
        for name in kernel.BINDING.reads:
            case[name] = case[name][:, :0]
    elif axis == 'slots':
        case['grid_shape'] = (1, 0, 1)
        for name in ('node_index', 'weight', 'neighbor_valid'):
            case[name] = case[name][..., :0]
    compare(kernel.run(**case, G=2), reference(**case), case['internal_energy'])


def _subnormal_case():
    """Particle 3 reaches node 3 through a weight of 2**-140 only: a subnormal node capacity."""
    case = particles(7)
    case['node_index'][:, 3, 2] = 3
    case['weight'][:, 3, 2] = 2.**-140
    return case


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    temperature 0, and the heat it got (a 2**-140 share) is not passed on. The kernel's reciprocal of that capacity was
    inf, and so was its grid temperature (test_subnormal_node_capacity checks the device, 2026-12-28)."""
    result = reference(**_subnormal_case())
    assert (0 < result.grid_capacity[:, 3]).all() and (result.grid_capacity[:, 3] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.grid_temperature[:, 3], 0)
    np.testing.assert_array_equal(result.slot_heat[:, 3, 2], 0)
    assert not result.bad_env.any()
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.simulator
def test_subnormal_node_capacity(launch):
    actual, _ = launch(_subnormal_case())
    np.testing.assert_array_equal(actual.grid_temperature[:, 3], 0)
