"""Analytic pore states and independent barycentric two-mass solutions.

Check both NKI execution levels against all eleven reference fields.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_porosity_evolution.reference import mpm_porosity_evolution


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1)


def inputs(dtype, count=1):
    mass = np.tile(np.array([[2, 3]], dtype=dtype), (count, 1))
    nodes = np.zeros((*mass.shape, 1), dtype=int)
    return dict(
        mass=mass, velocity=np.tile(np.array([[[2, -1, 1], [-1, 3, 0]]], dtype=dtype), (count, 1, 1)),
        material=np.tile([[0, 1]], (count, 1)), node_count=1, node_index=nodes,
        weight=np.ones_like(nodes, dtype=dtype), reference_volume=2, volume_ratio=1,
        reference_porosity=0.5, reference_permeability=0.125, porosity_min=0.125, porosity_max=0.875,
        viscosity=1, dt=0.25, particle_valid=mass > 0, neighbor_valid=nodes == 0,
    )


def solve(mass, incoming, drag_step):
    solid, fluid = mass
    center = (mass @ incoming) / (solid + fluid)
    slip = (incoming[1] - incoming[0]) / (1 + drag_step * (1 / solid + 1 / fluid))
    outgoing = center + np.array([-fluid, solid])[:, None] * slip / mass.sum()
    loss = drag_step * (slip @ (incoming[1] - incoming[0] + slip)) / 2
    return outgoing, mass[:, None] * (outgoing - incoming), loss, slip


@pytest.mark.parametrize(('ratio', 'pore', 'limited'), [
    (1, 0.5, False), (0.625, 0.2, False), (2, 0.75, False), (0.25, 0.125, True), (8, 0.875, True),
], ids=['reference', 'compression', 'expansion', 'lower', 'upper'])
def test_pore_state(dtype, ratio, pore, limited):
    data = inputs(dtype)
    data['volume_ratio'] = np.array([[ratio, np.nan]], dtype=dtype)
    result = mpm_porosity_evolution(**data)
    permeability = 0.125 * (pore**3 / (1 - pore)**2) / 0.5
    check(result[0], [[pore, 0]], dtype)
    np.testing.assert_array_equal(result[1], np.array([[limited, False]]), strict=True)
    check(result[2], [[permeability, 0]], dtype)
    check(result[3], [[pore]], dtype)
    check(result[4], [[permeability]], dtype)
    drag_step = 0.25 * 2 * ratio * pore**2 / permeability
    target, impulse, loss, slip = solve(np.array([2., 3.]), data['velocity'][0].astype(float), drag_step)
    check(result[7], impulse[None, None], dtype)
    check(result[8], target[None, None], dtype)
    check(result[9], [[loss]], dtype)
    check(result[10], target[None], dtype)
    check(result[8][0, 0, 1] - result[8][0, 0, 0], slip, dtype)


@pytest.mark.parametrize('viscosity', [2**-14, 1.75, 2**20], ids=['weak', 'moderate', 'strong'])
@pytest.mark.parametrize('count', [1, 129])
def test_two_masses(dtype, count, viscosity):
    data = inputs(dtype, count)
    row = np.arange(count)
    data['mass'][:, 0] += row % 5
    data['velocity'][:, 1, 2] = (row % 9 - 4) / 8
    data['dt'] = np.asarray((row + 1) / 8, dtype=dtype)
    data['viscosity'] = viscosity
    mass, momentum, impulse, grid, loss, pic = mpm_porosity_evolution(**data)[5:]
    expected_mass = data['mass'].astype(float)
    incoming = data['velocity'].astype(float)
    expected = [solve(expected_mass[env], incoming[env], 4 * viscosity * float(data['dt'][env])) for env in row]
    velocity, change, energy, relative = map(np.asarray, zip(*expected, strict=True))
    check(mass, expected_mass[:, None], dtype)
    check(momentum, (expected_mass[..., None] * incoming)[:, None], dtype)
    check(grid, velocity[:, None], dtype)
    check(pic, velocity, dtype)
    check(impulse, change[:, None], dtype)
    check(loss, energy[:, None], dtype)
    check(grid[:, 0, 1] - grid[:, 0, 0], relative, dtype)
    np.testing.assert_array_equal(impulse[:, :, 0], -impulse[:, :, 1])
    assert np.all(loss > 0)
    residual = (expected_mass[..., None] * (pic.astype(float) - incoming)).sum(axis=1)
    scale = (expected_mass[..., None] * (np.abs(incoming) + np.abs(velocity))).sum(axis=1)
    ratio = np.abs(residual) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.all(ratio <= 1)
    before = (expected_mass * np.sum(incoming**2, axis=-1)).sum(axis=1) / 2
    after = (expected_mass * np.sum(pic.astype(float)**2, axis=-1)).sum(axis=1) / 2
    balance = np.abs(before - after - loss[:, 0]) / (16 * np.finfo(dtype).eps * (1 + 2 * before))
    assert np.all(balance <= 1)


@pytest.mark.parametrize('case', ['solid_only', 'fluid_only', 'comoving', 'zero_dt', 'zero_drag', 'empty'])
def test_no_exchange(dtype, case):
    data = inputs(dtype)
    if case == 'solid_only':
        data['mass'][0, 1] = 0
    elif case == 'fluid_only':
        data['particle_valid'][0, 0] = False
        data['node_index'][0, 0] = -1
    elif case == 'comoving':
        data['velocity'][0, 1] = data['velocity'][0, 0]
    elif case == 'empty':
        data['neighbor_valid'][:] = False
        data['node_index'][:] = 99
    else:
        data['dt' if case == 'zero_dt' else 'viscosity'] = 0
    result = mpm_porosity_evolution(**data)
    active = (data['mass'] > 0) & data['particle_valid'] & data['neighbor_valid'][..., 0]
    expected = data['velocity'] * active[..., None]
    np.testing.assert_array_equal(result[8], expected[:, None], strict=True)
    np.testing.assert_array_equal(result[10], expected, strict=True)
    np.testing.assert_array_equal(result[7], 0)
    np.testing.assert_array_equal(result[9], 0)
    if not active[0, 0]:
        np.testing.assert_array_equal(result[3], 0)
        np.testing.assert_array_equal(result[4], 0)


def test_particle_bounds_and_reference(dtype):
    data = inputs(dtype)
    data.update(material=np.array([[0, 0]]), reference_porosity=[[0.25, 0.75]],
                reference_permeability=[[0.75, 2]], volume_ratio=[[1, 2]],
                porosity_min=[[0.2, 0.3]], porosity_max=[[0.7, 0.8]])
    porosity, clipped, permeability = mpm_porosity_evolution(**data)[:3]
    check(porosity, [[0.25, float(dtype(0.8))]], dtype)
    np.testing.assert_array_equal(clipped, np.array([[False, True]]), strict=True)
    upper = float(dtype(0.8))
    check(permeability, [[0.75, 2 * upper**3 / (1 - upper)**2 / (0.75**3 / 0.25**2)]], dtype)


def test_shared_nodes(dtype):
    data = inputs(dtype)
    data.update(
        mass=np.array([[2, 4, 3]], dtype=dtype), material=np.array([[0, 0, 1]]),
        velocity=np.array([[[2, 0, 1], [0, 2, 1], [-1, 1, 0]]], dtype=dtype),
        reference_volume=np.array([[2, 1, 0]], dtype=dtype), volume_ratio=np.array([[1, 2, 0]], dtype=dtype),
        node_count=2, node_index=np.array([[[0, 0], [0, 1], [0, 1]]]),
        weight=np.array([[[0.25, 0.75], [0.5, 0.5], [0.25, 0.75]]], dtype=dtype),
        particle_valid=np.ones((1, 3), bool), neighbor_valid=np.ones((1, 3, 2), bool),
        viscosity=np.array([2, 0.5], dtype=dtype),
    )
    result = mpm_porosity_evolution(**data)
    pore = np.array([7 / 12, 0.75])
    permeability = np.array([(2 + 13.5) / 24, 13.5 / 8])
    check(result[3], pore[None], dtype)
    check(result[4], permeability[None], dtype)
    masses = np.array([[4, 0.75], [2, 2.25]])
    incoming = np.array([[[1., 1, 1], [-1, 1, 0]], [[0., 2, 1], [-1, 1, 0]]])
    drag = np.array([1.5, 0.125]) * pore**2 / permeability
    targets = [solve(masses[node], incoming[node], drag[node]) for node in range(2)]
    grid, impulse, loss, _ = map(np.asarray, zip(*targets, strict=True))
    check(result[5], masses[None], dtype)
    check(result[6], (masses[..., None] * incoming)[None], dtype)
    check(result[7], impulse[None], dtype)
    check(result[8], grid[None], dtype)
    check(result[9], loss[None], dtype)
    pic = [grid[0, 0], grid[:, 0].mean(axis=0), [0.25, 0.75] @ grid[:, 1]]
    check(result[10], [pic], dtype)


@pytest.mark.parametrize('field', ['volume_ratio', 'reference_permeability', 'porosity_min', 'porosity_max'])
def test_invalid_solid(dtype, field):
    data = inputs(dtype)
    data[field] = 0
    with pytest.raises(ValueError, match='solid'):
        mpm_porosity_evolution(**data)


def test_invalid_node(dtype):
    data = inputs(dtype)
    data['node_index'][0, 1] = -1
    with pytest.raises(IndexError, match='node'):
        mpm_porosity_evolution(**data)


BOUND = 16 * np.finfo(np.float32).eps


def _inputs(count, case):
    def tile(values, dtype=np.float32):
        array = np.asarray(values, dtype=dtype)
        return np.broadcast_to(array, (count, *array.shape)).copy()

    mass = tile([2, 3, 1.25, .75])
    velocity = tile([[2, -1, 1], [-1, 3, 0], [.25, 1, -2], [1.5, -.5, .125]])
    material = tile([0, 1, 0, 1], np.int32)
    node_index = tile([[0, 1], [0, 1], [0, 0], [1, 2]], np.int32)
    weight = tile([[.75, .25], [.4, .6], [.25, .5], [.5, .625]])
    ratio = tile([.83, np.nan, 1.38, np.nan])
    viscosity = tile([1.3, .6, 2.])
    dt = tile(.125)
    particle_valid = np.ones_like(mass, bool)
    neighbor_valid = np.ones_like(weight, bool)
    shift = np.arange(count, dtype=np.float32) / count
    velocity[:, 1, 2] += shift
    ratio[:, 0] += .15 * shift
    if case == 'limits':
        ratio[:, [0, 2]] = [.25, 8.]
    elif case == 'solid':
        particle_valid[material == 1] = False
    elif case == 'fluid':
        mass[material == 0] = 0
    elif case == 'drag':
        viscosity[:] = [2.**-14, 2.**20, 0.]
    elif case == 'disabled':
        dt[::2] = 0.
        viscosity[1::2] = 0.
    elif case == 'masked':
        particle_valid[1] = False
        particle_valid[:, 2] = False
        mass[~particle_valid] = np.nan
        velocity[~particle_valid] = np.inf
        weight[~particle_valid] = np.inf
        ratio[~particle_valid] = np.nan
        neighbor_valid[:, 3, 0] = False
        node_index[~neighbor_valid] = -234
        weight[~neighbor_valid] = np.nan
        weight[:, 0, 1] = -.5
        node_index[:, 0, 1] = 999
    elif case == 'empty':
        neighbor_valid.fill(False)
        node_index.fill(-1)
        weight.fill(np.nan)
    elif case == 'tail':
        node_index[::2, 1, 0] = 2
        ratio[-1, 0] = 1.8
        mass[-1, 1] = 5.
    elif case == 'subnormal':
        # node 2: subnormal solid and fluid masses from light particles (environment 0) or a subnormal solid mass and
        # bulk volume from subnormal weights (environment 1); both count as none (mpm_grid_update.static.held), where
        # the kernel's reciprocals of them overflowed to inf and NaN velocities, impulses and pore averages
        node_index[:, 2:] = [[2, 2], [1, 2]]
        weight[:, 2:] = [[[2.**-75, 2.**-76], [.5, 2.**-40]], [[2.**-130, 2.**-131], [.5, .25]]]
        mass[0, 2:] = [2.**-60, 2.**-100]
    elif case == 'shared':
        node_index.fill(0)
        material[1::2, 2:] = [1, 0]
        ratio[1::2, 3] = 1.12
    return SimpleNamespace(nenv=count, mass=mass, velocity=velocity, material=material, node_index=node_index,
                           weight=weight, reference_volume=tile([2, 1, 1.5, 3]), volume_ratio=ratio,
                           reference_porosity=tile([.5, .5, .42, .3]), reference_permeability=tile([.125, .1, .08, .2]),
                           porosity_min=tile([.125] * 4), porosity_max=tile([.875] * 4), viscosity=viscosity,
                           dt=dt, particle_valid=particle_valid, neighbor_valid=neighbor_valid)


def _check(kernel, data, launch):
    from neuron_sim.mpm.domain.mpm_porosity_evolution.kernel import BINDING

    expected = mpm_porosity_evolution(node_count=3, **{name: getattr(data, name) for name in BINDING.reads})
    chunks = [[] for _ in expected]
    for args in kernel.batches(data):
        results = launch(*args)
        for group, result, ref in zip(chunks, results, expected, strict=True):
            assert result.dtype == (np.int32 if ref.dtype == bool else np.float32)
            assert result.shape[:2] == (128, 1)
            group.append(result.reshape(128, *ref.shape[1:]))
    actual = []
    for name, group, ref in zip(BINDING.writes, chunks, expected, strict=True):
        physical = np.concatenate(group)
        value = physical[:data.nenv]
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(value[0], padding.shape))
        actual.append(value)
        if name == 'clipped':
            np.testing.assert_array_equal(value, ref.astype(np.int32), strict=True)
            continue
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[ref == 0], ref[ref == 0])
        ratio = np.abs(value.astype(float) - ref) / (BOUND * (1 + np.abs(ref.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], ref[worst])
    return actual


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('mixed', 1), ('limits', 7), ('solid', 1), ('fluid', 7), ('drag', 7),
                                        ('disabled', 7), ('masked', 7), ('shared', 7), ('tail', 129), ('frames', 7),
                                        ('empty', 7), ('subnormal', 2)])
def test_evolution(level, case, count, monkeypatch, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.domain.mpm_porosity_evolution.kernel import build

    kernel = build(nparticle=4, nnode=3, nneighbor=2)
    data = _inputs(count, case)
    if level == 'nki':
        def launch(*args):
            with simulator_only():
                return kernel.simulate_batch(*args)
    else:
        from tests.support.compiled import compile_trn2

        def launch(*args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

    previous = _check(kernel, data, launch)
    if case == 'subnormal':
        expected = _subnormal_reference(data)
        np.testing.assert_array_equal(previous[8][:, 2], expected[8][:, 2])
    if case == 'frames':
        for ratio in (.68, 1.65):
            data.volume_ratio[:, 0] = ratio
            current = _check(kernel, data, launch)
            for index in (0, 2, 3, 4, 7, 9, 10):
                assert np.any(current[index] != previous[index])
            previous = current


@pytest.mark.simulator
def test_nki_broadcast():
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.domain.mpm_porosity_evolution.kernel import BINDING, run

    data = _inputs(7, 'mixed')
    inputs = {name: getattr(data, name) for name in BINDING.reads}
    inputs.update(node_count=3, reference_volume=1., porosity_min=.125, porosity_max=.875, viscosity=.5, dt=.2)
    with simulator_only():
        actual = run(**inputs, G=2)
    for value, ref in zip(actual, mpm_porosity_evolution(**inputs), strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if ref.dtype == bool:
            np.testing.assert_array_equal(value, ref)
        else:
            np.testing.assert_allclose(value, ref, rtol=BOUND, atol=BOUND)


def _subnormal_reference(data):
    names = ('mass', 'velocity', 'material', 'node_index', 'weight', 'reference_volume', 'volume_ratio',
             'reference_porosity', 'reference_permeability', 'porosity_min', 'porosity_max', 'viscosity', 'dt',
             'particle_valid', 'neighbor_valid')
    expected = mpm_porosity_evolution(node_count=3, **{name: getattr(data, name) for name in names})
    grid_mass, grid_velocity = expected[5], expected[8]
    tiny = np.finfo(np.float32).tiny
    absent = (grid_mass[:, 2] > 0) & (grid_mass[:, 2] <= tiny)
    assert absent[0].all() and absent[1, 0]
    np.testing.assert_array_equal(grid_velocity[:, 2][absent], 0)
    np.testing.assert_array_equal(expected[7][:, 2], 0)  # no exchange at node 2
    np.testing.assert_array_equal(expected[3][1, 2], 0)  # subnormal bulk volume: no pore average
    for value in expected:
        assert np.isfinite(value).all()
    return expected


def test_reference_subnormal_node_mass():
    """A phase mass or bulk volume at or below the smallest normal number counts as none
    (``mpm_grid_update.static.held``): velocity 0, no exchange, no pore average."""
    _subnormal_reference(_inputs(2, 'subnormal'))
