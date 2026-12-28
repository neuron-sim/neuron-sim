"""Runtime stencil, shared response and single-commit checks for the SPH-MPM drag kernel.

Compile and simulate the actual trn2 instructions for each physical batch.

Closed-form exchanges and an independent dense inverse-mass reference.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_mpm_drag.reference import sph_mpm_drag

CASES = ('mixed', 'empty', 'disabled', 'shared', 'duplicate', 'partial', 'zero_drag', 'zero_dt',
         'region', 'particles', 'phases', 'mass', 'weights', 'invalid', 'comoving', 'uncapped', 'tail',
         'single', 'three_phase', 'subnormal', 'subnormal_particle')


def scene(case, count=None):
    if count is None:
        count = 129 if case == 'tail' else 1 if case == 'shared' else 7
    rng = np.random.default_rng(121)
    particle = (count, 1 if case == 'single' else 3)
    grid = (count, 1, 1) if case == 'single' else (count, 3, 3 if case == 'three_phase' else 2)
    stencil = (*particle, {'empty': 0, 'single': 1}.get(case, 3))
    data = SimpleNamespace(
        nenv=count, particle_mass=rng.uniform(.5, 2, particle).astype('f'),
        grid_mass=rng.uniform(.5, 2, grid).astype('f'),
        particle_momentum=rng.uniform(-1, 1, (*particle, 3)).astype('f'),
        grid_momentum=rng.uniform(-1, 1, (*grid, 3)).astype('f'),
        node_index=rng.integers(0, grid[1], stencil, dtype=np.int32), weight=rng.uniform(.1, 1, stencil).astype('f'),
        particle_valid=np.ones(particle, bool), neighbor_valid=np.ones(stencil, bool),
        region=np.ones(particle, bool), phase_mask=np.ones(grid, bool),
        drag=np.full(count, 20, 'f'), dt=np.full(count, .5, 'f'))
    if case in ('mixed', 'tail'):
        data.region[::3, 1] = False
        data.phase_mask[1::2, :, 1] = False
        data.neighbor_valid[::2, 2] = False
        data.drag[1::3] = .25
    elif case == 'disabled':
        data.neighbor_valid[:] = False
        data.node_index[:] = -123
    elif case == 'shared':
        data.particle_mass[:] = data.grid_mass[:] = 1
        data.particle_momentum[:] = 0
        data.grid_momentum[:] = [4, -8, 12]
        data.node_index[:] = 0
        data.phase_mask[:, :, 1] = False
    elif case == 'duplicate':
        data.node_index[:] = [2, 1, 2]
    elif case == 'partial':
        data.node_index[:] = [[0, 1, 0], [1, 2, 2], [2, 2, 2]]
    elif case == 'zero_drag':
        data.drag[:] = 0
    elif case == 'zero_dt':
        data.dt[:] = 0
    elif case == 'region':
        data.region[:, 0] = False
        data.node_index[:, 0] = 10000
    elif case == 'particles':
        data.particle_valid[:, 1:] = False
        data.particle_momentum[:, 1:] = -0.
    elif case == 'phases':
        data.phase_mask[:] = False
        data.phase_mask[::2, 2, 1] = True
    elif case == 'mass':
        data.grid_mass[:, 1] = [0, -1]
        data.particle_mass[:, 2] = 0
    elif case == 'weights':
        data.weight[:, 0] = [-1, 0, -0.]
        data.weight[:, 1] = [0, 1, 0]
    elif case == 'invalid':
        data.weight[:, 0] = [np.nan, np.inf, -np.inf]
        data.grid_mass[:, 1, 1] = np.nan
        data.particle_mass[:, 1] = np.inf
        data.particle_momentum[::2, 2, 0] = -np.inf
        data.grid_momentum[:, 2, 0, 1] = np.nan
    elif case == 'comoving':
        data.grid_mass[:] = data.particle_mass[:] = 2
        data.particle_momentum[:] = data.grid_momentum[:] = [1, 2, -3]
    elif case == 'uncapped':
        data.dt[:] = .001
    elif case == 'three_phase':
        data.phase_mask[::2, :, 1] = False
    elif case == 'subnormal':
        # node-phase (1, 0) holds 2**-130 kg with momentum consistent with a unit-scale velocity: empty
        data.grid_mass[:, 1, 0] = 2.**-130
        data.grid_momentum[:, 1, 0] = np.float32(2.**-130) * np.float32([.5, -.25, 1])
    elif case == 'subnormal_particle':
        # particle 0 of 2**-130 kg (momentum of a unit-scale velocity) is empty; particle 1 reaches the grid through
        # one weight of 2**-128 only, a total sum(w M) below the smallest normal float32: no support
        data.particle_mass[:, 0] = 2.**-130
        data.particle_momentum[:, 0] = np.float32(2.**-130) * np.float32([.5, -.25, 1])
        data.weight[:, 1] = [2.**-128, 0, 0]
    return data


def specialize(data, group=1):
    from neuron_sim.coupling.deformable.sph_mpm_drag import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    kernel = device.build(G=group, nparticle=data.particle_mass.shape[1], nnode=data.grid_mass.shape[1],
                          nphase=data.grid_mass.shape[2], nneighbor=data.weight.shape[2])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    return kernel


def support(data):
    tiny = np.finfo(data.grid_mass.dtype).tiny
    active = data.particle_valid & data.region & (data.particle_mass > tiny) & np.isfinite(data.particle_mass)
    active &= np.isfinite(data.particle_momentum).all(-1)
    occupied = data.phase_mask & (data.grid_mass > tiny) & np.isfinite(data.grid_mass)
    occupied &= np.isfinite(data.grid_momentum).all(-1)
    slots = data.neighbor_valid & (data.weight > 0) & np.isfinite(data.weight) & active[..., None]
    env, particle, slot = np.nonzero(slots)
    total = np.zeros(active.shape, float)
    reached = np.where(occupied, data.grid_mass, 0)[env, data.node_index[env, particle, slot]].sum(-1)
    np.add.at(total, (env, particle), data.weight[env, particle, slot] * reached)
    return (total > tiny).astype(np.int32)


def check(kernel, data, launch):
    expected = sph_mpm_drag(**{name: getattr(data, name) for name in kernel.reads})
    references = (*expected, support(data))
    batches = [launch(*args) for args in kernel.batches(data)]
    actual = {}
    for name, ref, parts in zip(kernel.writes, references, zip(*batches, strict=True), strict=True):
        physical = np.concatenate(parts).reshape(-1, *ref.shape[1:])
        assert physical.dtype == ref.dtype
        result = actual[name] = physical[:data.nenv]
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(result[0], padding.shape))
        if name == 'supported':
            np.testing.assert_array_equal(result, ref)
            continue
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(result[~finite], ref[~finite])
        ratio = np.zeros(ref.shape, float)
        ratio[finite] = abs(result[finite].astype(float) - ref[finite]) / (abs(ref[finite].astype(float)) + 1)
        ratio /= 16 * np.finfo('f').eps
        assert ratio.max() <= 1, name
        if name.endswith('momentum'):
            fixed = getattr(expected, name.replace('momentum', 'impulse')) == 0
            np.testing.assert_array_equal(result[fixed].view('u4'), ref[fixed].view('u4'))
        elif name != 'grid_impulse':
            np.testing.assert_array_equal(result[references[-1] == 0], 0)
    exchange = np.concatenate((actual['particle_impulse'], actual['grid_impulse'].reshape(data.nenv, -1, 3)), axis=1)
    terms = np.concatenate((expected.particle_impulse, expected.grid_impulse.reshape(data.nenv, -1, 3)), axis=1)
    balance = abs(exchange.sum(axis=1, dtype=float)) / (abs(terms).sum(axis=1, dtype=float) + 1)
    assert balance.max() <= 16 * np.finfo('f').eps
    return SimpleNamespace(**actual)


def exercise(case, kernel, data, launch):
    result = check(kernel, data, launch)
    if case == 'shared':
        bound = 16 * np.finfo('f').eps
        np.testing.assert_allclose(result.particle_impulse, [[[1, -2, 3]] * 3], atol=bound, rtol=bound)
        np.testing.assert_allclose(result.grid_impulse[0, 0, 0], [-3, 6, -9], atol=bound, rtol=bound)
    if case in ('zero_drag', 'zero_dt', 'comoving', 'empty', 'disabled'):
        np.testing.assert_array_equal(result.particle_impulse, 0)
        np.testing.assert_array_equal(result.grid_impulse, 0)
    if case == 'subnormal_particle':
        assert not result.supported[:, :2].any() and result.supported[:, 2].all()
        np.testing.assert_array_equal(result.particle_impulse[:, :2], 0)
    if case == 'subnormal':
        np.testing.assert_array_equal(result.grid_impulse[:, 1, 0], 0)
        assert np.all(np.isin(data.node_index, 1).any(axis=(1, 2)))
    if case == 'tail':
        data.particle_momentum = result.particle_momentum.copy()
        data.grid_momentum = result.grid_momentum.copy()
        data.grid_mass[:, 1] *= 2
        data.particle_mass[:, 0] *= .5
        data.phase_mask[:] = ~data.phase_mask
        data.phase_mask[-1, 1] = True
        data.node_index[:] = (data.node_index + 1) % 3
        data.neighbor_valid[:] = True
        second = check(kernel, data, launch)
        assert np.any(second.grid_impulse[-1])
        np.testing.assert_array_equal(second.grid_impulse[0], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_drag(case):
    data = scene(case)
    kernel = specialize(data)
    exercise(case, kernel, data, kernel.simulate_batch)


@pytest.mark.simulator
def test_multiple_groups():
    data = scene('mixed', 259)
    kernel = specialize(data, 2)
    check(kernel, data, kernel.simulate_batch)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_drag(case, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2, instruction_counts

    data = scene(case)
    kernel = specialize(data)
    batches = count()

    def launch(*args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert instruction_counts(folder)
        return outputs

    exercise(case, kernel, data, launch)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_scene(dtype, environments=1, particles=1, nodes=1, phases=1, slots=1):
    particle = (environments, particles)
    grid = (environments, nodes, phases)
    stencil = (*particle, slots)
    return dict(particle_mass=np.full(particle, 2, dtype), particle_momentum=np.zeros((*particle, 3), dtype),
                grid_mass=np.ones(grid, dtype), grid_momentum=np.zeros((*grid, 3), dtype),
                node_index=np.zeros(stencil, np.int32), weight=np.ones(stencil, dtype),
                particle_valid=np.ones(particle, bool), neighbor_valid=np.ones(stencil, bool),
                region=np.ones(particle, bool), phase_mask=np.ones(grid, bool), drag=8, dt=1)


@pytest.mark.parametrize('drag,dt,fraction', [(0, 1, 0), (2, 0, 0), (3, .25, .5), (3, .5, 1), (64, 1, 1)])
def test_two_masses(dtype, drag, dt, fraction):
    data = reference_scene(dtype)
    data.update(drag=drag, dt=dt)
    data['grid_mass'][:] = 6
    fluid = np.array([3, -6, 0], dtype)
    solid = np.array([-1, 2, 4], dtype)
    data['particle_momentum'][:] = 2 * fluid
    data['grid_momentum'][:] = 6 * solid
    result = sph_mpm_drag(**data)
    center = (fluid + 3 * solid) / 4
    change = fraction * (center - fluid)
    np.testing.assert_array_equal(result.interface_velocity[0, 0], solid)
    np.testing.assert_array_equal(result.relative_velocity[0, 0], solid - fluid)
    np.testing.assert_array_equal(result.particle_impulse[0, 0], 2 * change)
    np.testing.assert_array_equal(result.grid_impulse[0, 0, 0], -2 * change)
    outgoing = result.particle_momentum[0, 0]
    returned = result.grid_momentum[0, 0, 0]
    np.testing.assert_array_equal(outgoing + returned, 2 * fluid + 6 * solid)
    np.testing.assert_array_equal(outgoing, 2 * (fluid + change))
    np.testing.assert_array_equal(returned, 6 * (solid + fraction * (center - solid)))
    assert (outgoing - 2 * fluid) @ (fluid - solid) <= 0


def reference(particle_mass, particle_momentum, grid_mass, grid_momentum, node_index, weight,
              particle_valid, neighbor_valid, region, phase_mask, drag, dt):
    environments, particles = particle_mass.shape
    interface = np.zeros_like(particle_momentum, dtype=float)
    relative = np.zeros_like(interface)
    impulse = np.zeros_like(interface)
    reaction = np.zeros_like(grid_momentum, dtype=float)
    strength = np.broadcast_to(np.asarray(drag, float) * np.asarray(dt, float), (environments,))
    for env in range(environments):
        shares = []
        for particle in range(particles):
            key = env, particle
            row = {}
            shares.append(row)
            if not (region[key] and particle_valid[key] and particle_mass[key] > 0):
                continue
            for slot, node in enumerate(node_index[key]):
                basis = float(weight[key][slot])
                if not neighbor_valid[key][slot] or basis <= 0:
                    continue
                for phase in range(grid_mass.shape[2]):
                    target = env, node, phase
                    if phase_mask[target] and grid_mass[target] > 0:
                        row[target] = row.get(target, 0.) + basis * float(grid_mass[target])
            total = sum(row.values())
            for target in row:
                row[target] /= total
                interface[key] += row[target] * grid_momentum[target].astype(float) / grid_mass[target]
        for particle, row in enumerate(shares):
            if not row:
                continue
            key = env, particle
            relative[key] = interface[key] - particle_momentum[key].astype(float) / particle_mass[key]
            inverse = 1 / float(particle_mass[key])
            for other in shares:
                for target in row.keys() & other.keys():
                    inverse += row[target] * other[target] / float(grid_mass[target])
            impulse[key] = relative[key] * min(strength[env], 1 / inverse)
            for target, fraction in row.items():
                reaction[target] -= fraction * impulse[key]
    return interface, relative, impulse, reaction, particle_momentum + impulse, grid_momentum + reaction


def reference_check(data):
    expected = reference(**data)
    saved = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = sph_mpm_drag(**data)
    for name, original in saved.items():
        np.testing.assert_array_equal(data[name], original)
    ratios = []
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == data['particle_mass'].dtype and actual.shape == target.shape
        if actual.dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
        else:
            error = np.abs(actual.astype(float) - target)
            ratios.append(np.max(error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target))), initial=0))
            np.testing.assert_array_equal(actual[target == 0], 0)
    work = np.sum(result.particle_impulse.astype(float) * expected[1], axis=-1)
    assert np.all(work >= 0)
    for name, change, updated in (('particle_momentum', expected[2], result.particle_momentum),
                                  ('grid_momentum', expected[3], result.grid_momentum)):
        unchanged = np.all(change == 0, axis=-1)
        assert updated[unchanged].tobytes() == data[name][unchanged].tobytes()
    delta = result.particle_momentum.astype(float) - data['particle_momentum']
    returned = result.grid_momentum.astype(float) - data['grid_momentum']
    residual = delta.sum(axis=1) + returned.sum(axis=(1, 2))
    if result.particle_momentum.dtype == np.float32:
        terms = (np.abs(expected[4]) + np.abs(data['particle_momentum'])).sum(axis=1)
        terms += (np.abs(expected[5]) + np.abs(data['grid_momentum'])).sum(axis=(1, 2))
        ratios.append(np.max(np.abs(residual) / (16 * np.finfo(np.float32).eps * (terms + 1)), initial=0))
        assert np.all(np.asarray(ratios) <= 1)
    else:
        np.testing.assert_array_equal(residual, 0)
    return result


@pytest.mark.parametrize('masked', [False, True])
def test_shared_node(dtype, masked):
    data = reference_scene(dtype, particles=3, nodes=3, phases=2, slots=4)
    data['node_index'][:] = [1, 0, 1, -9]
    data['neighbor_valid'][..., -1] = False
    data['weight'][:] = [.25, 1, .75, 3]
    data['region'][0, 2] = False
    data['particle_momentum'][0] = [[4, 2, -8], [-2, 6, 4], [1, 1, 1]]
    data['grid_momentum'][0] = np.arange(18).reshape(3, 2, 3) - 5
    if masked:
        data['phase_mask'][0, 1, 1] = False
        data['grid_mass'][0, 0, 0] = 0
        data['drag'] = .25
    result = reference_check(data)
    assert np.any(result.grid_impulse)
    np.testing.assert_array_equal(result.particle_impulse[0, 2], 0)


def test_partial_overlap(dtype):
    data = reference_scene(dtype, particles=2, nodes=3, phases=2, slots=2)
    data['node_index'][0] = [[0, 1], [1, 2]]
    data['grid_mass'][0] = [[2, 1], [1, 2], [4, 1]]
    data['weight'][0] = [[3, 1], [1, .25]]
    data['phase_mask'][0] = [[False, True], [True, False], [True, False]]
    data['particle_momentum'][0] = [[4, 2, -8], [-2, 6, 4]]
    data['grid_momentum'][0] = np.arange(18).reshape(3, 2, 3) - 5
    data['drag'] = .125
    reference_check(data)


def test_shared_limit(dtype):
    data = reference_scene(dtype, particles=3)
    data['grid_mass'][:] = 2
    data['grid_momentum'][:] = [8, -16, 4]
    result = reference_check(data)
    for field in (result.particle_momentum, result.grid_momentum):
        np.testing.assert_array_equal(field.reshape(-1, 3), np.tile([2, -4, 1], (field.size // 3, 1)))


def test_comoving(dtype):
    data = reference_scene(dtype, nodes=2, phases=2, slots=2)
    data['node_index'][:] = [0, 1]
    data['weight'][:] = [.35, .8]
    data['grid_mass'][:] = [[1, 3], [2, 7]]
    velocity = np.array([3, -2, 1], dtype)
    data['particle_momentum'][:] = 2 * velocity
    data['grid_momentum'][:] = data['grid_mass'][..., None] * velocity
    result = sph_mpm_drag(**data)
    if dtype == np.float32:
        error = np.abs(result.interface_velocity.astype(float) - velocity)
        ratio = np.max(error / (16 * np.finfo(dtype).eps * (1 + np.abs(velocity))))
        assert ratio <= 1
    else:
        np.testing.assert_array_equal(result.interface_velocity[0, 0], velocity)
    for field in result[1:4]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.particle_momentum, data['particle_momentum'])
    np.testing.assert_array_equal(result.grid_momentum, data['grid_momentum'])


@pytest.mark.parametrize('field,value', [('region', False), ('particle_valid', False), ('phase_mask', False),
                                         ('neighbor_valid', False), ('weight', 0), ('weight', -1),
                                         ('particle_mass', 0), ('particle_mass', np.inf), ('grid_mass', -1),
                                         ('grid_mass', np.nan), ('grid_mass', 0)])
def test_no_support(dtype, field, value):
    data = reference_scene(dtype)
    data[field][:] = value
    data['particle_momentum'][:] = [-0., 1, -2]
    data['grid_momentum'][:] = [4, -0., 5]
    result = sph_mpm_drag(**data)
    for diagnostic in result[:4]:
        np.testing.assert_array_equal(diagnostic, 0)
    assert result.particle_momentum.tobytes() == data['particle_momentum'].tobytes()
    assert result.grid_momentum.tobytes() == data['grid_momentum'].tobytes()


@pytest.mark.parametrize('axis', ['particles', 'slots', 'nodes', 'phases'])
def test_empty(dtype, axis):
    data = reference_scene(dtype, **{axis: 0})
    data['neighbor_valid'][:] = False
    reference_check(data)


def test_two_steps():
    rng = np.random.default_rng(2101)
    data = reference_scene(np.float32, 129, 5, 7, 3, 6)
    for name in ('particle_mass', 'grid_mass', 'weight'):
        data[name][:] = rng.uniform(.25, 2, data[name].shape)
    for name in ('particle_momentum', 'grid_momentum'):
        data[name][:] = rng.uniform(-2, 2, data[name].shape)
    for name in ('region', 'phase_mask', 'neighbor_valid', 'particle_valid'):
        data[name][:] = rng.random(data[name].shape) > .15
    data['node_index'][:] = rng.integers(0, 7, data['node_index'].shape)
    data['grid_mass'][::3, 1, 0] = 0
    data['dt'] = np.linspace(0, 1, 129, dtype=np.float32)
    data['drag'] = np.linspace(3, .25, 129, dtype=np.float32)
    first = reference_check(data)
    data.update(particle_momentum=first.particle_momentum, grid_momentum=first.grid_momentum)
    data['node_index'][:] = (data['node_index'] + 1) % 7
    data['phase_mask'][:, 2, :] = False
    second = reference_check(data)
    assert np.any(second.grid_momentum != first.grid_momentum)


@pytest.mark.parametrize('field,value,error', [('drag', -1, ValueError), ('dt', np.inf, ValueError),
                                              ('node_index', -1, IndexError), ('node_index', 1, IndexError)])
def test_bad_input(field, value, error):
    data = reference_scene(np.float32)
    if field == 'node_index':
        data[field][:] = value
    else:
        data[field] = value
    with pytest.raises(error):
        sph_mpm_drag(**data)


def test_reference_subnormal_node_mass():
    """A node-phase of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): it
    takes no share of the drag. The reference had given it a subnormal share of the reaction; the kernel had
    multiplied its momentum by a reciprocal that overflows (inf and NaN impulses for every particle on it). The
    simulator case 'subnormal' checks the device (2026-12-28)."""
    data = scene('subnormal')
    result = sph_mpm_drag(**{name: value for name, value in vars(data).items() if name != 'nenv'})
    np.testing.assert_array_equal(result.grid_impulse[:, 1, 0], 0)
    np.testing.assert_array_equal(result.grid_momentum[:, 1, 0], data.grid_momentum[:, 1, 0])
    assert np.any(result.particle_impulse)
    for field in result:
        assert np.isfinite(field).all()


def test_reference_subnormal_particle():
    """A particle of mass at or below the smallest normal float32 is empty, and one whose total sum(w M) is has no
    support (``mpm_grid_update.static.held``): both keep their momentum with zero diagnostics. The kernel's
    reciprocals of that mass and that total overflowed (an infinite particle velocity and relative velocity, NaN
    shares); the reference had divided and stayed finite. The simulator case 'subnormal_particle' checks the device
    (2026-12-28)."""
    data = scene('subnormal_particle')
    result = sph_mpm_drag(**{name: value for name, value in vars(data).items() if name != 'nenv'})
    for name in ('interface_velocity', 'relative_velocity', 'particle_impulse'):
        np.testing.assert_array_equal(getattr(result, name)[:, :2], 0)
    np.testing.assert_array_equal(result.particle_momentum[:, :2], data.particle_momentum[:, :2])
    assert np.any(result.particle_impulse[:, 2])
    for field in result:
        assert np.isfinite(field).all()
