"""Independent impulse, virtual work and moment balances for boundary reactions.

The kernel cases run the boundary-reaction accounts against both NKI and compiler-side execution.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_boundary_reactions.reference import Reactions, mpm_boundary_reactions
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.material.mpm_multimaterial.reference import mpm_multimaterial
from neuron_sim.mpm.domain.mpm_phase_exchange.reference import mpm_phase_exchange


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array(values, kind)[None], count, axis=0)

    before = batch([[[2, 3, 1], [0, -1, 4], [1, 1, 1]], [[1, 4, 0], [2, 1, -1], [1, 1, 1]]])
    after = batch([[[1, 4, 0], [2, 1, -1], [1, 1, 1]], [[0, 2, 3], [2, 1, -1], [0, 2, -3]]])
    after[:, 1, 2, 0] += np.arange(count, dtype=dtype) / 8
    material = batch([2, 1, 2, 0], int)
    material[:, 0] = np.arange(count) % 3
    return dict(
        position=batch([[1, 2, 3], [-1, 2, 0], [0, 3, -2]]), grid_mass=batch([4, 4, 2]),
        before=before, after=after, dt=0.25, reference=batch([[2, 0, -1], [1, -1, 2]]),
        wall_velocity=batch([[[0, 2, 1], [1, 3, -1], [1, 1, 0]], [[1, 0, 2], [1, -1, 2], [-2, 1, 3]]]),
        mass=batch([4, 2, 2, 2]), material=material, nmaterial=4,
        node_index=batch([[0, 0, 1], [0, 2, -1], [1, 2, -1], [0, 1, -1]], int),
        weight=batch([[0.25, 0.25, 0.5], [0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, 0.5, 0]]),
        particle_valid=np.ones((count, 4), bool), neighbor_valid=np.ones((count, 4, 3), bool),
    )


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('moving', [False, True])
def test_direct_and_particle_ledgers(dtype, count, moving):
    data = scene(dtype, count)
    if not moving:
        data['wall_velocity'].fill(0)
    result = mpm_boundary_reactions(**data)
    assert all(field.dtype == dtype for field in result)
    delta = data['after'].astype(float) - data['before']
    direct = data['grid_mass'][:, None, :, None] * delta
    assert_array_equal(result.node_impulse, direct)
    assert_array_equal(result.reaction_impulse, -direct.sum(axis=2))
    assert_array_equal(result.force, -direct.sum(axis=2) / data['dt'])
    assert_array_equal(result.unassigned_impulse, 0)
    assert_array_equal(result.unassigned_power, 0)
    particles = np.zeros((count, 2, 4, 3))
    power = np.zeros((count, 2, 4))
    materials = np.zeros_like(particles)
    by_material = np.zeros_like(power)
    torque = np.zeros((count, 2, 3))
    for env, boundary, particle in np.ndindex(power.shape):
        for slot, node in enumerate(data['node_index'][env, particle]):
            if node < 0:
                continue
            amount = float(data['mass'][env, particle]) * float(data['weight'][env, particle, slot])
            change = amount * delta[env, boundary, node]
            particles[env, boundary, particle] += change
            power[env, boundary, particle] += change @ data['wall_velocity'][env, boundary, node] / data['dt']
            lever = data['position'][env, node] - data['reference'][env, boundary]
            torque[env, boundary] += np.cross(change, lever) / data['dt']
        phase = data['material'][env, particle]
        materials[env, boundary, phase] += particles[env, boundary, particle]
        by_material[env, boundary, phase] += power[env, boundary, particle]
    assert_array_equal(result.particle_impulse, particles)
    assert_array_equal(result.particle_power, power)
    assert_array_equal(result.material_impulse, materials)
    assert_array_equal(result.material_power, by_material)
    assert_array_equal(result.torque, torque)
    assert_array_equal(result.power, -power.sum(axis=2))
    assert_array_equal(particles.sum(axis=2), direct.sum(axis=2))


def test_transport_and_rigid_wall_work(dtype):
    data = scene(dtype)
    spin = np.array([2, -1, 3], dtype)
    translation = np.array([-1, 3, 1], dtype)
    radius = data['position'][:, None] - data['reference'][:, :, None]
    data['wall_velocity'] = translation + np.cross(spin, radius)
    original = mpm_boundary_reactions(**data)
    assert_array_equal(original.power, original.force @ translation + original.torque @ spin)
    shift = np.array([3, 5, -1], dtype)
    data['reference'] += shift
    moved = mpm_boundary_reactions(**data)
    assert_array_equal(moved.torque, original.torque - np.cross(shift, original.force))
    assert_array_equal(moved.power, original.power)


@pytest.mark.parametrize('case', ['empty', 'missing', 'partial', 'excess'])
def test_support(dtype, case):
    data = scene(dtype)
    if case == 'empty':
        data['grid_mass'][:, 0] = 0
        data['before'][:, :, 0] = np.nan
        data['wall_velocity'][:, :, 0] = np.nan
        data['position'][:, 0] = np.nan
    elif case == 'missing':
        data['neighbor_valid'][data['node_index'] == 0] = False
        data['node_index'][~data['neighbor_valid']] = 99
    elif case == 'partial':
        data['particle_valid'][:, 0] = False
        data['material'][:, 0] = -1
    else:
        data['grid_mass'][:, 0] = 2
    result = mpm_boundary_reactions(**data)
    jump = np.array([[-1, 1, -1], [-1, -2, 3]], dtype)
    lost = dict(empty=0, missing=4, partial=2, excess=0)[case]
    assert_array_equal(result.unassigned_impulse[0, :, 0], lost * jump)
    other = np.array([[2, 2, -5], [0, 0, 0]], dtype)
    assigned = dict(empty=0, missing=0, partial=1, excess=0.5)[case]
    assert_array_equal(result.particle_impulse[0, :, 3], other + assigned * jump)
    if case == 'empty':
        assert_array_equal(result.node_impulse[:, :, 0], 0)
        assert all(np.isfinite(field).all() for field in result)
    for ledger in (result.particle_impulse, result.material_impulse):
        assert_array_equal(ledger.sum(axis=2) + result.unassigned_impulse.sum(axis=2), -result.reaction_impulse)
    for ledger in (result.particle_power, result.material_power):
        assert_array_equal(ledger.sum(axis=2) + result.unassigned_power.sum(axis=2), -result.power)


def test_no_particles(dtype):
    data = scene(dtype)
    for name in ('mass', 'material', 'node_index', 'weight', 'particle_valid', 'neighbor_valid'):
        data[name] = data[name][:, :0]
    result = mpm_boundary_reactions(**data)
    assert result.particle_impulse.shape == (1, 2, 0, 3)
    assert_array_equal(result.material_impulse, 0)
    direct = (data['after'] - data['before']) * data['grid_mass'][:, None, :, None]
    assert_array_equal(result.unassigned_impulse, direct)
    assert_array_equal(result.unassigned_power, (direct * data['wall_velocity']).sum(axis=-1) / data['dt'])


def test_fractional_shares_float32(record_property):
    data = scene(np.float32)
    data['mass'][:] = [1, 2, 4, 0]
    data['material'][:] = [1, 2, 0, -1]
    data['weight'].fill(0)
    data['weight'][:, :, 0] = 1
    data['node_index'][:, :, 0] = [0, 0, 0, -1]
    data['grid_mass'][:] = [7, 0, 0]
    data['dt'] = np.float32(0.3)
    data['after'][:, :, 0] += np.float32(0.17)
    result = mpm_boundary_reactions(**data)
    delta = data['after'][0, :, 0].astype(float) - data['before'][0, :, 0]
    impulse = delta[:, None] * np.array([1, 2, 4, 0])[None, :, None]
    power = (impulse * data['wall_velocity'][0, :, 0, None]).sum(axis=-1) / float(data['dt'])
    force = -7 * delta / float(data['dt'])
    torque = np.cross(data['position'][0, 0] - data['reference'][0], force)
    ratios = []
    for actual, expected in (
        (result.node_impulse[:, :, 0], 7 * delta), (result.reaction_impulse, -7 * delta),
        (result.force, force), (result.torque, torque), (result.power, -power.sum(axis=1)),
        (result.particle_impulse, impulse), (result.particle_power, power),
        (result.material_impulse, impulse[:, [2, 0, 1, 3]]), (result.material_power, power[:, [2, 0, 1, 3]]),
    ):
        assert actual.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratios.append(np.max(np.abs(actual[0].astype(float) - expected) / bound))
    assert_array_equal(result.particle_power[:, :, 3], 0)
    assert_array_equal(result.particle_impulse[:, :, 3], 0)
    record_property('max_ratio', float(max(ratios)))
    assert max(ratios) <= 1


def test_sequential_planes(dtype):
    data = scene(dtype)
    normal = np.eye(3, dtype=dtype)[:2]
    wall = np.array([[1, 0, 0], [0, -1, 0]], dtype)
    velocity = np.array([[[-2, -3, 1], [2, -4, 0], [-1, 1, 3]]], dtype)
    momentum = velocity * data['grid_mass'][..., None]

    def project(enabled):
        return mpm_grid_boundary(data['position'], data['grid_mass'], momentum, normal * 0, normal,
                                 wall, dtype(5), dtype(0), np.array(enabled))

    middle = project([True, False])[1]
    _, final, impulse, reaction = project([True, True])
    data.update(before=np.stack([velocity, middle], 1), after=np.stack([middle, final], 1),
                wall_velocity=wall[:, None])
    result = mpm_boundary_reactions(**data)
    assert_array_equal(result.node_impulse.sum(axis=1), impulse)
    assert_array_equal(result.reaction_impulse, reaction)
    assert_array_equal(result.power, (reaction * wall).sum(axis=-1) / data['dt'])


def test_internal_exchange_only(dtype):
    data = scene(dtype)
    data['material'][:] = [0, 1, 0, 1]
    velocity = np.array([[[2, 0, 0], [-2, 0, 0], [2, 0, 0], [-2, 0, 0]]], dtype)
    normal = np.broadcast_to(np.array([1, 0, 0], dtype), (3, 3))
    slots = data['material'], data['node_index'], data['weight']
    masks = data['particle_valid'], data['neighbor_valid']
    mass, incoming, transfer, _, _ = mpm_multimaterial(data['mass'], velocity, *slots, normal, 0, *masks)
    gradient = np.zeros_like(incoming)
    gradient[:, :, 1, 0] = mass[:, :, 1]
    corrected, exchange, _, _ = mpm_phase_exchange(mass, incoming, gradient, 0, *slots, *masks)
    assert np.any(exchange)
    assert_array_equal(transfer, exchange)
    data.update(before=incoming.sum(axis=2)[:, None] / data['grid_mass'][:, None, :, None],
                after=corrected.sum(axis=2)[:, None] / data['grid_mass'][:, None, :, None],
                reference=np.zeros(3, dtype), wall_velocity=np.ones(3, dtype))
    for field in mpm_boundary_reactions(**data):
        assert_array_equal(field, 0)


@pytest.mark.parametrize('field', ['material', 'node_index'])
def test_active_index(dtype, field):
    data = scene(dtype)
    data[field].flat[0] = -1
    with pytest.raises(IndexError):
        mpm_boundary_reactions(**data)


@pytest.mark.parametrize('step', [0, -1, np.inf, np.nan])
def test_invalid_step(dtype, step):
    data = scene(dtype)
    data['dt'] = step
    with pytest.raises(ValueError, match='dt'):
        mpm_boundary_reactions(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path_factory):
    if request.param == 'nki':
        return lambda program, args: program.simulate_batch(*args)
    from tests.support.compiled import compile_trn2

    def compiled(program, args):
        folder = tmp_path_factory.mktemp('reactions')
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _scene(count=7):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    before = batch([[[1, -2, 3], [0, 1, 1], [3, -1, 0]], [[2, 0, 1], [1, -2, 0], [0, -1, 3]]])
    after = batch([[[2, 0, 1], [1, -2, 0], [0, -1, 3]], [[-1, 2, 1], [1, -2, 0], [1, 0, 1]]])
    after[:, 1, 0, 2] += np.arange(count, dtype=np.float32) / 64
    material = batch([0, 1, 2, 0], np.int32)
    material[:, 3] = np.arange(count) % 3
    return dict(position=batch([[2, 1, -1], [1, 3, 0], [-1, 0, 2]]), grid_mass=batch([4, 2, 2]),
                before=before, after=after, reference=batch([[0, 1, 0], [1, -1, 2]]), dt=np.float32(.25),
                wall_velocity=batch([[[1, 0, 2], [-1, 1, 0], [1, 1, 3]], [[0, 1, 2], [1, 0, 1], [2, 1, -1]]]),
                mass=batch([2, 2, 2, 2]), material=material, nmaterial=3,
                node_index=batch([[0, 1], [0, 2], [1, 2], [0, 0]], np.int32),
                weight=batch([[.5, .5], [.5, .5], [.5, .5], [.25, .75]]),
                particle_valid=np.ones((count, 4), bool), neighbor_valid=np.ones((count, 4, 2), bool))


def _program(data, group=1):
    from neuron_sim.mpm.domain.mpm_boundary_reactions.kernel import build

    return build(G=group, nnode=data['grid_mass'].shape[1], nboundary=data['before'].shape[1],
                 nparticle=data['mass'].shape[1], nneighbor=data['weight'].shape[2], nmaterial=data['nmaterial'])


def _check(launch, program, data):
    from neuron_sim.mpm.domain.mpm_boundary_reactions.kernel import BINDING

    count = len(data['before'])
    ports = SimpleNamespace(nenv=count, **data)
    batches = [launch(program, args) for args in program.batches(ports)]
    assert len(batches) == (count + 128 * program.G - 1) // (128 * program.G)
    expected = mpm_boundary_reactions(**data)
    assert program.writes == Reactions._fields == BINDING.writes
    actual = []
    for name, chunks, reference in zip(program.writes, zip(*batches, strict=True), expected, strict=True):
        value = np.concatenate(chunks).reshape(-1, *reference.shape[1:])[:count]
        assert value.dtype == reference.dtype == np.float32
        error = abs(value.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (abs(reference.astype(float)) + 1)
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], reference[worst])
        actual.append(value)
    return Reactions(*actual)


def _subnormal(data, grid_mass):
    """Particles 1 and 2 reach node 2 through weights of 2**-140 only: a particle support of 2**-138 kg there, below
    the smallest normal float32, as is the node's grid mass (2**-135 kg, or 0)."""
    data['grid_mass'][:, 2] = grid_mass
    data['weight'][:, 1, 1] = data['weight'][:, 2, 1] = 2.**-140
    return data


@pytest.mark.parametrize('grid_mass', [2.**-135, 0.])
def test_reference_subnormal_support(grid_mass):
    """A node whose larger of grid mass and particle support is at or below the smallest normal float32 divides
    its shares by 1 (``mpm_grid_update.static.held``). The kernel multiplied by its reciprocal, which overflows: NaN
    particle impulses, also where the grid mass is 0 (test_accounts 'subnormal*' check the device, 2026-12-28)."""
    result = mpm_boundary_reactions(**_subnormal(_scene(), grid_mass))
    for field in result:
        assert np.isfinite(field).all()


@pytest.mark.parametrize('case', ['shared', 'stationary', 'translation', 'empty', 'unloaded', 'missing',
                                  'partial', 'excess', 'disabled', 'fractional', 'internal', 'tail', 'grouped',
                                  'subnormal', 'subnormal_support'])
def test_accounts(launch, case):
    data = _scene(129 if case in ('tail', 'grouped') else 7)
    if case == 'stationary':
        data['wall_velocity'] = np.zeros(3, np.float32)
    elif case == 'translation':
        data['wall_velocity'] = data['wall_velocity'][:, :, :1]
        data['reference'] = np.zeros(3, np.float32)
    elif case == 'empty':
        data['grid_mass'][:, :2] = [0, -1]
        data['before'][:, :, :2] = np.nan
        data['position'][:, :2] = np.nan
        data['wall_velocity'][:, :, :2] = np.nan
    elif case == 'unloaded':
        data['wall_velocity'][:, 1, 1] = np.nan
    elif case == 'missing':
        data['neighbor_valid'][:] = False
        data['node_index'][:] = 999
    elif case == 'partial':
        data['particle_valid'][:, 1] = False
        data['material'][:, 1] = -1
        data['weight'][:, 1] = np.inf
    elif case == 'excess':
        data['grid_mass'][:] = [1, 1.5, .25]
    elif case == 'disabled':
        data['mass'][:, 1:] = [0, -1, np.nan]
        data['material'][:, 1:] = -2
        data['weight'][:, 0] = [-1, np.nan]
        data['node_index'][:, 0] = -1
        data['neighbor_valid'][:, 0, 1] = False
    elif case == 'fractional':
        rng = np.random.default_rng(175)
        data['dt'] = np.float32(.73)
        for name in ('mass', 'weight', 'grid_mass', 'position', 'before', 'after', 'wall_velocity'):
            data[name][:] = rng.uniform(.05, 1.6, data[name].shape)
        data['node_index'][:] = rng.integers(3, size=data['node_index'].shape)
    elif case in ('subnormal', 'subnormal_support'):
        _subnormal(data, 2.**-135 if case == 'subnormal' else 0.)
    elif case == 'internal':
        phases = np.stack((data['before'] + 2, data['before'] - 2), axis=-2)
        exchanged = phases + np.array([[-1, 2, 1], [1, -2, -1]], np.float32)
        assert np.all(exchanged != phases)
        data['before'], data['after'] = phases.mean(axis=-2), exchanged.mean(axis=-2)
    result = _check(launch, _program(data, 2 if case == 'grouped' else 1), data)
    if case == 'internal':
        for field in result:
            np.testing.assert_array_equal(field, 0)
    elif case in ('disabled', 'missing'):
        np.testing.assert_array_equal(result.unassigned_impulse, result.node_impulse)
        for field in (result.material_impulse, result.material_power, result.particle_impulse, result.particle_power):
            np.testing.assert_array_equal(field, 0)
    elif case == 'empty':
        np.testing.assert_array_equal(result.node_impulse[:, :, :2], 0)
    elif case == 'stationary':
        np.testing.assert_array_equal(result.power, 0)
    elif case == 'shared':
        np.testing.assert_array_equal(result.node_impulse[0, 0, 0], [4, 8, -8])
        np.testing.assert_array_equal(result.particle_impulse[0, 0, 3], [2, 4, -4])


def test_reassign(launch):
    data = _scene()
    program = _program(data)
    original = _check(launch, program, data)
    data['material'][3] = 2
    moved = _check(launch, program, data)
    for name in original._fields:
        changed = (getattr(original, name) != getattr(moved, name)).reshape(7, -1).any(axis=1)
        if name.startswith('material_'):
            np.testing.assert_array_equal(changed, np.arange(7) == 3)
            np.testing.assert_array_equal(getattr(moved, name)[3, :, :2], 0)
        else:
            assert not changed.any()


def test_reference_shift(launch):
    data = _scene(1)
    program = _program(data)
    original = _check(launch, program, data)
    shift = np.array([3, 1, -2], np.float32)
    data['reference'] += shift
    moved = _check(launch, program, data)
    np.testing.assert_array_equal(moved.torque, original.torque - np.cross(shift, original.force))
    np.testing.assert_array_equal(moved.power, original.power)


def test_single_contact(launch):
    data = _scene(1)
    for name in ('before', 'after', 'wall_velocity'):
        data[name] = data[name][:, :1, :1]
    for name in ('grid_mass', 'position', 'reference', 'mass', 'material', 'particle_valid'):
        data[name] = data[name][:, :1]
    for name in ('node_index', 'weight', 'neighbor_valid'):
        data[name] = data[name][:, :1, :1]
    data['nmaterial'] = 1
    result = _check(launch, _program(data), data)
    np.testing.assert_array_equal(result.force[0, 0], [-16, -32, 32])
    np.testing.assert_array_equal(result.power[0, 0], 48)
    np.testing.assert_array_equal(result.unassigned_power[0, 0, 0], -36)


@pytest.mark.simulator
@pytest.mark.parametrize('name,invalid,exception', [('dt', 0, ValueError), ('node_index', -1, IndexError),
                                                    ('material', 3, IndexError)])
def test_invalid_port(name, invalid, exception):
    data = _scene(1)
    program = _program(data)
    if name == 'dt':
        data[name] = invalid
    else:
        data[name].flat[0] = invalid
    with pytest.raises(exception, match=name.split('_')[0]):
        next(program.batches(SimpleNamespace(nenv=1, **data)))
