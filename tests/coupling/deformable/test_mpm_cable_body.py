"""Replay every output on both NKI and the compiled trn2 program.

Independent dense-grid quadrature and rigid endpoint replay.
"""

from dataclasses import replace
from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_cable_body import reference
from neuron_sim.coupling.deformable.mpm_cable_body import reference as mpm_cable_body


def scene(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray([values], dtype), count, axis=0)

    state = dict(
        position=batch([[.9375, 1, .875], [1.75, .875, 1.125]]), mass=batch([2, 3]),
        velocity=batch([[.75, -.25, .125], [-.5, .375, .25]]), valid=batch([True, True], bool),
        origin=(0., 0., 0.), spacing=1., grid_shape=(4, 3, 3), dt=batch(.125),
        cable_position=batch([[9, 8, 7], [1.4375, 1., 1.], [1.875, .875, 1.125]]),
        cable_velocity=batch([[8, 7, 6], [.125, -.25, .25], [-.125, .25, -.125]]),
        inv_mass=batch([1, .5, 2]), fixed=batch([False, False, False], bool),
        edges=np.array([[0, 1], [1, 2]]), rest_length=batch([.5, .375]), stiffness=batch([2, 3]),
        damping=batch([.25, .5]), sample_edge=np.array([0, 1, 1]), coordinate=batch([.625, .25, .875]),
        sample_valid=batch([True, True, True], bool), axial_gain=.0625, transverse_gain=.125,
        axial_limit=.01, transverse_limit=.04, body_id=batch([0, -1, -1], np.int32),
        anchor=batch([[.125, 0, 0], [0, 0, 0], [0, .125, 0]]), xpos=batch([[.875, .875, 1]]),
        xquat=batch([[.5, .5, .5, .5]]), body_velocity=batch([[.25, -.125, .125]]),
        omega=batch([[.125, -.25, .5]]), body_mass=batch([2]), body_fixed=batch([False], bool),
        inertia=np.array([[1, .125, 0], [.125, 2, .25], [0, .25, 3]], np.float32))
    state['mass'][:, 1] += np.arange(count, dtype=np.float32) / 128
    return state


def subnormal_scene(count):
    """Add a particle of 2**-61 kg 2**-12 cells past the half-node (5.5, .5, .5) on every axis: node (7, 2, 2) gets
    quadratic weights 0.5 (2**-12)**2 per axis and a subnormal mass of 2**-136 kg."""
    state = scene(count)
    state['grid_shape'] = (8, 3, 3)
    light = np.repeat(np.array([[[5.5 + 2.**-12, .5 + 2.**-12, .5 + 2.**-12]]], np.float32), count, axis=0)
    state['position'] = np.concatenate([state['position'], light], axis=1)
    speed = np.repeat(np.array([[[.5, -.75, .25]]], np.float32), count, axis=0)
    state['velocity'] = np.concatenate([state['velocity'], speed], axis=1)
    state['mass'] = np.concatenate([state['mass'], np.full((count, 1), 2.**-61, np.float32)], axis=1)
    state['valid'] = np.ones((count, 3), bool)
    return state


def check(actual, expected, path=''):
    assert actual._fields == expected._fields
    worst = (0., '')
    for name in actual._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        if isinstance(target, tuple):
            worst = max(worst, check(value, target, path + name + '.'))
            continue
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        if not target.size:
            continue
        assert np.isfinite(value).all()
        ratio = abs(value.astype(np.float64) - target) / (1 + abs(target.astype(np.float64)))
        ratio /= 16 * np.finfo(np.float32).eps
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (path + name, index, value[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), path + name))
    return worst


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.coupling.deformable.mpm_cable_body import kernel as device

    if request.param == 'nki':
        return lambda kernel, data: device.result(kernel.simulate(data))

    from tests.support import compiled as compiled_support

    from tests.support.chip_probe import resources

    compile_neff = compiled_support._compile_bir_to_neff
    folders = count()

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled_support, '_compile_bir_to_neff', with_stats)

    def compiled(kernel, data):
        chunks = {name: [] for name in kernel.output_names}
        for args in kernel.batches(data):
            folder = tmp_path / str(next(folders))
            folder.mkdir()
            neff, outputs = compiled_support.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                                          artifacts_dir=str(folder))
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert stats['sbuf_bytes_per_partition'] <= 212984
            for name, tile in zip(kernel.output_names, outputs, strict=True):
                chunks[name].append(tile.reshape(128 * kernel.G, *getattr(data, name).shape[1:]))
        values = {}
        for name, batches in chunks.items():
            physical = np.concatenate(batches)
            padding = physical[data.nenv:]
            np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
            values[name] = physical[:data.nenv]
        return device.result(data.replace(**values))

    return compiled


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', [
    ('shared', 1), ('reverse', 7), ('empty', 1), ('fixed', 7), ('coincident', 1),
    ('dual', 7), ('isolated', 129), ('crossing', 7), ('zero_grid', 1), ('two_bodies', 7), ('still', 1),
    ('subnormal', 7),
])
def test_step(launch, case, count):
    from neuron_sim.coupling.deformable.mpm_cable_body import kernel as device

    state = subnormal_scene(count) if case == 'subnormal' else scene(count)
    if case == 'zero_grid':
        state['grid_shape'] = (0, 3, 3)
    elif case == 'still':
        for name in ('velocity', 'cable_velocity', 'body_velocity', 'omega'):
            state[name].fill(0)
    elif case == 'two_bodies':
        for name in ('body_mass', 'xpos', 'body_fixed', 'xquat', 'body_velocity', 'omega'):
            state[name] = np.repeat(state[name], 2, axis=1)
        state['body_id'][:, 2] = 1
        state['xpos'][:, 1, 0] = 2.
        state['body_velocity'][:, 1] *= -1
        state['body_fixed'][1::2, 1] = True
        state.update(origin=(-.25, -.5, 0.), spacing=(.75, 1., .5), grid_shape=(5, 4, 5))
    elif case == 'reverse':
        for name in ('velocity', 'cable_velocity', 'body_velocity', 'omega'):
            state[name][1::2] *= -1
        state['position'][:, 0, 0] = -.25
        state['axial_limit'] = state['transverse_limit'] = np.inf
    elif case == 'empty':
        state['valid'][:, 0] = False
        state['mass'][:, 1] = 0
    elif case == 'fixed':
        state['body_fixed'][::2] = True
        state['body_mass'][1::2] = 0
        state['fixed'][:, 1] = True
        state['inv_mass'][:, 2] = 0
    elif case == 'coincident':
        state['cable_position'][:, 2] = state['cable_position'][:, 1]
        state['sample_valid'][:, 0] = False
    elif case == 'dual':
        state['body_id'][:, 2] = 0
        state['body_id'][1::2, 0] = -1
        state['cable_position'][:, 0] = [.75, .75, 1]
    elif case == 'isolated':
        state['valid'][::3, 1] = False
        state['sample_valid'][:] = False
        state['sample_valid'][np.arange(count), np.arange(count) % 3] = True
        state['body_velocity'][-1, 0] = [-.75, .125, .25]
        state['mass'][-1, 0] = .375
    elif case == 'crossing':
        state['sample_valid'][:, 1:] = False
        state['coordinate'][:, 0] = 1
        state['cable_velocity'][:, 1, 0] = 1.5
        state['velocity'][:, 1, 0] = -1.25

    model, data = device.prepare(**state)
    kernel = device.build(model)
    for frame in range(2 if case == 'crossing' else 1):
        actual = launch(kernel, data)
        expected = reference.run(**state)
        check(actual, expected)
        if case == 'shared':
            assert np.all(np.linalg.norm(actual.sample_impulse, axis=-1) > 0)
            assert np.count_nonzero(actual.grid_mass) > 27
            assert np.any(actual.body_torque)
        elif case in ('empty', 'coincident', 'zero_grid', 'still'):
            for name in ('sample_impulse', 'grid_impulse', 'node_impulse', 'material_velocity'):
                np.testing.assert_array_equal(getattr(actual, name), 0)
            np.testing.assert_array_equal(actual.grid_velocity, actual.free_velocity)
            if case == 'empty':
                np.testing.assert_array_equal(actual.particle_position, state['position'])
        elif case == 'fixed':
            for name in ('inv_mass', 'inv_inertia', 'velocity', 'omega', 'xpos', 'xquat'):
                np.testing.assert_array_equal(getattr(actual.body, name), getattr(expected.body, name))
            for name in ('position', 'velocity'):
                np.testing.assert_array_equal(getattr(actual.cable, name), getattr(expected.cable, name))
        elif case == 'isolated':
            np.testing.assert_array_equal(actual.sample_impulse[~state['sample_valid']], 0)
            rows = np.arange(count)
            untouched = np.where(rows % 3 == 0, 2, 0)
            np.testing.assert_array_equal(actual.node_impulse[rows, untouched], 0)
            assert np.all(np.linalg.norm(actual.sample_impulse[state['sample_valid']], axis=-1) > 0)
            assert not np.array_equal(actual.grid_mass[0], actual.grid_mass[-1])
        elif case == 'subnormal':
            node = np.ravel_multi_index((7, 2, 2), state['grid_shape'])
            assert np.all((actual.grid_mass[:, node] > 0) & (actual.grid_mass[:, node] <= np.finfo(np.float32).tiny))
            np.testing.assert_array_equal(actual.free_velocity[:, node], 0)
            assert np.all(np.linalg.norm(actual.sample_impulse, axis=-1) > 0)
        elif case == 'crossing':
            if frame == 0:
                assert np.all(actual.sample_position[:, 0, 0] < 1.5)
                state.update(position=actual.particle_position, velocity=actual.particle_velocity,
                             cable_position=actual.cable.position, cable_velocity=actual.cable.velocity,
                             xpos=actual.body.xpos, xquat=actual.body.xquat,
                             body_velocity=actual.body.velocity, omega=actual.body.omega)
                state['mass'][:, 1] *= .5
                state['sample_valid'][1::2, 2] = True
                state['valid'][1::2, 0] = False
                _, data = device.prepare(**state)
            else:
                assert np.all(actual.sample_position[:, 0, 0] > 1.5)
                assert np.any(actual.grid_impulse[:, 27:])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(
        position=batch([[-.0625, .125, .0625], [.125, -.125, 0]]), mass=batch([2, 3]),
        velocity=batch([[.5, -.25, .125], [-.25, .375, .25]]), valid=np.ones((count, 2), bool),
        origin=np.array([-1, -2, -1], dtype), spacing=np.array([.5, 1, .5], dtype), grid_shape=(5, 6, 5),
        dt=batch(.125), cable_position=batch([[9, 9, 9], [.0625, .125, 0], [.125, -.125, -.0625]]),
        cable_velocity=batch([[7, 8, 9], [.125, -.25, .25], [-.125, .25, -.125]]),
        inv_mass=batch([1, .5, 2]), fixed=np.zeros((count, 3), bool), edges=np.array([[0, 1], [1, 2]]),
        rest_length=np.array([.1875, .25], dtype), stiffness=np.array([2, 3], dtype),
        damping=np.array([.25, .5], dtype), sample_edge=np.array([0, 0, 1, 1]),
        coordinate=batch([.25, .75, .375, 1]), sample_valid=np.ones((count, 4), bool),
        axial_gain=dtype(.0625), transverse_gain=dtype(.125), axial_limit=dtype(.01), transverse_limit=dtype(.04),
        body_id=np.tile([0, -1, -1], (count, 1)), anchor=batch([[.125, 0, 0], [0, 0, 0], [0, .125, 0]]),
        xpos=batch([[-.125, -.125, .0625]]), xquat=batch([[.5, .5, .5, .5]]),
        body_velocity=batch([[.25, -.125, .125]]), omega=batch([[.125, -.25, .5]]),
        body_mass=batch([2]), inertia=np.diag(np.array([1, 2, 3], dtype)), body_fixed=np.zeros((count, 1), bool))


def weights(data, points):
    grid = np.indices(data['grid_shape']).reshape(3, -1).T
    distance = abs((points[:, None] - data['origin']) / data['spacing'] - grid)
    return np.where(distance < .5, .75 - distance**2, .5 * np.maximum(1.5 - distance, 0)**2).prod(axis=2)


def rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def reference_reference(data, env):
    def row(name):
        return data[name][env].astype(np.float64)

    dt = row('dt')
    particle = row('position')
    basis = weights(data, particle)
    basis[~data['valid'][env] | (row('mass') <= 0)] = 0
    amounts = basis.T * row('mass')
    mass = amounts.sum(axis=1)
    momentum = amounts @ row('velocity')
    occupied = mass > 0
    free = np.zeros_like(momentum)
    free[occupied] = momentum[occupied] / mass[occupied, None]
    points, speeds = row('cable_position'), row('cable_velocity')
    center, quat, linear, spin = (row(name)[0] for name in ('xpos', 'xquat', 'body_velocity', 'omega'))
    bound = data['body_id'][env] == 0
    constrained = bound | data['fixed'][env] | (row('inv_mass') == 0)

    def bind():
        arms = row('anchor')[bound] @ rotation(quat).T
        points[bound] = center + arms
        speeds[bound] = linear + np.cross(spin, arms)
        return arms

    arms = bind()
    incidence = np.zeros((len(data['sample_edge']), len(points)))
    for sample, edge in enumerate(data['sample_edge']):
        fraction = row('coordinate')[sample]
        incidence[sample, data['edges'][edge]] = [1 - fraction, fraction]
    samples, motion = incidence @ points, incidence @ speeds
    shares = weights(data, samples)
    shares[:, ~occupied] = 0
    shares[~data['sample_valid'][env]] = 0
    impulse = np.zeros_like(samples)
    tension = np.zeros(len(data['edges']))
    forces = np.zeros_like(points)
    terms = np.zeros_like(points)
    tension_terms = np.zeros_like(tension)
    for edge, (start, end) in enumerate(data['edges']):
        delta = points[end] - points[start]
        length = np.linalg.norm(delta)
        if not length:
            shares[data['sample_edge'] == edge] = 0
            continue
        direction = delta / length
        elastic = data['stiffness'][edge] * (length - data['rest_length'][edge])
        viscous = data['damping'][edge] * ((speeds[end] - speeds[start]) @ direction)
        tension[edge] = elastic + viscous
        tension_terms[edge] = abs(elastic) + abs(viscous)
        force = direction * tension[edge]
        forces[start] += force
        forces[end] -= force
        terms[[start, end]] += abs(force)
        for sample in np.flatnonzero(data['sample_edge'] == edge):
            total = shares[sample].sum()
            if not total:
                continue
            shares[sample] /= total
            slip = shares[sample] @ free - motion[sample]
            transverse = np.cross(direction, np.cross(slip, direction))
            for name, part in [('axial', slip - transverse), ('transverse', transverse)]:
                drag = part * data[name + '_gain']
                size = np.linalg.norm(drag)
                if size > data[name + '_limit']:
                    drag *= data[name + '_limit'] / size
                impulse[sample] += drag
    grid_impulse = -shares.T @ impulse
    node_impulse = incidence.T @ impulse
    updated = np.zeros_like(free)
    updated[occupied] = (momentum + grid_impulse)[occupied] / mass[occupied, None]
    recovered = basis @ updated
    forces += node_impulse / dt
    terms += abs(node_impulse / dt)
    reaction = np.where(constrained[:, None], -forces, 0)
    speeds += (forces + reaction) * dt * row('inv_mass')[:, None]
    points[~constrained] += dt * speeds[~constrained]
    load = forces[bound].sum(axis=0)
    moments = np.cross(arms, forces[bound])
    torque = moments.sum(axis=0)
    if not data['body_fixed'][env, 0]:
        frame = rotation(quat)
        local = frame.T @ spin
        inertia = data['inertia'].astype(float)
        rhs = frame.T @ torque - np.cross(local, inertia @ local)
        spin += dt * (frame @ np.linalg.solve(inertia, rhs))
        linear += dt * load / row('body_mass')[0]
        center += dt * linear
        mujoco.mju_quatIntegrate(quat, frame.T @ spin, dt)
    bind()
    expected = dict(grid_mass=mass, grid_momentum=momentum, free_velocity=free, grid_impulse=grid_impulse,
                    grid_velocity=updated, sample_position=samples, sample_velocity=motion,
                    material_velocity=shares @ free, sample_impulse=impulse, node_impulse=node_impulse,
                    particle_velocity=recovered, particle_position=particle + dt * recovered,
                    tension=tension, node_force=forces, reaction=reaction, position=points, velocity=speeds,
                    body_force=load[None], body_torque=torque[None], xpos=center[None], xquat=quat[None],
                    body_velocity=linear[None], omega=spin[None])
    scales = dict(node_force=terms, reaction=np.where(constrained[:, None], terms, 0), tension=tension_terms,
                  body_force=abs(forces[bound]).sum(axis=0)[None], body_torque=abs(moments).sum(axis=0)[None],
                  grid_impulse=shares.T @ abs(impulse), node_impulse=incidence.T @ abs(impulse),
                  grid_momentum=amounts @ abs(row('velocity')))
    return expected, scales


def reference_check(data, result, step=1):
    dtype = data['position'].dtype
    fields = result._asdict()
    body = fields.pop('body')
    fields.update(fields.pop('cable')._asdict(), xpos=body.xpos, xquat=body.xquat,
                  body_velocity=body.velocity, omega=body.omega)
    worst = (0, '')
    for env in range(len(data['mass'])):
        expected, scales = reference_reference(data, env)
        for name, actual in fields.items():
            target = expected[name]
            assert actual.dtype == dtype and actual[env].shape == target.shape
            scale = scales.get(name, abs(target))
            bound = 16 * np.finfo(dtype).eps * (1 + scale) * (step if name in scales else 1)
            ratio = (abs(actual[env].astype(float) - target) / bound).max(initial=0)
            assert ratio <= 1, (env, name, ratio)
            worst = max(worst, (float(ratio), name))
    held = (data['fixed'] | (data['inv_mass'] == 0)) & (data['body_id'] < 0)
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(fields[name][held], data['cable_' + name][held])
    for name in ('xpos', 'xquat', 'body_velocity', 'omega'):
        held_body = data['body_fixed']
        np.testing.assert_array_equal(fields[name][held_body], data[name][held_body])
    inactive = ~data['valid'] | (data['mass'] <= 0)
    np.testing.assert_array_equal(result.particle_position[inactive], data['position'][inactive])
    np.testing.assert_array_equal(result.particle_velocity[inactive], 0)
    np.testing.assert_array_equal(result.sample_impulse[~data['sample_valid']], 0)


@pytest.mark.parametrize('case', ['single', 'polyline', 'shared_body', 'fixed', 'empty', 'clipped', 'collapsed'])
def test_exchange(dtype, case):
    data = reference_scene(dtype)
    if case == 'single':
        for name in ('edges', 'stiffness', 'damping', 'rest_length'):
            data[name] = data[name][:1]
        for name in ('position', 'velocity', 'mass', 'valid'):
            data[name] = data[name][:, :1]
        data['sample_edge'][:] = 0
        data['coordinate'][0, 0] = 0
    elif case == 'shared_body':
        data['body_id'][0, 2] = 0
    elif case == 'fixed':
        data['fixed'][0, 2] = True
        data['body_fixed'][:] = True
    elif case == 'empty':
        data['valid'][:] = False
    elif case == 'clipped':
        data['origin'][0] = 0
        data['position'][0, 1] = 12
    elif case == 'collapsed':
        data['cable_position'][0, 2] = data['cable_position'][0, 1]
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = mpm_cable_body.run(**data)
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value)
    reference_check(data, result)
    if case == 'empty':
        for value in (result.grid_mass, result.sample_impulse, result.node_impulse, result.particle_velocity):
            np.testing.assert_array_equal(value, 0)
        assert np.any(result.body_force)
    if case == 'collapsed':
        np.testing.assert_array_equal(result.sample_impulse[:, 2:], 0)


@pytest.mark.parametrize('count', [1, 129])
def test_deforming_two_steps(dtype, count):
    data = reference_scene(dtype, count)
    data['position'][:, 0, 0] = .21875
    data['velocity'][:, 0, 0] = 1
    env = np.arange(count)
    data['dt'] += (env % 5) / 256
    data['body_velocity'][:, 0, 1] += env / 512
    data['position'][:, 0, 2] -= env / 1024
    data['coordinate'][:, 0] += env / 256
    data['valid'][:, 1] = env % 3 != 1
    data['mass'][env % 7 == 2, 0] = 0
    data['sample_valid'][:, 1] = env % 4 != 2
    data['fixed'][:, 2] = env % 5 == 1
    data['inv_mass'][env % 6 == 3, 1] = 0
    data['body_fixed'][:, 0] = env % 8 == 3
    data['body_id'][env % 9 == 4, 2] = 0
    for step in (1, 2):
        result = mpm_cable_body.run(**data)
        reference_check(data, result, step)
        if step == 1:
            assert result.particle_position[0, 0, 0] > .25
        assert np.any(result.cable.position[:, 1] != data['cable_position'][:, 1])
        data.update(position=result.particle_position, velocity=result.particle_velocity,
                    cable_position=result.cable.position, cable_velocity=result.cable.velocity,
                    xpos=result.body.xpos, xquat=result.body.xquat, body_velocity=result.body.velocity,
                    omega=result.body.omega)


@pytest.mark.parametrize('supported', [False, True])
def test_three_way_balance(dtype, supported):
    data = reference_scene(dtype)
    data['fixed'][0, 2] = supported
    data['inertia'] = np.eye(3, dtype=dtype)
    result = mpm_cable_body.run(**data)
    reference_check(data, result)
    dt = float(data['dt'][0])
    grid = data['origin'] + np.indices(data['grid_shape']).reshape(3, -1).T * data['spacing']
    grid_change = result.grid_mass[0, :, None] * result.grid_velocity[0].astype(float) - result.grid_momentum[0]
    particle_change = data['mass'][0, :, None] * (result.particle_velocity[0].astype(float) - data['velocity'][0])
    cable_change = (result.cable.velocity[0, 1:].astype(float) - data['cable_velocity'][0, 1:])
    cable_change /= data['inv_mass'][0, 1:, None]
    cable_change -= dt * result.cable.reaction[0, 1:].astype(float)
    body_change = 2 * (result.body.velocity[0, 0].astype(float) - data['body_velocity'][0, 0])
    spin_change = result.body.omega[0, 0].astype(float) - data['omega'][0, 0]
    solid = body_change + cable_change.sum(axis=0)
    angular = (np.cross(grid, grid_change).sum(axis=0) + spin_change + np.cross(data['xpos'][0, 0], body_change)
               + np.cross(data['cable_position'][0, 1:], cable_change).sum(axis=0))
    residuals = np.stack([particle_change.sum(axis=0) + solid, grid_change.sum(axis=0) + solid, angular])
    ratio = abs(residuals).max() / (16 * np.finfo(dtype).eps)
    assert ratio <= 1


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): free
    velocity 0. The kernel multiplied its momentum by a reciprocal that overflows and spread the infinite velocity
    to every sample, the cable, the body and the particles; test_step's case 'subnormal' checks the device
    (2026-12-28)."""
    state = subnormal_scene(7)
    result = reference.run(**state)
    node = np.ravel_multi_index((7, 2, 2), state['grid_shape'])
    assert np.all((result.grid_mass[:, node] > 0) & (result.grid_mass[:, node] <= np.finfo(np.float32).tiny))
    np.testing.assert_array_equal(result.free_velocity[:, node], 0)
    np.testing.assert_array_equal(result.grid_velocity[:, node], 0)


@pytest.mark.parametrize('case', ['zero_grid', 'zero_speed', 'no_overlap'])
def test_no_exchange(dtype, case):
    data = reference_scene(dtype)
    if case == 'zero_grid':
        data['grid_shape'] = (0, 4, 3)
    elif case == 'zero_speed':
        for name in ('velocity', 'body_velocity', 'omega', 'cable_velocity'):
            data[name][:] = 0
    else:
        data['cable_position'] += 10
        data['xpos'] += 10
    result = mpm_cable_body.run(**data)
    reference_check(data, result)
    for field in (result.sample_impulse, result.node_impulse, result.grid_impulse):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.grid_velocity, result.free_velocity)
