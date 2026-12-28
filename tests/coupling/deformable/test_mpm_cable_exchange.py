"""Exercise the same exchange cases in NKI and trn2 instruction simulation."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_cable_exchange import static as declaration
from neuron_sim.coupling.deformable.mpm_cable_exchange.reference import TRANSFER_BINDING, Exchange, Transfer, exchange
from neuron_sim.coupling.deformable.mpm_cable_exchange.reference import run as transfer

TINY = np.finfo(np.float32).tiny


def scene(case, count):
    rng = np.random.default_rng(115)

    def batch(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    def random(rows):
        return rng.uniform(-1, 1, (count, rows, 3)).astype(np.float32)

    data = dict(position=random(4), velocity=random(4), inv_mass=batch([1, .5, .25, 2]),
                edges=np.array([[0, 1], [1, 2], [2, 3]]), sample_edge=np.array([1, 0, 2, 0]),
                coordinate=batch([.4, .75, .2, .125]), grid_mass=batch([1.5, 2, .75, 0, 3]),
                grid_velocity=random(5), node_index=batch([[0, 1, 2], [2, 1, 3], [4, 2, 1], [1, 1, 0]], np.int32),
                weight=batch([[.4, .5, .2], [.3, .25, 1], [.5, 2, .75], [.25, .75, .5]]),
                neighbor_valid=np.ones((count, 4, 3), bool), fixed=np.zeros((count, 4), bool),
                sample_valid=np.ones((count, 4), bool), axial_gain=batch([.36, .5, .2, .25]),
                transverse_gain=batch([.2, .1, .3, .4]), axial_limit=batch([3, 2, 3, 1]),
                transverse_limit=batch([2, 3, 1, 2]))
    data['node_index'][1::2, 0] = [4, 0, 4]
    data['coordinate'][2::3, 1] = .1
    if case == 'endpoints':
        data['coordinate'][:] = [1, 0, 1, 1]
    elif case == 'supports':
        data['fixed'][:, 1] = True
        data['inv_mass'][:, 2] = 0
        data['velocity'][:, 1:3, 0] = -0.
    elif case == 'collapsed':
        data['position'][:, 1] = data['position'][:, 0]
        data['node_index'][:, [1, 3]] = -1
    elif case == 'masked':
        data['sample_valid'][:, 1] = False
        data['node_index'][:, 1] = -42
        data['neighbor_valid'][:, 2, 0] = False
        data['weight'][:, 2, 0] = np.nan
        data['node_index'][:, 2, 0] = 999
        data['weight'][:, 3, :2] = [-1, 0]
        data['node_index'][:, 3, :2] = -1
    elif case == 'empty':
        data['grid_mass'][:] = 0
    elif case == 'subnormal':
        # node 2, in the stencils of three samples, holds 2**-130 kg: empty (mpm_grid_update.static.held)
        data['grid_mass'][:, 2] = 2.**-130
    elif case == 'comoving':
        data['velocity'][:] = data['grid_velocity'][:] = [2, -3, 1]
    elif case == 'axial':
        data['transverse_gain'][:] = 0
        data['axial_limit'][:] = .04
    elif case == 'transverse':
        data['axial_gain'][:] = 0
        data['transverse_limit'][:] = .08
    elif case == 'caps':
        data['axial_limit'][:] = [.02, 0, .05, .3]
        data['transverse_limit'][:] = [0, .04, .1, .2]
    elif case == 'collision':
        data['node_index'][:] = 1
        data['weight'][:] = 1
    elif case == 'closed':
        data['position'][:] = [[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]]
        data['velocity'][:] = 0
        data['grid_velocity'][:] = [2, 4, 0]
        data['axial_gain'][:] = .25
        data['transverse_gain'][:] = .125
        data['coordinate'][:] = .5
        data['weight'][:] = [1, 0, 0]
        data['node_index'][:] = 0
    return data


def build(data):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.deformable.mpm_cable_exchange import kernel

    model = SimpleNamespace(nnode=data['position'].shape[1], ngrid=data['grid_mass'].shape[1],
                            nneighbor=data['weight'].shape[2], edges=data['edges'], sample_edge=data['sample_edge'])
    program = kernel.build(model)
    assert program.writes == Exchange._fields
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    return program


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.coupling.deformable.mpm_cable_exchange import kernel

    if request.param == 'trn2':
        from tests.support.compiled import compile_trn2

    def execute(program, data, frame=1):
        count = len(data['position'])
        chunks = []
        state = kernel.prepare(**data)[1] if program.writes == Transfer._fields else SimpleNamespace(nenv=count, **data)
        for batch, args in enumerate(program.batches(state)):
            if request.param == 'nki':
                result = program.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, result = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            chunks.append(result)
        assert len(chunks) == (count + 127) // 128
        values = [np.concatenate(parts)[:count, 0] for parts in zip(*chunks, strict=True)]
        if program.writes == Transfer._fields:
            values[4] = values[4][..., 0]
            return Transfer(*values)
        return Exchange(*values)

    return execute


def budgets(data, ref, frame):
    start, end = data['edges'][data['sample_edge']].T
    fraction = data['coordinate'][..., None]
    loads = np.zeros_like(ref.node_impulse, dtype=float)
    for nodes, factor in ((start, 1 - fraction), (end, fraction)):
        np.add.at(loads, (slice(None), nodes), np.abs(factor * ref.sample_impulse))
    grid = np.zeros_like(ref.grid_impulse, dtype=float)
    active = data['sample_valid'] & np.any(data['position'][:, start] != data['position'][:, end], axis=-1)
    env, sample, slot = np.nonzero(active[..., None] & data['neighbor_valid'] & (data['weight'] > 0))
    nodes = data['node_index'][env, sample, slot]
    weights = np.where(data['grid_mass'][env, nodes] > TINY, data['weight'][env, sample, slot], 0.)
    total = np.zeros_like(data['coordinate'])
    np.add.at(total, (env, sample), weights)
    share = np.divide(weights, total[env, sample], out=np.zeros_like(weights), where=weights > 0)
    np.add.at(grid, (env, nodes), np.abs(share[:, None] * ref.sample_impulse[env, sample]))
    summed = dict(node_impulse=loads, grid_impulse=grid, reaction=loads)
    for name, value in ref._asdict().items():
        scale = summed.get(name)
        if name in ('grid_velocity', 'velocity'):
            scale = np.abs(data[name].astype(float)) + np.abs(value.astype(float) - data[name])
        yield name, 16 * np.finfo(np.float32).eps * (
            (np.abs(value.astype(float)) + 1) if scale is None else frame * (scale + 1))


def compare(data, actual, ref, frame=1):
    worst = (0., '', ())
    maximum = 0.
    for name, bound in budgets(data, ref, frame):
        got, expected = getattr(actual, name), getattr(ref, name)
        assert got.shape == expected.shape and got.dtype == expected.dtype == np.float32
        assert np.isfinite(got).all()
        error = np.abs(got.astype(float) - expected)
        ratio = error / bound
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio.max()), name, location))
        maximum = max(maximum, float(error.max()))
        assert ratio.max() <= 1, (name, location, got[location], expected[location], bound[location])


def exact_paths(data, actual, ref):
    constrained = data['fixed'] | (data['inv_mass'] == 0)
    for name, mask in [('velocity', constrained), ('grid_velocity', data['grid_mass'] <= 0),
                       ('material_velocity', ~np.any(ref.material_velocity, axis=-1)),
                       ('sample_impulse', ~np.any(ref.sample_impulse, axis=-1))]:
        np.testing.assert_array_equal(getattr(actual, name)[mask].view(np.uint32),
                                      getattr(ref, name)[mask].view(np.uint32))
    for name in ('grid_velocity', 'velocity'):
        unchanged = np.all(getattr(ref, name) == data[name], axis=-1)
        np.testing.assert_array_equal(getattr(actual, name)[unchanged].view(np.uint32),
                                      getattr(ref, name)[unchanged].view(np.uint32))
    inactive = ~np.any(ref.sample_impulse, axis=(1, 2))
    for name in ('node_impulse', 'grid_impulse', 'reaction'):
        np.testing.assert_array_equal(getattr(actual, name)[inactive].view(np.uint32),
                                      getattr(ref, name)[inactive].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', [
    ('closed', 1), ('shared', 129), ('endpoints', 7), ('supports', 7), ('collapsed', 7), ('masked', 7),
    ('empty', 1), ('comoving', 7), ('axial', 7), ('transverse', 7), ('caps', 7), ('collision', 7), ('frames', 129),
    ('subnormal', 7),
])
def test_exchange(run, case, count):
    data = scene(case, count)
    program = build(data)
    actual = run(program, data)
    ref = exchange(**data)
    compare(data, actual, ref)
    exact_paths(data, actual, ref)
    if case == 'subnormal':
        np.testing.assert_array_equal(actual.grid_impulse[:, 2], 0)
        np.testing.assert_array_equal(actual.grid_velocity[:, 2], data['grid_velocity'][:, 2])
    if case == 'closed':
        np.testing.assert_array_equal(ref.node_impulse[0], [[.5, .5, 0], [.75, .75, 0], [.5, .5, 0], [.25, .25, 0]])
        np.testing.assert_array_equal(ref.grid_impulse[0, 0], [-2, -2, 0])
    if case == 'frames':
        data['position'][:, 1] += np.float32(.25)
        data['node_index'][:] = (data['node_index'] + 1) % 5
        data['fixed'][::2, 1] = True
        incoming = dict(data, velocity=ref.velocity, grid_velocity=ref.grid_velocity)
        device_input = dict(data, velocity=actual.velocity, grid_velocity=actual.grid_velocity)
        second = run(program, device_input, 2)
        same_input = exchange(**device_input)
        compare(device_input, second, same_input)
        exact_paths(device_input, second, same_input)
        compare(incoming, second, exchange(**incoming), 2)


@pytest.mark.simulator
def test_missing_end(run, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    data = scene('closed', 1)
    scatter = _conv.scatter_add_static
    calls = []

    def drop_end(context, dest, nodes, source):
        calls.append(nodes)
        if len(calls) == 1:
            scatter(context, dest, nodes, source)

    monkeypatch.setattr(_conv, 'scatter_add_static', drop_end)
    broken = run(build(data), data)
    assert len(calls) == 2
    with pytest.raises(AssertionError, match='node_impulse'):
        compare(data, broken, exchange(**data))


def transfer_scene(case, count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    data = dict(position=batch([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), mass=batch([1, 1, 1]),
                velocity=batch([[2, -2, 0], [6, 2, 4], [10, 6, 8]]), valid=batch([True] * 3, bool),
                cable_position=batch([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), cable_velocity=batch([[0] * 3] * 3),
                inv_mass=batch([1, 1, 1]), coordinate=batch([.5, .5]), coefficient=batch([.5, .5]),
                fixed=batch([False] * 3, bool), sample_valid=batch([True, True], bool),
                origin=(0., 0., 0.), spacing=1., grid_shape=(3, 2, 2),
                edges=np.array([[0, 1], [1, 2], [1, 0]]), sample_edge=np.array([0, 1]))
    if case == 'shared':
        data['sample_edge'][1] = 2
    elif case == 'moving':
        data['cable_position'][:, 1, 0] = 2
        data['sample_edge'][1] = 2
        data['coordinate'][:] = [.125, .875]
        data['coordinate'][1::2] = [.75, .25]
        data['mass'][:, 1] = np.linspace(.5, 2, count)
    elif case == 'fixed':
        data['fixed'][:, 1] = True
        data['inv_mass'][:, 2] = 0
        data['cable_velocity'][:, 1:] = [1, -1, 2]
    elif case == 'partial':
        data['valid'][:, 1] = False
        data['velocity'][:, 1] = np.nan
        data['position'][:, 1] = np.nan
        data['mass'][:, 1] = np.nan
    elif case == 'empty':
        data['mass'][:] = 0
    elif case == 'outside':
        data['cable_position'][:, :, 2] = 1.01
        data['position'][:, 1, 1] = -.01
    elif case == 'collapsed':
        data['cable_position'][:, 1] = data['cable_position'][:, 0]
    elif case == 'disabled':
        data['sample_valid'][:] = False
    elif case == 'comoving':
        data['velocity'][:] = data['cable_velocity'][:] = [1, -2, 4]
    elif case == 'zero_gain':
        data['coefficient'][:] = 0
    elif case == 'boundary':
        data['coordinate'][:] = [0, 1]
        data['position'][:, 2] = data['cable_position'][:, 2] = [2, 1, 1]
    elif case == 'pic_only':
        data['sample_valid'] = False
        data['position'][:] = [.5, .5, .5]
    elif case == 'zero_particle':
        data['mass'][:, 1] = 0
        data['position'][:, 1] = [.5, 0, 0]
    elif case == 'pinned':
        data.update(fixed=True, coefficient=.75, coordinate=.25)
        data['cable_velocity'][:] = [2, 1, -1]
    elif case == 'unsupported':
        data['mass'][:, :2] = 0
    elif case == 'repeated':
        data['sample_edge'] = np.array([0, 2, 1, 0])
        data.update(sample_valid=True, coordinate=[.2, .7, .4, .8], coefficient=.3)
        data['position'][:, 1] = [.625, .25, .75]
    elif case == 'subnormal':
        # a particle of 2**-100 kg 2**-12 cells past node (1, 0, 0) on every axis gives node (2, 1, 1), in the
        # stencil of the second sample, a trilinear weight 2**-36 and a subnormal mass; particles of 1 kg on the
        # other nodes of that stencil hold them (a node held only by the light particle is a well-defined but
        # ill-conditioned inverse mass for the sample)
        nodes = [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1], [2, 0, 0], [2, 1, 0], [2, 0, 1]]
        data['position'] = batch([[1 + 2.**-12, 2.**-12, 2.**-12], *nodes])
        data['mass'] = batch([2.**-100] + [1] * 7)
        data['velocity'] = batch(np.linspace(-2, 2, 24).reshape(8, 3))
        data['valid'] = batch([True] * 8, bool)
        data['cable_position'][..., 1:] = .5
    elif case == 'oblique':
        rng = np.random.default_rng(168)
        data.update(origin=(-1., .25, -2.), spacing=(.5, 2., .25))
        for name in ('position', 'cable_position'):
            data[name][:] = rng.uniform([-1., .25, -2.], [0., 2.25, -1.75], data[name].shape)
        for name in ('velocity', 'cable_velocity'):
            data[name][:] = rng.uniform(-1, 1, data[name].shape)
        for name in ('coordinate', 'coefficient', 'mass', 'inv_mass'):
            data[name][:] = rng.uniform(.1, 1, data[name].shape)
        data['fixed'][::3, 1] = True
        data['sample_valid'][1::3, 0] = False
    return data


def build_transfer(data):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.deformable.mpm_cable_exchange import kernel

    model, _ = kernel.prepare(**data)
    program = kernel.build(model)
    assert program.reads == kernel.TRANSFER_BINDING.reads and program.writes == Transfer._fields
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    return program


def compare_transfer(data, actual):
    ref = transfer(**data)
    worst = (0., '', ())
    maximum = 0.
    for name, got, expected in zip(ref._fields, actual, ref, strict=True):
        assert got.shape == expected.shape and got.dtype == expected.dtype == np.float32
        assert np.isfinite(got).all(), name
        error = np.abs(got.astype(float) - expected)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected.astype(float)) + 1)
        ratio = error / bound
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio.max()), name, location))
        maximum = max(maximum, float(error.max()))
        assert ratio.max() <= 1, (name, location, got[location], expected[location], bound[location])
    inactive = ~np.any(ref.sample_impulse, axis=(1, 2))
    for name, mask in [('cable_velocity', data['fixed'] | (data['inv_mass'] == 0) | inactive[:, None]),
                       ('sample_impulse', ~np.any(ref.sample_impulse, axis=-1)),
                       ('material_velocity', ~np.any(ref.material_velocity, axis=-1)),
                       ('grid_velocity', ref.grid_mass == 0), ('particle_velocity', ~data['valid']),
                       ('reaction', inactive), ('node_impulse', inactive), ('grid_impulse', inactive)]:
        np.testing.assert_array_equal(getattr(actual, name)[mask].view(np.uint32),
                                      getattr(ref, name)[mask].view(np.uint32), err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', [
    ('shared', 1), ('moving', 129), ('fixed', 7), ('partial', 7), ('empty', 1), ('outside', 7),
    ('collapsed', 7), ('disabled', 7), ('comoving', 7), ('zero_gain', 7), ('boundary', 7), ('oblique', 129),
    ('pic_only', 7), ('zero_particle', 7), ('pinned', 7), ('unsupported', 7), ('repeated', 7), ('subnormal', 7),
])
def test_transfer(run, case, count):
    data = transfer_scene(case, count)
    program = build_transfer(data)
    actual = run(program, data)
    compare_transfer(data, actual)
    if case == 'shared':
        np.testing.assert_array_equal(actual.sample_velocity[0], [[0, 0, 0], [1, 0, .5]])
        np.testing.assert_array_equal(actual.sample_impulse[0], [[2, 0, 1], [1, 0, .5]])
        np.testing.assert_array_equal(actual.grid_impulse[0, [0, 4]], [[-1.5, 0, -.75]] * 2)
    if case == 'pic_only':
        np.testing.assert_array_equal(actual.particle_velocity[0], [[6, 2, 4]] * 3)
    if case == 'subnormal':
        subnormal = (actual.grid_mass > 0) & (actual.grid_mass <= TINY)
        assert subnormal.sum() == count
        np.testing.assert_array_equal(actual.grid_velocity[subnormal], 0)
        assert actual.sample_impulse[:, 1].any()
    if case == 'moving':
        data['coordinate'][:] = 1 - data['coordinate']
        data['mass'][:, 0] = 0
        data['mass'][:, 2] = 2
        data['position'][::2, 1, 0] = 1.25
        second = run(program, data, 2)
        compare_transfer(data, second)
        assert np.all(second.sample_position[:, 0, 0] != actual.sample_position[:, 0, 0])
        assert np.all(second.grid_mass[:, 0] != actual.grid_mass[:, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('fault,field', [('stale', 'material_velocity'), ('lost', 'node_impulse'),
                                         ('twice', 'particle_velocity')])
def test_transfer_fault(run, monkeypatch, fault, field):
    from neuron_sim.coupling.deformable.mpm_cable_exchange import kernel

    data = transfer_scene('boundary', 1)
    original = kernel.emit_transfer
    weights = kernel._weights

    def stale(cx, point, enabled, coords, axes):
        if point.slot == cx.fields['sample_position'].slot:
            point = cx.fields['sample_position'].rows(0, 1)
        return weights(cx, point, enabled, coords, axes)

    def broken(cx, *args):
        original(cx, *args)
        dest = cx.fields[field]
        if fault == 'lost':
            cx.issue('fill', dest.rows(0, 1), dest.rows(0, 1), 0.)
        elif fault == 'twice':
            cx.issue('add', dest, dest, dest)

    if fault == 'stale':
        monkeypatch.setattr(kernel, '_weights', stale)
    monkeypatch.setattr(kernel, 'emit_transfer', broken)
    actual = run(build_transfer(data), data)
    with pytest.raises(AssertionError, match=field):
        compare_transfer(data, actual)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], count, axis=0)

    data = dict(
        position=batch([[0, 1, 2], [4, 1, 2], [4, 3, 2]]),
        velocity=batch([[1, 0, 2], [-1, 2, 0], [0, 0, -2]]),
        inv_mass=batch([1, 0.5, 0.25]), fixed=batch([False, False, False], bool),
        edges=np.array([[0, 1], [1, 2]]), sample_edge=np.array([0, 1, 0]),
        coordinate=batch([0.25, 0.5, 0.75]), sample_valid=batch([True, True, True], bool),
        grid_mass=batch([2, 4, 1, 0]), grid_velocity=batch([[2, 0, 1], [0, -1, 0], [-1, 2, 3], [9, 8, 7]]),
        node_index=batch([[0, 1, -1], [1, 2, 3], [2, 0, 2]], np.int32),
        neighbor_valid=batch([[1, 1, 0], [1, 1, 1], [1, 1, 1]], bool),
        weight=batch([[0.25, 0.75, 1], [0.25, 0.25, 0.5], [0.125, 0.5, 0.375]]),
        axial_gain=0.25, transverse_gain=0.125, axial_limit=8, transverse_limit=8,
    )
    data['position'][:, :, 2] += np.arange(count)[:, None]
    data['grid_velocity'][:, 1, 0] += np.arange(count) / 32
    data['fixed'][1::3, 1] = True
    data['sample_valid'][2::3, 0] = False
    return data


def reference(data):
    position = data['position'].astype(float)
    velocity = data['velocity'].astype(float)
    grid = data['grid_velocity'].astype(float)
    mass = data['grid_mass'].astype(float)
    shape = data['coordinate'].shape
    points, speeds, material, impulses = (np.zeros((*shape, 3)) for _ in range(4))
    loads = np.zeros_like(velocity)
    grid_loads = np.zeros_like(grid)
    reaction = np.zeros_like(velocity)
    for env, sample in np.ndindex(shape):
        first, last = data['edges'][data['sample_edge'][sample]]
        fraction = float(data['coordinate'][env, sample])
        ends = [(first, 1 - fraction), (last, fraction)]
        points[env, sample] = sum(part * position[env, node] for node, part in ends)
        speeds[env, sample] = sum(part * velocity[env, node] for node, part in ends)
        line = position[env, last] - position[env, first]
        if not data['sample_valid'][env, sample] or not line.any():
            continue
        stencil = {}
        for slot, node in enumerate(data['node_index'][env, sample]):
            value = float(data['weight'][env, sample, slot])
            if data['neighbor_valid'][env, sample, slot] and value > 0 and mass[env, node] > 0:
                stencil[node] = stencil.get(node, 0) + value
        if not stencil:
            continue
        total = sum(stencil.values())
        material[env, sample] = sum(value * grid[env, node] for node, value in stencil.items()) / total
        slip = material[env, sample] - speeds[env, sample]
        normal = np.cross(line, np.cross(slip, line)) / (line @ line)
        for name, component in [('axial', slip - normal), ('transverse', normal)]:
            gain = np.broadcast_to(data[name + '_gain'], shape)[env, sample]
            limit = np.broadcast_to(data[name + '_limit'], shape)[env, sample]
            force = component * gain
            if math.hypot(*force) > limit:
                force *= limit / math.hypot(*force)
            impulses[env, sample] += force
        for node, part in ends:
            loads[env, node] += impulses[env, sample] * part
        for node, value in stencil.items():
            grid_loads[env, node] -= impulses[env, sample] * value / total
    for env, node in np.ndindex(mass.shape):
        if mass[env, node] > 0:
            grid[env, node] += grid_loads[env, node] / mass[env, node]
    for env, node in np.ndindex(data['fixed'].shape):
        inverse = data['inv_mass'][env, node]
        if data['fixed'][env, node] or inverse == 0:
            reaction[env, node] = -loads[env, node]
        else:
            velocity[env, node] += inverse * loads[env, node]
    return points, speeds, material, impulses, grid_loads, loads, reaction, grid, velocity


def verify(data):
    saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = reference(data)
    result = exchange(**data)
    for key, value in saved.items():
        np.testing.assert_array_equal(data[key], value)
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == data['position'].dtype
        np.testing.assert_array_equal(actual, target)
    delta_grid = (result.grid_velocity.astype(float) - data['grid_velocity']) * data['grid_mass'][..., None]
    delta_node = result.velocity.astype(float) - data['velocity']
    movable = ~data['fixed'] & (data['inv_mass'] > 0)
    np.testing.assert_array_equal(delta_node[~movable], 0)
    delta_node[movable] /= data['inv_mass'][movable, None]
    np.testing.assert_array_equal(delta_grid, result.grid_impulse)
    np.testing.assert_array_equal(delta_node, result.node_impulse + result.reaction)
    np.testing.assert_array_equal(delta_grid.sum(1) + delta_node.sum(1), result.reaction.sum(1))
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_bent_segments(dtype, count):
    verify(reference_scene(dtype, count))


@pytest.mark.parametrize('mode', ['start', 'joint', 'all', 'zero_mass_inverse'])
def test_support(dtype, mode):
    data = reference_scene(dtype)
    if mode == 'zero_mass_inverse':
        data['inv_mass'][:, 1] = 0
    else:
        data['fixed'][:, {'start': 0, 'joint': 1, 'all': slice(None)}[mode]] = True
    assert verify(data).reaction.any()


@pytest.mark.parametrize('mode', ['comoving', 'disabled', 'empty', 'collapsed', 'zero_weight', 'zero_gain', 'zero_cap'])
def test_no_exchange(dtype, mode):
    data = reference_scene(dtype)
    if mode == 'comoving':
        data['velocity'][:] = data['grid_velocity'][:] = [1, -3, 2]
    elif mode == 'disabled':
        data['sample_valid'][:] = False
        data['node_index'][:] = -1
    elif mode == 'collapsed':
        data['position'][:] = 1
    elif mode == 'empty':
        data['grid_mass'][:] = 0
    elif mode == 'zero_weight':
        data['weight'][:] = 0
    elif mode == 'zero_gain':
        data.update(axial_gain=0, transverse_gain=0)
    else:
        data.update(axial_limit=0, transverse_limit=0)
    result = verify(data)
    np.testing.assert_array_equal(result.sample_impulse, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.grid_velocity, data['grid_velocity'])


@pytest.mark.parametrize('sign', [-1, 1])
def test_independent_limits(dtype, sign):
    data = reference_scene(dtype)
    data['velocity'][:] = 0
    data['grid_velocity'][:] = [sign * 8, 3, -4]
    data['coordinate'][:] = [0, 0.5, 1]
    data.update(axial_limit=[1, 0, 8], transverse_limit=[0.3125, 0, 1])
    result = verify(data)
    np.testing.assert_array_equal(result.sample_impulse[0, 0], [sign, 0.1875, -0.25])
    np.testing.assert_array_equal(result.sample_impulse[0, 2], [sign * 2, 0.375, -0.5])


def test_comoving_partial_support(dtype):
    data = reference_scene(dtype)
    data['velocity'][:] = data['grid_velocity'][:] = [3, -7, 11]
    data['weight'][:] = [0.1, 0.2, 0.4]
    result = exchange(**data)
    np.testing.assert_array_equal(result.material_velocity, data['velocity'])
    np.testing.assert_array_equal(result.sample_impulse, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.grid_velocity, data['grid_velocity'])


def test_oblique_segment(dtype):
    data = reference_scene(dtype)
    data['position'][:] = [[0, 0, 0], [3, 4, 0], [3, 4, 2]]
    data['velocity'][:] = 0
    data['grid_velocity'][:] = [3, 4, -2]
    result = verify(data)
    np.testing.assert_array_equal(result.sample_impulse[0, 0], [0.75, 1, -0.25])


def test_two_frames(dtype):
    data = reference_scene(dtype)
    first = verify(data)
    data.update(velocity=first.velocity, grid_velocity=first.grid_velocity)
    data['position'][:] = [[1, 0, 2], [1, 0, 4], [3, 0, 4]]
    data['node_index'][:, 0, :2] = [2, 1]
    second = verify(data)
    for field in ('sample_position', 'sample_velocity', 'material_velocity', 'sample_impulse'):
        assert not np.array_equal(getattr(first, field), getattr(second, field))


def test_oblique_full_stencil_float32():
    data = reference_scene(np.float32, 129)
    rng = np.random.default_rng(15)
    for key in ('position', 'velocity', 'grid_velocity'):
        data[key][:] = rng.uniform(-1, 1, data[key].shape)
    shape = (129, 3, 27)
    data.update(node_index=rng.integers(0, 3, shape), neighbor_valid=np.ones(shape, bool),
                weight=rng.random(shape, dtype=np.float32), axial_limit=0.09, transverse_limit=0.07)
    result = exchange(**data)
    ratios = []
    for actual, target in zip(result, reference(data), strict=True):
        assert actual.dtype == np.float32
        error = np.abs(actual - target) / (np.abs(target) + 1)
        ratios.append(error.max() / (16 * np.finfo(np.float32).eps))
    assert np.all(np.asarray(ratios) <= 1)


def test_invalid_active_index(dtype):
    data = reference_scene(dtype)
    data['neighbor_valid'][0, 0, 2] = True
    with pytest.raises(IndexError):
        exchange(**data)


def reference_transfer_scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.asarray(values, dtype=dtype)[None], count, axis=0)

    return dict(
        position=batch([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), mass=batch([1, 1, 1]),
        velocity=batch([[2, -2, 0], [6, 2, 4], [10, 6, 8]]), valid=np.ones((count, 3), bool),
        origin=[0, 0, 0], spacing=1, grid_shape=(3, 2, 2),
        cable_position=batch([[0, 0, 0], [1, 0, 0]]), cable_velocity=batch([[0, 0, 0], [0, 0, 0]]),
        inv_mass=batch([1, 1]), fixed=np.zeros((count, 2), bool), edges=np.array([[0, 1]]),
        sample_edge=np.array([0]), coordinate=0.5, coefficient=0.5, sample_valid=True,
    )


def check_budget(data, result):
    assert all(field.dtype == data['position'].dtype for field in result)
    np.testing.assert_array_equal(result.grid_mass[..., None] * result.grid_velocity,
                                  result.grid_momentum + result.grid_impulse)
    np.testing.assert_array_equal(result.grid_impulse.sum(1), -result.node_impulse.sum(1))
    np.testing.assert_array_equal(result.cable_velocity - data['cable_velocity'],
                                  (result.node_impulse + result.reaction) * data['inv_mass'][..., None])
    before = (data['mass'][..., None] * np.where(data['valid'][..., None], data['velocity'], 0)).sum(1)
    after = (data['mass'][..., None] * result.particle_velocity).sum(1)
    np.testing.assert_array_equal(after - before, result.grid_impulse.sum(1))


def test_transfer_single_point(dtype):
    data = reference_transfer_scene(dtype)
    assert TRANSFER_BINDING is declaration.TRANSFER_BINDING
    args = [data.pop(name) for name in TRANSFER_BINDING.reads]
    result = transfer(*args, **data)
    assert result._fields == TRANSFER_BINDING.writes
    data.update(zip(TRANSFER_BINDING.reads, args, strict=True))
    check_budget(data, result)
    np.testing.assert_array_equal(result.sample_position, [[[0.5, 0, 0]]])
    np.testing.assert_array_equal(result.material_velocity, [[[4, 0, 2]]])
    np.testing.assert_array_equal(result.sample_impulse, [[[2, 0, 1]]])
    np.testing.assert_array_equal(result.node_impulse, [[[1, 0, 0.5], [1, 0, 0.5]]])
    np.testing.assert_array_equal(result.grid_impulse[:, [0, 4]], -result.node_impulse)
    np.testing.assert_array_equal(result.particle_velocity, [[[1, -2, -0.5], [5, 2, 3.5], [10, 6, 8]]])


def test_shared_grid_and_cable_sweep(dtype):
    data = reference_transfer_scene(dtype)
    data.update(edges=np.array([[0, 1], [1, 0]]), sample_edge=np.array([0, 1]))
    result = transfer(**data)
    check_budget(data, result)
    np.testing.assert_array_equal(result.sample_velocity, [[[0, 0, 0], [1, 0, 0.5]]])
    np.testing.assert_array_equal(result.material_velocity, [[[4, 0, 2], [3, 0, 1.5]]])
    np.testing.assert_array_equal(result.sample_impulse, [[[2, 0, 1], [1, 0, 0.5]]])
    np.testing.assert_array_equal(result.grid_impulse[0, 4], [-1.5, 0, -0.75])
    np.testing.assert_array_equal(data['cable_velocity'], 0)


@pytest.mark.parametrize('support', ['fixed', 'zero_inverse'])
def test_partial_grid_support(dtype, support):
    data = reference_transfer_scene(dtype)
    data['valid'][0, 1] = False
    data['mass'][0, 0] = 2
    data['cable_velocity'][0, 0] = [0, 0, 4]
    data['inv_mass'][0, 1] = 2
    if support == 'fixed':
        data['fixed'][0, 0] = True
    else:
        data['inv_mass'][0, 0] = 0
    result = transfer(**data)
    check_budget(data, result)
    np.testing.assert_array_equal(result.material_velocity, [[[2, -2, 0]]])
    np.testing.assert_array_equal(result.sample_impulse, [[[1, -1, -1]]])
    np.testing.assert_array_equal(result.reaction, [[[-0.5, 0.5, 0.5], [0, 0, 0]]])
    np.testing.assert_array_equal(result.cable_velocity, [[[0, 0, 4], [1, -1, -1]]])
    np.testing.assert_array_equal(result.particle_velocity[0, 1], 0)


@pytest.mark.parametrize('mode', ['empty', 'outside', 'disabled', 'collapsed', 'comoving', 'zero_gain'])
def test_transfer_no_response(dtype, mode):
    data = reference_transfer_scene(dtype)
    if mode == 'empty':
        data['mass'][:] = 0
    elif mode == 'outside':
        data['cable_position'] -= 1
    elif mode == 'disabled':
        data['sample_valid'] = False
    elif mode == 'collapsed':
        data['cable_position'][:] = 0
    elif mode == 'comoving':
        data['cable_velocity'][:] = [4, 0, 2]
    else:
        data['coefficient'] = 0
    result = transfer(**data)
    check_budget(data, result)
    for field in (result.grid_impulse, result.node_impulse, result.sample_impulse, result.reaction):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.cable_velocity, data['cable_velocity'])
    np.testing.assert_array_equal(result.particle_velocity, 0 if mode == 'empty' else data['velocity'])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_cross_cell_and_closed_boundary(dtype, count):
    data = reference_transfer_scene(dtype, count)
    offset = np.arange(count, dtype=dtype)[:, None, None]
    data['velocity'] += offset
    data['cable_position'][-1, :, 0] += 1
    result = transfer(**data)
    check_budget(data, result)
    expected = np.full((count, 1, 3), [4, 0, 2], dtype=dtype) + offset
    expected[-1] += 4
    np.testing.assert_array_equal(result.material_velocity, expected)
    np.testing.assert_array_equal(result.sample_impulse, expected / 2)
    np.testing.assert_array_equal(result.grid_impulse[-1, 0], 0)
    np.testing.assert_array_equal(result.grid_impulse[:-1, 8], 0)
    data['coordinate'] = 1
    boundary = transfer(**data)
    np.testing.assert_array_equal(boundary.sample_position[-1, 0], [2, 0, 0])
    np.testing.assert_array_equal(boundary.grid_impulse[-1, 8], -data['velocity'][-1, 2] / 4)
    np.testing.assert_array_equal(boundary.node_impulse[:, 0], 0)


def test_eight_corner_pic(dtype):
    data = reference_transfer_scene(dtype)
    data.update(origin=[-1, 1, 2], spacing=[2, 4, 8], coordinate=0.25, coefficient=1)
    data['position'][0, 0] = [-0.5, 3, 8]
    data['valid'][0, 1:] = False
    data['mass'][0, 0] = 2
    data['cable_position'][:] = [[-1, 3, 8], [1, 3, 8]]
    data['inv_mass'][:] = [0.5, 3.5]
    result = transfer(**data)
    check_budget(data, result)
    hats = np.array([3, 9, 3, 9, 1, 3, 1, 3]) / 32
    np.testing.assert_array_equal(result.grid_mass[0, :8], 2 * hats)
    np.testing.assert_array_equal(result.grid_impulse[0, :8], -hats[:, None] * [2, -2, 0])
    np.testing.assert_array_equal(result.cable_velocity, [[[0.75, -0.75, 0], [1.75, -1.75, 0]]])
    np.testing.assert_array_equal(result.particle_velocity[0, 0], [1, -1, 0])


@pytest.mark.parametrize('value', [-0.1, 1.1, np.nan, np.inf])
def test_invalid_transfer_coefficient(dtype, value):
    data = reference_transfer_scene(dtype)
    data['coefficient'] = value
    with pytest.raises(ValueError, match='coefficients'):
        transfer(**data)


def test_transfer_float32_corner_masses():
    rng = np.random.default_rng(68)
    count = 129
    data = reference_transfer_scene(np.float32, count)
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    data.update(grid_shape=(2, 2, 2), position=np.broadcast_to(corners, (count, 8, 3)).astype(np.float32),
                valid=np.ones((count, 8), bool), mass=rng.uniform(0.5, 2, (count, 8)).astype(np.float32),
                velocity=rng.uniform(-1, 1, (count, 8, 3)).astype(np.float32),
                cable_position=rng.uniform(0.1, 0.9, (count, 2, 3)).astype(np.float32),
                cable_velocity=rng.uniform(-1, 1, (count, 2, 3)).astype(np.float32),
                inv_mass=rng.uniform(0.5, 2, (count, 2)).astype(np.float32),
                coordinate=rng.random((count, 1), dtype=np.float32),
                coefficient=rng.random((count, 1), dtype=np.float32))
    result = transfer(**data)
    alpha = data['coordinate'].astype(float)
    ends = np.column_stack((1 - alpha, alpha))
    point = np.einsum('en,enj->ej', ends, data['cable_position'])
    speed = np.einsum('en,enj->ej', ends, data['cable_velocity'])
    hats = np.prod(1 - np.abs(point[:, None] - corners), axis=-1)
    material = np.einsum('en,enj->ej', hats, data['velocity'])
    mobility = (hats**2 / data['mass']).sum(1) + (ends**2 * data['inv_mass']).sum(1)
    impulse = (material - speed) * data['coefficient'] / mobility[:, None]
    grid = -hats[..., None] * impulse[:, None]
    cable = ends[..., None] * impulse[:, None]
    particle = data['velocity'] + grid / data['mass'][..., None]
    expected = (point[:, None], speed[:, None], material[:, None], impulse[:, None], data['mass'],
                data['mass'].astype(float)[..., None] * data['velocity'], grid, particle, cable,
                np.zeros_like(cable), data['cable_velocity'] + cable * data['inv_mass'][..., None], particle)
    ratios = []
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == np.float32
        ratios.append(np.max(np.abs(actual - target) / (np.abs(target) + 1)) / (16 * np.finfo(np.float32).eps))
    assert np.all(np.asarray(ratios) <= 1)


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``) in both entry
    points: no sample shares an impulse with it, and the particle-built grid gives it velocity 0. Both devices had
    divided a full share of an impulse by its mass (an infinite grid velocity), and the transfer kernel had
    multiplied its momentum by a reciprocal that overflows; the simulator cases 'subnormal' check the device
    (2026-12-28)."""
    data = scene('subnormal', 7)
    result = exchange(**data)
    np.testing.assert_array_equal(result.grid_impulse[:, 2], 0)
    np.testing.assert_array_equal(result.grid_velocity[:, 2], data['grid_velocity'][:, 2])
    assert result.sample_impulse.any()
    data = transfer_scene('subnormal', 7)
    result = transfer(**data)
    subnormal = (result.grid_mass > 0) & (result.grid_mass <= TINY)
    assert subnormal.sum() == 7
    np.testing.assert_array_equal(result.grid_velocity[subnormal], 0)
    for outcome in (result, exchange(**scene('subnormal', 7))):
        for field in outcome:
            assert np.isfinite(field).all()
