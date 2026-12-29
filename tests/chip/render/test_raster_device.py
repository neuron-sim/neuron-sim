"""Resident raster windows, physical shard ownership and measurements."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.sim import Sim
from neuron_sim.render.core.raster.static import BINDING
from tests.chip.render.test_raster import engines
from tests.runtime.fused.test_fused_step import validation
from tests.render.core.test_raster_setup import fixture
from tests.support import machine

pytestmark = pytest.mark.chip

IMAGES = BINDING.writes[:4]


def topology():
    from neuron_sim.runtime import device as _device

    info = _device.topology()
    allocation = machine.visible_cores()
    first, last = map(int, allocation.split('-'))
    assert first // info['cores_per_chip'] == last // info['cores_per_chip']
    assert last - first + 1 == info['visible'] >= 2
    return dict(info, allocation=allocation)


def launch(view, segment='raster'):
    from neuron_sim.runtime import device as _device

    runtime, _ = _device._runtime()
    with patch.object(runtime.NrtpyTensor, 'numpy', side_effect=AssertionError('implicit readback')):
        start = perf_counter()
        state, record = _device.run_segment(view._model, view._data, segment)
        elapsed = perf_counter() - start
    assert state is view._data and record['executed'] == 'chip'
    assert record['uploads'] == record['bytes_in'] == 0
    assert sum(event['nenv'] for event in record['launches']) == state.nenv
    return dict(wall_s=elapsed, launches=[{key: event.get(key, 0) for key in ('core', 'nenv', 'seconds')}
                                          for event in record['launches']])


def _icosphere(level):
    """Unit icosphere: 20 * 4**level triangles."""
    t = (1 + 5 ** .5) / 2
    points = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
              (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    points = [np.array(point, float) / np.linalg.norm(point) for point in points]
    for _ in range(level):
        middle, finer = {}, []

        def split(a, b, middle=middle):
            if (key := (min(a, b), max(a, b))) not in middle:
                point = points[a] + points[b]
                points.append(point / np.linalg.norm(point))
                middle[key] = len(points) - 1
            return middle[key]

        for a, b, c in faces:
            ab, bc, ca = split(a, b), split(b, c), split(c, a)
            finer += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = finer
    return np.array(points), np.array(faces)


def humanoid_with_ball():
    """The humanoid with a 5,120-triangle mesh ball beside it (geom 1). Its capsules and spheres are intersected
    exactly and not binned, so the ball's triangles are what overflow a tile's bucket of 128."""
    import mujoco
    from tests.support import fixtures as testing

    spec = mujoco.MjSpec.from_file(testing.model_path('humanoid'))
    points, faces = _icosphere(4)
    mesh = spec.add_mesh()
    mesh.name, mesh.uservert, mesh.userface = 'ball', (points * .25).ravel().tolist(), faces.ravel().tolist()
    ball = spec.worldbody.add_geom()
    ball.type, ball.meshname, ball.pos = mujoco.mjtGeom.mjGEOM_MESH, 'ball', [0., -.6, 1.]
    return spec.compile()


@pytest.mark.parametrize('side', [64, 256])
def test_humanoid(side):
    """The resident windows with overflowing tiles: the replay draws them again from every flat primitive."""
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.raster import kernel as raster

    full, poses = fixture(humanoid_with_ball(), (side, side), 1)
    arrays = {key: value[:1] if key.startswith('cam_') else value for key, value in full.arrays.items()}
    model = replace(full, sizes=dict(full.sizes, ncam=1), arrays=arrays)
    fields = {name: getattr(poses, name)[:, :1] if name.startswith('cam_') else getattr(poses, name)
              for name in BINDING.reads}
    data = loader.make_data(model, 1, np.float32).replace(**fields)
    view = _testing.resident_view(model, data)
    launch(view)
    actual = view.read(*BINDING.writes)
    expected = launcher.run_segment(model, data, 'raster', device='reference')
    for name in ('raster_geomid', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(actual[name], getattr(expected, name))
    _testing.assert_kernel_fields('raster', 'humanoid', {'raster_depth': actual['raster_depth']},
                                  {'raster_depth': expected.raster_depth})
    leaf = raster.build(model)
    assert len(leaf.tiles.indices) == side**2 // 128 > leaf.window_tiles
    assert actual['overflow_count'][0, leaf.counter] > 0
    assert (actual['raster_geomid'] == 1).sum() > side ** 2 // 64


def test_partial_window():
    from tests.support import kernel_contract_checks as _testing

    model, data = fixture('boxstack', (81, 25), 1)
    view = _testing.resident_view(model, data)
    launch(view)
    expected = launcher.run_segment(model, data, 'raster', device='reference')
    _testing.assert_kernel_fields('raster', 'boxstack', view.read(*BINDING.writes),
                                  {name: getattr(expected, name) for name in BINDING.writes})


@pytest.mark.parametrize('resolution', [(256, 256), (193, 7), (241, 255)])
def test_window_plan(resolution):
    from neuron_sim.render.core.raster import kernel as raster

    model, _ = fixture('boxstack', resolution, 1)
    leaf = raster.build(model)
    total = len(leaf.tiles.indices)
    assert total % leaf.window_tiles == 0 and leaf.sbuf_peak <= 212984
    windows = leaf.tiles.indices.reshape(-1, leaf.window_tiles, 128)
    indices = windows[windows >= 0]
    expected = np.arange(np.prod(resolution))
    np.testing.assert_array_equal(np.sort(indices), expected)
    assert indices[0] == 0 and indices[-1] == expected[-1]
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.sort(indices[:-1]), expected)


def test_shards():
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    cores = topology()['visible']
    size = 2 * cores + 1
    source = loader.compile_source('''<mujoco><worldbody>
        <camera pos="0 0 4"/><camera pos="0 0 6"/>
        <geom type="plane" size="0 0 .1"/></worldbody></mujoco>''')
    model, data = fixture(source, (16, 8), size)
    positions = data.cam_xpos.copy()
    positions[:, :, 2] += np.arange(size)[:, None] / 32
    data = data.replace(cam_xpos=positions)
    single = _testing.resident_view(model, data)
    launch(single)
    reference = single.read(*BINDING.writes)
    with launcher.shards(cores):
        multi = _testing.resident_view(model, data)
    _, session = _device._runtime()
    execute = type(session).execute
    ready = Barrier(cores, timeout=60)
    calls = []

    def observe(instance, handle, inputs, outputs):
        calls.append(handle.core_id)
        ready.wait()
        return execute(instance, handle, inputs, outputs)

    with patch.object(type(session), 'execute', observe):
        record = launch(multi)
    assert sorted(calls) == list(range(cores))
    assert [event['nenv'] for event in record['launches']] == [3] + [2] * (cores - 1)
    actual = multi.read(*BINDING.writes)
    for name in reference:
        np.testing.assert_array_equal(actual[name], reference[name])
    frames = actual['raster_depth'].reshape(size * model.ncam, -1)
    assert len(np.unique(frames, axis=0)) == len(frames)
    np.testing.assert_allclose(frames[:, 0], positions[:, :, 2].ravel(), rtol=1.91e-6)
    for axis in (0, 1):
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(np.roll(actual['raster_depth'], 1, axis), reference['raster_depth'])
    duplicate = actual['raster_depth'].copy()
    duplicate[-1] = duplicate[0]
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(duplicate, reference['raster_depth'])


def test_new_poses():
    from tests.support import kernel_contract_checks as _testing

    source = validation('humanoid')
    source.cam_resolution[:] = (16, 8)
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    sim = Sim(source, 1, device='trn')
    velocity = np.ones((1, source.nv), np.float32)
    sim.write(qvel=velocity)
    physical = sorted(sim._fields.difference(BINDING.writes))
    frames = []
    for _ in range(2):
        sim.step()
        before = sim.read(*physical)
        launch(sim)
        after = sim.read(*physical)
        for name in physical:
            assert before[name].tobytes() == after[name].tobytes(), name
        poses = {name: before[name] for name in BINDING.reads if name in before}
        data = loader.make_data(sim._model, 1, np.float32).replace(**poses)
        expected = launcher.run_segment(sim._model, data, 'raster', device='reference')
        actual = sim.read(*IMAGES[:2])
        _testing.assert_kernel_fields('raster', 'humanoid', actual,
                                      {name: getattr(expected, name) for name in actual})
        frames.append(actual['raster_depth'])
    assert np.any(frames[0] != frames[1])


def probe(view, kernel):
    from neuron_sim.runtime import device as _device

    def execute(shard):
        events = []
        transfers = dict(uploads=0, bytes_in=0)
        _device._launch(view._model, shard, kernel, events, transfers)
        assert not any(transfers.values())
        event, = events
        return dict(core=shard.core, nenv=shard.nenv, seconds=event['seconds'])

    start = perf_counter()
    events = list(_device._workers().map(execute, [shard for _, shard in view._data.shards]))
    return dict(wall_s=perf_counter() - start, launches=events)


def counters():
    info = topology()
    assert info['lnc'] == 1
    first = int(info['allocation'].split('-')[0])
    rows = []
    for core in range(first, first + info['visible']):
        chip, local = divmod(core, info['cores_per_chip'])
        root = Path(f'/sys/class/neuron_device/neuron{chip}/neuron_core{local}')
        lines = (root / 'stats/hardware/tensor_engine/pe_cntrs').read_text().splitlines()
        assert lines[0] == 'xrow_grp,mm_active,wl_active,idle'
        rows.append([list(map(int, line.split(',')[1:])) for line in lines[1:]])
    return np.asarray(rows, dtype=np.int64)


def timed(view, segment, outputs):
    warm = launch(view, segment)
    before = counters()
    steady = launch(view, segment)
    delta = counters() - before
    assert np.all(delta >= 0) and delta.sum() > 0
    steady.update(pe_delta=delta.tolist(), tensor_active=float(delta[:, :, :2].sum() / delta.sum()))
    read_s = {}
    for name in outputs:
        start = perf_counter()
        values = view.read(name)[name]
        read_s[name] = perf_counter() - start
        assert values.shape[0] == view._data.nenv and np.isfinite(values).all()
        del values
    return dict(warm=warm, steady=steady, read_s=read_s)


def measure(side, size, model, cores):
    from neuron_sim.render.core import raster_device as _raster_device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.raster import kernel as raster

    data = loader.make_data(model, size, np.float32)
    data.qpos[:] = model.qpos0
    data.qvel[:, 0] = np.arange(size) / 16384
    if side == 64:
        rng = np.random.default_rng(18)
        shape = (size, 256, 3)
        data = data.replace(ray_pnt=rng.normal(size=shape).astype('f'), ray_vec=rng.normal(size=shape).astype('f'))
    with launcher.shards(cores):
        view = _testing.resident_view(model, data)
    view.step()
    assert all(shard.written.issuperset(BINDING.reads[:4]) for _, shard in view._data.shards)
    row = dict(side=side, nenv=size, cameras=model.ncam, frames=size * model.ncam,
               shards=[dict(start=start, core=shard.core, rows=shard.nenv) for start, shard in view._data.shards])
    if side == 64:
        rays = timed(view, 'ray', ('ray_dist', 'ray_geomid'))
        row['ray'] = dict(rays, width=256, rays_s=size * 256 / rays['steady']['wall_s'])
    leaf = raster.build(model)
    counters = data.overflow_count.shape[1]

    def build_probe():
        front = raster._build(model, 1, leaf.frames, leaf.window_tiles, buckets_only=True)
        return replace(_raster_device.build(model, front, counters), segment='raster_buckets')

    kernel = model.cache((__name__, 'probe'), build_probe)
    warm = probe(view, kernel)
    front = probe(view, kernel)
    overflow = view.read('raster_geomid')['raster_geomid'][:, :, ::8, ::16].copy()
    assert np.all(overflow >= 0)
    before = view.read('overflow_count')['overflow_count'][:, leaf.counter]
    full = timed(view, 'raster', IMAGES)
    after = view.read('overflow_count')['overflow_count'][:, leaf.counter]
    np.testing.assert_array_equal(after - before, 2 * overflow.sum(axis=(1, 2, 3)))
    elapsed = full['steady']['wall_s']
    fraction = front['wall_s'] / elapsed
    row.update(full=full, fps=row['frames'] / elapsed, tiles=len(leaf.tiles.indices), window=leaf.window_tiles,
               front=dict(warm=warm, steady=front), back_s=elapsed - front['wall_s'], front_fraction=fraction,
               back_fraction=1 - fraction, overflow_tiles=int(np.count_nonzero(overflow)),
               overflow_fraction=float(np.count_nonzero(overflow) / overflow.size))
    return row


def collect(side):
    from neuron_sim.runtime import device as _device

    info = topology()
    source = validation('humanoid')
    source.cam_resolution[:] = side
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    model = loader.put_model(source).cast(np.float32)
    assert model.ncam == 3
    resources = {}
    compile_neff = _device._compile_neff

    def capture(kernel, folder):
        start = perf_counter()
        compiled, tensors = compile_neff(kernel, folder)
        elapsed = perf_counter() - start
        debug, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        graph = json.loads(debug.read_text())
        functions = graph.get('nki_functions', {}).get('functions') or graph['functions']
        counts = Counter(engine for function in functions for engine in engines(function))
        if not counts:
            counts.update(item['engine'] for function in graph['functions'] for block in function['blocks']
                          for item in block['instructions'])
        resources[kernel.segment] = dict(compile_s=elapsed, neff_bytes=Path(compiled.neff_path).stat().st_size,
                                         engines=counts, allocated=kernel.sbuf_allocated, peak=kernel.sbuf_peak)
        return compiled, tensors

    with patch.object(_device, '_compile_neff', capture):
        for size in (128, 1024):
            row = measure(side, size, model, info['visible'])
            engines_used = resources['raster']['engines']
            row['tensor_instruction_share'] = engines_used['PE'] / sum(engines_used.values())
