"""Single-camera trn2 front-end record.

Two-camera trn2 bucket record.

Continuous trn2 bucket replay at the homogeneous camera boundary.

Trainium tile-local inverse depth against independent camera-ray intersections.

Check a moving diagonal against independent ray/rectangle intersections on trn2.

Trace single-camera trn2 launches through a shared setup and raster build.
"""

import base64
import json
import os
import zlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_render import BIN_CAPACITY
from neuron_sim.render.core.raster_setup.static import drawn_primitives, make_raster_tiles
from neuron_sim.render.core.raster_setup import reference as numpy_ref
from neuron_sim.render.core.raster_setup import reference as setup
from neuron_sim.render.core.render_mesh import make_render_mesh
from neuron_sim.render.core.raster import reference as camera_fov_reference
from neuron_sim.render.core.raster import reference as camera_depth_order_reference
from neuron_sim.render.core.raster import reference as camera_rebind_reference
from neuron_sim.render.core.raster.static import pixels
from tests.render.core import test_raster_bin_order_replay as replay
from tests.render.core.test_raster_bin_order_replay import SCENE
from tests.render.core.test_raster import scene
from tests.render.core.test_raster import OUTPUTS as CAMERA_DEPTH_ORDER_OUTPUTS
from tests.render.core.test_raster import OUTPUTS as CAMERA_REBIND_OUTPUTS
from tests.support.chip_raster import Chip, check_frame, local_kernel, render
from tests.render.core.test_raster_bucket_chain import EPS, check_slots, ordered
from tests.render.core.test_raster_bucket_chain import replay as camera_fov_replay
from tests.render.core.test_raster_camera_clip_frame_order import analytic, check_buckets, fields
from tests.render.core.test_raster_camera_clip_frame_order import check_frame as check_fields

pytestmark = pytest.mark.chip

SEED = 1258
PHASES = ('original', 'reverse', 'right', 'backface', 'empty', 'return')


def build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.render.core.raster_setup import kernel as setup
    OUTPUTS = (*setup.BINDING.writes, 'camera')
    coordinates = setup.frame_coordinates(model)
    cameras, tiles, width = coordinates.shape
    assert (cameras, tiles, width) == (1, 3, 8)
    context = setup.ResidentContext(1)
    reads = (*setup.BINDING.reads, 'coordinates')
    sizes = ((model.ngeom, 3), (model.ngeom, 9), (1, 3), (1, 9), (tiles, width))
    fields = {name: context.temp(*size) for name, size in zip(reads, sizes, strict=True)}
    persistent = context.begin_stream()

    def camera(cx, segment):
        for offset, rows in enumerate(segment.coefficients):
            cx.ops.append(('camera', rows.slot, None, segment.start + offset))
            cx.instructions['DMA'] += 1

    def local(cx, segment):
        for offset in range(segment.count):
            slots = tuple(group[offset].slot for group in (segment.indices, segment.coefficients,
                                                           segment.overflow, segment.lengths))
            cx.ops.append(('bucket', slots, None, segment.start + offset))
            cx.instructions['DMA'] += len(slots)

    setup.emit(context, model, fields, local, consume_camera=camera, max_segment=2)
    shapes, types = tuple(context.shapes), tuple(context.dtypes)
    addresses, operations = tuple(context.addresses), tuple(context.ops)
    context.instructions['DMA'] += len(reads)
    shape = (128, 1, tiles)

    @nki.jit
    def run(geom_xpos, geom_xmat, cam_xpos, cam_xmat, coordinates):
        slots = setup.resident_slots(shapes, types, addresses, persistent)
        for index, source in enumerate((geom_xpos, geom_xmat, cam_xpos, cam_xmat, coordinates)):
            nisa.dma_copy(dst=slots[index], src=source)
        ids = nl.ndarray((*shape, BIN_CAPACITY), nl.int32, buffer=nl.shared_hbm)
        localized = nl.ndarray((*shape, BIN_CAPACITY, 12), nl.float32, buffer=nl.shared_hbm)
        original = nl.ndarray((*shape, BIN_CAPACITY, 12), nl.float32, buffer=nl.shared_hbm)
        overflow = nl.ndarray(shape, nl.int32, buffer=nl.shared_hbm)
        lengths = nl.ndarray(shape, nl.int32, buffer=nl.shared_hbm)
        with nl.no_reorder():
            for instruction in operations:
                op, refs, _, tile = instruction
                if op == 'camera':
                    nisa.dma_copy(dst=original[:, :, tile, :, :], src=slots[refs])
                elif op == 'bucket':
                    nisa.dma_copy(dst=ids[:, :, tile, :], src=slots[refs[0]][:, :, :, 0])
                    nisa.dma_copy(dst=localized[:, :, tile, :, :], src=slots[refs[1]])
                    nisa.dma_copy(dst=overflow[:, :, tile], src=slots[refs[2]][:, :, 0, 0])
                    nisa.dma_copy(dst=lengths[:, :, tile], src=slots[refs[3]][:, :, 0, 0])
                else:
                    setup.execute_ops(slots, (instruction,))
        return ids, localized, overflow, lengths, original

    kernel = setup.FrameKernel('raster_bucket', reads, OUTPUTS, 1, context.instructions, context.peak, run, shapes[:5])
    kernel.coordinates, kernel.ncam = coordinates, cameras
    return kernel


def frames(packet, count, phase):
    _, data = replay.inputs(packet, count)
    if phase in ('original', 'reverse'):
        data.geom_xpos[:] = packet['geom_xpos'][int(phase == 'reverse')]
        return data
    random = np.random.default_rng(SEED)
    for matrix in data.cam_xmat[:, 0]:
        quat = random.normal(size=4)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
        matrix[:] = rotation.reshape(3, 3)
    data.geom_xmat[:] = data.cam_xmat
    relative = np.array([[4., 0., -2.], [-.5, 0., -4.]])
    relative = np.broadcast_to(relative, data.geom_xpos.shape).copy()
    relative[:, :, 1] = random.uniform(-.5, .5, (count, 2))
    if phase in ('backface', 'empty'):
        data.geom_xmat[:, 0, :, 1:] *= -1
    if phase == 'empty':
        relative[:, 1, 0] = 32
    if phase == 'return':
        relative[:, :, 0] = [-1., -8.]
    data.geom_xpos[:] = data.cam_xpos + relative @ data.cam_xmat[:, 0].transpose(0, 2, 1)
    return data


def compile_probe(kernel):
    from nki.compiler import driver
    from neuron_sim.runtime import device as _device
    compile_neff = driver._compile_bir_to_neff
    stats = dict(emitted=kernel.instructions, sbuf_bytes_per_partition=kernel.sbuf_peak)

    def observe(graph, options, inputs):
        compiled = compile_neff(graph, options, inputs)
        stats['neff_bytes'] = Path(compiled.neff_path).stat().st_size
        stats['shapes'] = [tuple(spec.shape) for spec in compiled.output_specs]
        counts = {}
        for line in (Path(options.artifacts_dir) / 'sg00/instruction_stats.txt').read_text().splitlines():
            cells = [cell.strip() for cell in line.split('│')]
            if len(cells) >= 3 and cells[2].isdigit():
                counts[cells[1]] = int(cells[2])
        stats['opcodes'] = counts
        return compiled

    started = perf_counter()
    with patch.object(driver, '_compile_bir_to_neff', observe):
        executable = _device._compile(kernel)
    stats['compile_load_s'] = perf_counter() - started
    return executable, stats


def launch(model, kernel, state, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.raster_setup import kernel as setup
    OUTPUTS = (*setup.BINDING.writes, 'camera')
    runtime, _ = _device._runtime()
    for batch, inputs in enumerate(kernel.batches(data)):
        for name, array in zip(kernel.reads, inputs, strict=True):
            state.tensors[name][batch] = runtime.NrtpyTensor.from_numpy(array, name, core_id=0)
    events = []
    _device._launch(model, state, kernel, events)
    assert [event['executed'] for event in events] == ['chip'] * ((data.nenv + 127) // 128)
    return {name: _device.read_field(state, name) for name in OUTPUTS}, events


def localize(rows, origin, pitch):
    slope_x, slope_y, intercept = np.moveaxis(rows.reshape(-1, 4, 3), -1, 0)
    base = slope_x * origin[:, :1] + slope_y * origin[:, 1:2] - intercept
    return np.stack((slope_x * pitch, -slope_y * pitch, base), axis=-1).reshape(-1, 12)


def check(model, data, result):
    from tests.support import kernel_contract_checks as _testing
    tiles = make_raster_tiles(model)
    coef, valid = numpy_ref.coefficients(numpy_ref.transform(model, data))
    bins = numpy_ref.bin(coef, valid & drawn_primitives(model), tiles)
    live = bins.indices >= 0
    lengths = live.sum(axis=-1, dtype=np.int32)
    for name, expected in [('indices', bins.indices), ('overflow', bins.overflow), ('lengths', lengths)]:
        np.testing.assert_array_equal(result[name], expected, strict=True, err_msg=name)
    np.testing.assert_array_equal(np.arange(BIN_CAPACITY) < result['lengths'][..., None], live)
    env, cam, tile, slot = np.nonzero(live)
    rows = coef[env, cam, bins.indices[env, cam, tile, slot]].reshape(-1, 12)
    origin = tiles.corners[cam, tile, 0, :2]
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy[0]) / 2) / np.float32(model.cam_resolution[0, 1])
    camera, local = result['camera'][live], result['coefficients'][live]
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    rule = testing._comparison_entry(table, 'raster', '*', 'raster_depth', rows)
    errors, ratios = {}, {}
    for name, got, want in [('camera', camera, rows), ('local', local, localize(rows, origin, pitch)),
                            ('source', local, localize(camera, origin, pitch))]:
        _testing.assert_kernel_fields('raster', '*', {'raster_depth': got}, {'raster_depth': want})
        error = np.abs(got.astype(np.float64) - want)
        bound = rule['kernel'] * (np.abs(want.astype(np.float64)) + rule['floor'])
        errors[name] = float(error.max(initial=0))
        ratios[name] = float((error / bound).max(initial=0))
    return dict(max_abs=errors, max_fraction_of_bound=ratios, live=int(live.sum()), empty=int((lengths == 0).sum()),
                last_env_ids=[bucket[bucket >= 0].tolist() for bucket in result['indices'][-1, 0]],
                indices_diff=int(np.count_nonzero(result['indices'] != bins.indices)),
                lengths_diff=int(np.count_nonzero(result['lengths'] != lengths)),
                overflow_diff=int(np.count_nonzero(result['overflow'] != bins.overflow)),
                valid_diff=int(np.count_nonzero((result['indices'] >= 0) != live)))


def exercise(folder):
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.raster_setup import kernel as setup
    OUTPUTS = (*setup.BINDING.writes, 'camera')
    path = folder / 'frames.npz'
    replay.freeze(path)
    with np.load(path, allow_pickle=False) as archive:
        packet = dict(archive)
    model, _ = replay.inputs(packet, 1)
    kernel = build(model)
    np.testing.assert_array_equal(kernel.coordinates, packet['coordinates'])
    executable, stats = compile_probe(kernel)
    report = dict(scope='raster front end only', target='trn2', core_id=0, seed=SEED,
                  visible_cores=os.environ.get('NEURON_RT_VISIBLE_CORES'), coordinates=kernel.coordinates.tolist(),
                  compile=stats, runs=[])
    cases = {}
    for count in (128, 129):
        batches = (count + 127) // 128
        model.cache((_device.__name__, kernel.segment, count, kernel.G), lambda: executable)
        state = _device.DeviceData(count, np.float32, {}, {}, {})
        for name in (*kernel.reads, *OUTPUTS):
            state.tensors[name] = [None] * batches
        for name, shape in zip(OUTPUTS, stats['shapes'], strict=True):
            state.fields[name] = (shape[1:], np.dtype('f' if name in ('camera', 'coefficients') else 'i'))
        for phase in PHASES:
            data = frames(packet, count, phase)
            result, events = launch(model, kernel, state, data)
            cases[count, phase] = (model, data, result)
            launches = [{key: event[key] for key in ('kernel', 'executed', 'nenv', 'seconds')} for event in events]
            report['runs'].append(dict(nenv=count, phase=phase, launches=launches, **check(model, data, result)))
    return cases, report


@pytest.fixture(scope='module')
def cases(tmp_path_factory):
    return exercise(tmp_path_factory.mktemp('raster_bucket'))[0]


@pytest.mark.parametrize('count', [128, 129])
@pytest.mark.parametrize('phase', PHASES)
def test_bucket(cases, count, phase):
    _, data, result = cases[count, phase]
    ids = result['indices'][:, 0]
    lengths = result['lengths'][:, 0]
    if phase in ('original', 'reverse'):
        order = [0, 1, 2, 3] if phase == 'original' else [2, 3, 0, 1]
        assert np.all(ids[:, 1, :4] == order)
        assert np.all(lengths == [1, 4, 0])
    else:
        assert np.all(np.abs(data.cam_xmat) > 0)
        if phase == 'empty':
            assert not lengths.any() and np.all(ids == -1)
        elif phase == 'backface':
            assert np.all(lengths == [0, 2, 0]) and np.all(ids[:, 1, :2] >= 2)
        else:
            pair = (1, 2) if phase == 'right' else (0, 1)
            multiplicity = np.stack([(ids == primitive).any(axis=-1).sum(axis=-1) for primitive in range(4)], -1)
            assert np.all((lengths[:, pair] > 0).all(axis=1))
            assert np.all((multiplicity == 2).any(axis=1) & (multiplicity == 1).any(axis=1))


@pytest.mark.parametrize('fault', ['neighbor', 'stale', 'revived'])
def test_reject_corruption(cases, fault):
    model, data, result = cases[129, 'original']
    wrong = result.copy()
    if fault == 'neighbor':
        ids = result['indices'][-1, 0]
        slot = np.flatnonzero(ids[1] == ids[0, 0]).item()
        wrong['coefficients'] = result['coefficients'].copy()
        wrong['coefficients'][-1, 0, 1, slot] = result['coefficients'][-1, 0, 0, 0]
        with pytest.raises(AssertionError, match='raster_depth'):
            check(model, data, wrong)
    elif fault == 'stale':
        model, data, current = cases[129, 'reverse']
        wrong = current.copy()
        wrong['indices'] = current['indices'].copy()
        wrong['indices'][-1, 0, 1, :4] = result['indices'][-1, 0, 1, :4]
        with pytest.raises(AssertionError, match='indices'):
            check(model, data, wrong)
    else:
        model, data, current = cases[129, 'empty']
        previous = cases[129, 'backface'][2]
        wrong = {name: value.copy() for name, value in current.items()}
        for name, value in wrong.items():
            value[-1, 0, 1] = previous[name][-1, 0, 1]
        with pytest.raises(AssertionError, match='indices'):
            check(model, data, wrong)


EYES = {
    'L': '<camera name="L" pos="-16 0 4" resolution="48 8" fovy="90"/>',
    'R': '<camera name="R" pos="16 .25 4.5" resolution="48 8" fovy="80"/>',
}
CAMERA_BUCKETS_PLANES = '''
    <geom type="plane" pos="-16 0 0" size=".75 2 .1"/>
    <geom type="plane" pos="0 0 0" size=".5 2 .1"/>
    <geom type="plane" pos="16 0 0" size=".625 2 .1"/>
    <geom type="plane" pos="-16 .25 1" size=".5 2 .1"/>
'''
CAMERA_BUCKETS_PHASES = {'shared': (0, 0), 'right': (12, 1), 'left': (-12, 1), 'return': (1, .5)}


def inputs(order, count):
    world = ''.join(EYES[name] for name in order) + CAMERA_BUCKETS_PLANES
    return scene(world, np.float32, count)[2:]


def move(data, phase):
    positions = data.geom_xpos.copy()
    positions[:, 1, [0, 2]] = CAMERA_BUCKETS_PHASES[phase]
    positions[:, 1, 1] = np.arange(data.nenv) / 512
    return data.replace(geom_xpos=positions)


def camera_buckets_build():
    """The single-camera build emits one frame per lane; both poses and tile coordinates are runtime inputs."""
    template, _ = inputs('L', 1)
    kernel = build(template)
    kernel.segment = 'camera_buckets'
    return kernel


def camera_buckets_launch(model, kernel, state, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.raster_setup import kernel as setup
    runtime, _ = _device._runtime()
    kernel.ncam = model.ncam
    kernel.coordinates = setup.frame_coordinates(model)
    for batch, arrays in enumerate(kernel.batches(data)):
        for name, array in zip(kernel.reads, arrays, strict=True):
            state.tensors[name][batch] = runtime.NrtpyTensor.from_numpy(array, name, core_id=0)
    events = []
    _device._launch(model, state, kernel, events)
    assert [event['executed'] for event in events] == ['chip'] * ((state.nenv + 127) // 128)
    assert sum(event['nenv'] for event in events) == data.nenv * model.ncam
    result = {}
    for name in kernel.writes:
        field = _device.read_field(state, name)
        result[name] = field.reshape(data.nenv, model.ncam, *field.shape[2:])
    return result, [{key: event[key] for key in ('executed', 'seconds', 'nenv')} for event in events]


def camera_buckets_check(model, data, result):
    tiles = make_raster_tiles(model)
    coef, valid = numpy_ref.coefficients(numpy_ref.transform(model, data))
    bins = numpy_ref.bin(coef, valid & drawn_primitives(model), tiles)
    live = bins.indices >= 0
    lengths = live.sum(axis=-1, dtype=np.int32)
    ids = result['indices']
    actual = {'indices': ids, 'valid': ids >= 0, 'lengths': result['lengths'], 'overflow': result['overflow']}
    expected = dict(indices=bins.indices, valid=live, lengths=lengths, overflow=bins.overflow)
    for name, want in expected.items():
        np.testing.assert_array_equal(actual[name], want, strict=True, err_msg=name)
    np.testing.assert_array_equal(np.arange(BIN_CAPACITY) < result['lengths'][..., None], live)
    mesh = make_render_mesh(model)
    local = np.full_like(ids, -1)
    tables = []
    for env, cam in np.ndindex(data.nenv, model.ncam):
        mask = live[env, cam]
        table = np.array(list(dict.fromkeys(ids[env, cam][mask])), dtype=np.int32)
        lookup = np.full(len(mesh.tri_geom), -1, np.int32)
        lookup[table] = np.arange(len(table))
        local[env, cam][mask] = lookup[ids[env, cam][mask]]
        tables.append(table)
    sizes = np.array(list(map(len, tables)))
    bases = (sizes.cumsum() - sizes).reshape(data.nenv, model.ncam, 1, 1)
    np.testing.assert_array_equal(local >= 0, live)
    assert np.all(local < sizes.reshape(bases.shape))
    recovered = np.concatenate(tables)[(bases + local)[live]]
    np.testing.assert_array_equal(recovered, bins.indices[live], err_msg='frame base')
    env, cam, tile, _ = np.nonzero(live)
    rows = coef[env, cam, recovered].reshape(-1, 12)
    origin = tiles.corners[cam, tile, 0, :2]
    pitch = (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2) / np.float32(8))[:, None]
    camera = result['camera'][live]
    localized = result['coefficients'][live]
    errors = {}
    for name, got, want in [('camera', camera, rows), ('local', localized, localize(rows, origin, pitch)),
                            ('source', localized, localize(camera, origin, pitch))]:
        assert got.dtype == np.float32 and np.isfinite(got).all()
        error = abs(got.astype(float) - want)
        fraction = error / ((abs(want.astype(float)) + 1) * (16 * np.finfo(np.float32).eps))
        assert fraction.max() <= 1, name
        errors[name] = dict(max_abs=float(error.max()), max_fraction_of_bound=float(fraction.max()))
    return dict(errors=errors, diffs={name: int(np.count_nonzero(actual[name] != want))
                                      for name, want in expected.items()},
                live=live.sum(axis=(0, 2, 3)).tolist(), empty=(lengths == 0).sum(axis=(0, 2)).tolist(),
                last_frame=[dict(local_to_global=table.tolist(), geom=mesh.tri_geom[table].tolist(),
                                 buckets=[bucket[bucket >= 0].tolist() for bucket in ids[-1, index]],
                                 local_ids=[bucket[bucket >= 0].tolist() for bucket in local[-1, index]])
                            for index, table in enumerate(tables[-2:])])


def camera_buckets_exercise():
    from neuron_sim.runtime import device as _device
    kernel = camera_buckets_build()
    executable, stats = compile_probe(kernel)
    report = dict(target='trn2', visible_cores=os.environ.get('NEURON_RT_VISIBLE_CORES'), core_id=0,
                  scope='raster setup', compile=stats, launch_nenv_unit='camera frames',
                  resolution=[48, 8], shared_xz=CAMERA_BUCKETS_PHASES, runs=[])
    cases = {}
    for count in (1, 65, 129):
        frames = count * 2
        state = _device.DeviceData(frames, np.float32, {}, {}, {})
        for name in (*kernel.reads, *kernel.writes):
            state.tensors[name] = [None] * ((frames + 127) // 128)
        for name, shape in zip(kernel.writes, stats['shapes'], strict=True):
            dtype = np.float32 if name in ('camera', 'coefficients') else np.int32
            state.fields[name] = (shape[1:], np.dtype(dtype))
        for order in ('LR', 'RL'):
            model, initial = inputs(order, count)
            model.cache((_device.__name__, kernel.segment, frames, kernel.G), lambda: executable)
            for phase in CAMERA_BUCKETS_PHASES:
                data = move(initial, phase)
                result, events = camera_buckets_launch(model, kernel, state, data)
                cases[count, order, phase] = model, data, result
                report['runs'].append(dict(nenv=count, order=order, phase=phase, launches=events,
                                           **camera_buckets_check(model, data, result)))
    return cases, report


@pytest.fixture(scope='module')
def camera_buckets_cases():
    return camera_buckets_exercise()[0]


@pytest.mark.parametrize('count', [1, 65, 129])
@pytest.mark.parametrize('phase', CAMERA_BUCKETS_PHASES)
def test_camera_order(camera_buckets_cases, count, phase):
    model, _, forward = camera_buckets_cases[count, 'LR', phase]
    reverse = camera_buckets_cases[count, 'RL', phase][2]
    live = forward['indices'] >= 0
    for name, field in forward.items():
        other = reverse[name][:, ::-1]
        if name in ('camera', 'coefficients'):
            field, other = field[live], other[live]
        np.testing.assert_array_equal(field, other, err_msg=name)
    occupied = forward['lengths'] > 0
    assert occupied.any(axis=-1).all() and (~occupied).any(axis=-1).all()
    if phase in ('shared', 'return'):
        assert (occupied[:, 0] & ~occupied[:, 1]).any(axis=-1).all()
        assert (occupied[:, 1] & ~occupied[:, 0]).any(axis=-1).all()
    mesh = make_render_mesh(model)
    for env, cam in np.ndindex(count, 2):
        visible = set(mesh.tri_geom[forward['indices'][env, cam][live[env, cam]]])
        expected = {0, 3} if cam == 0 else {2}
        if phase != ('right', 'left')[cam]:
            expected.add(1)
        assert visible == expected


def test_empty_guard(camera_buckets_cases):
    model, data, result = camera_buckets_cases[129, 'RL', 'left']
    empty = result['lengths'] == 0
    assert empty.any() and np.all(result['indices'][empty] == -1)
    poisoned = dict(result)
    for name in ('camera', 'coefficients'):
        poisoned[name] = result[name].copy()
        poisoned[name][result['indices'] == -1] = np.nan
    camera_buckets_check(model, data, poisoned)


@pytest.mark.parametrize('fault', ['camera_index', 'stale', 'old_rows', 'camera', 'coefficients'])
def test_reject_corruption_camera_buckets(camera_buckets_cases, fault):
    model, data, original = camera_buckets_cases[129, 'LR', 'shared']
    phase = {'stale': 'right', 'old_rows': 'return'}.get(fault, 'shared')
    model, data, current = camera_buckets_cases[129, 'LR', phase]
    bad = {name: field.copy() for name, field in current.items()}
    reason = 'indices'
    if fault == 'camera_index':
        for field in bad.values():
            field[-1] = field[-1, ::-1].copy()
    elif fault == 'stale':
        assert original['lengths'][-1, 0, 2] and not current['lengths'][-1, 0, 2]
        for name, field in bad.items():
            field[-1, 0, 2] = original[name][-1, 0, 2]
    elif fault == 'old_rows':
        primitive = current['indices'][-1, 0, 2, 0]
        assert primitive >= 0
        slot, = np.flatnonzero(original['indices'][-1, 0, 2] == primitive)
        bad['camera'][-1, 0, 2, 0] = original['camera'][-1, 0, 2, slot]
        reason = 'camera'
    else:
        ids = original['indices'][-1]
        shared = np.flatnonzero(make_render_mesh(model).tri_geom == 1)[0]
        left, right = (tuple(np.argwhere(bucket == shared)[0]) for bucket in ids)
        bad[fault][-1, 0][left] = original[fault][-1, 1][right]
        reason = 'camera' if fault == 'camera' else 'local'
    with pytest.raises(AssertionError, match=reason):
        camera_buckets_check(model, data, bad)


RASTER_NEAR_PLANE_PHASES = {'front': -2., 'outside': .5, 'return': -.125, 'boundary': 0., 'cross': 0., 'cross_back': 0.}


def frame(count, phase):
    index = np.arange(count)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)
    camera = np.empty((count, 1, 3), np.float32)
    camera[:, 0] = np.column_stack((index % 5, index % 7, 1 + index % 3))
    relative = np.zeros((count, 2, 3), np.float32)
    relative[:, 1, 2] = -4
    relative[:, 0, 2] = RASTER_NEAR_PLANE_PHASES[phase]
    relative[:, 0, 1] = (index % 3 - 1) / 16
    matrices = np.broadcast_to(rotation, (count, 2, 3, 3)).copy()
    if phase.startswith('cross'):
        relative[:, 0, 0] = -.25 if phase == 'cross' else .25
        matrices[:, 0] = rotation @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    return SimpleNamespace(nenv=count, dtype=np.float32, cam_xpos=camera,
                           cam_xmat=np.broadcast_to(rotation, (count, 1, 3, 3)).copy(),
                           geom_xpos=camera + relative @ rotation.T, geom_xmat=matrices)


def independent(model, data, result, phase):
    mesh = make_render_mesh(model)
    world = mesh.tri_vert.astype(float) @ data.geom_xmat[:, mesh.tri_geom].swapaxes(-1, -2)
    world += data.geom_xpos[:, mesh.tri_geom, None]
    vertices = (world - data.cam_xpos[:, :, None]) @ data.cam_xmat
    foreground = vertices[:, :2, :, 2]
    if phase.startswith('cross'):
        assert np.all((foreground.min(-1) < 0) & (foreground.max(-1) > 0))
    else:
        np.testing.assert_array_equal(foreground, RASTER_NEAR_PLANE_PHASES[phase])
    determinant = np.linalg.det(vertices)
    visible = determinant < 0
    assert visible[:, 2:].all()
    np.testing.assert_array_equal(visible[:, :2], phase in ('front', 'return', 'cross'))
    if phase == 'boundary':
        np.testing.assert_array_equal(determinant[:, :2], 0)
    rows = np.zeros((*visible.shape, 4, 3))
    rows[visible, :3] = np.linalg.inv(vertices[visible].transpose(0, 2, 1))
    rows[..., 3, :] = rows[..., :3, :].sum(-2)
    tiles = make_raster_tiles(model)
    values = rows[:, None] @ tiles.corners[0, :, None].swapaxes(-1, -2)
    keep = visible[:, None] & (values[..., :3, :].max(-1) >= 0).all(-1) & (values[..., 3, :].max(-1) > 0)
    ids = result['indices'][:, 0]
    membership = (ids[..., None] == np.arange(4)).sum(-2)
    np.testing.assert_array_equal(membership, keep)
    assert keep[:, 1, 2:].all() and not keep[:, ::2, 2:].any()
    np.testing.assert_array_equal(keep[..., :2].any(axis=1), visible[:, :2])
    env, tile, slot = np.nonzero(ids >= 0)
    expected = rows[env, ids[env, tile, slot]]
    basis = np.broadcast_to(np.diag([.25, -.25, -1.]), (len(env), 3, 3)).copy()
    basis[:, :, 2] = tiles.corners[0, tile, 0]
    ratios = {}
    for name, target in [('camera', expected), ('coefficients', expected @ basis)]:
        actual = result[name][env, 0, tile, slot]
        assert actual.dtype == np.float32 and np.isfinite(actual).all()
        target = target.reshape(-1, 12)
        ratio = abs(actual - target) / ((1 + abs(target)) * 16 * np.finfo(np.float32).eps)
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, ratios
    return dict(z_range=[float(foreground.min()), float(foreground.max())],
                det=float(determinant[-1, 0]), independent_ratios=ratios,
                center_local_depth=result['coefficients'][-1, 0, 1, ids[-1, 1] >= 0, 9:].tolist())


def raster_near_plane_exercise():
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.raster_setup import kernel as setup
    OUTPUTS = (*setup.BINDING.writes, 'camera')
    model = loader.put_model(mujoco.MjModel.from_xml_string(SCENE)).cast(np.float32)
    kernel = build(model)
    executable, stats = compile_probe(kernel)
    report = dict(scope='trn2 raster buckets only; det < 0, no separate znear clip',
                  visible_cores=os.environ.get('NEURON_RT_VISIBLE_CORES'), compile=stats, runs=[])
    cases = {}
    for count in (1, 7, 129):
        model.cache((_device.__name__, kernel.segment, count, kernel.G), lambda: executable)
        state = _device.DeviceData(count, np.float32, {}, {}, {})
        for name in (*kernel.reads, *OUTPUTS):
            state.tensors[name] = [None] * ((count + 127) // 128)
        for name, shape in zip(OUTPUTS, stats['shapes'], strict=True):
            dtype = np.float32 if name in ('camera', 'coefficients') else np.int32
            state.fields[name] = (shape[1:], np.dtype(dtype))
        for phase in RASTER_NEAR_PLANE_PHASES:
            data = frame(count, phase)
            result, events = launch(model, kernel, state, data)
            assert sum(entry['nenv'] for entry in events) == count
            launches = [{key: event[key] for key in ('executed', 'nenv', 'seconds')} for event in events]
            report['runs'].append(dict(nenv=count, phase=phase, launches=launches,
                                       **check(model, data, result), **independent(model, data, result, phase)))
            cases[count, phase] = result
    return model, cases, report


@pytest.fixture(scope='module')
def sequence():
    return raster_near_plane_exercise()[:2]


@pytest.mark.parametrize('phase', RASTER_NEAR_PLANE_PHASES)
def test_transition(sequence, phase):
    _, cases = sequence
    for count in (1, 7, 129):
        current = cases[count, phase]
        ids = current['indices'][:, 0]
        assert not current['overflow'].any()
        center = ids[:, 1]
        if phase in ('front', 'return'):
            assert (center[:, :4] == [0, 1, 2, 3]).all()
            if phase == 'return':
                before = cases[count, 'front']['lengths'][:, 0, ::2]
                np.testing.assert_array_equal(current['lengths'][:, 0, ::2], before + 1)
        elif phase == 'cross':
            assert (center[:, :4] == [2, 3, 0, 1]).all()
        else:
            assert (center[:, :2] == [2, 3]).all() and (ids >= 0).sum() == 2 * count
        for name in ('camera', 'coefficients'):
            background = cases[count, 'front'][name][:, 0, 1, 2:4]
            np.testing.assert_array_equal(current[name][:, 0, 1][center >= 2].reshape(background.shape), background)


@pytest.mark.parametrize('fault', ['valid', 'camera', 'coefficients', 'last_visible'])
def test_reject_stale(sequence, fault):
    model, cases = sequence
    phase = 'outside' if fault == 'valid' else 'return'
    previous = cases[129, 'front' if fault in ('valid', 'last_visible') else 'outside']
    wrong = cases[129, phase].copy()
    if fault == 'valid':
        wrong['indices'] = wrong['indices'].copy()
        wrong['indices'][-1, 0, 1, 2:4] = previous['indices'][-1, 0, 1, :2]
        wrong['lengths'] = wrong['lengths'].copy()
        wrong['lengths'][-1, 0, 1] = previous['lengths'][-1, 0, 1]
    else:
        for name in (('camera', 'coefficients') if fault == 'last_visible' else (fault,)):
            wrong[name] = wrong[name].copy()
            wrong[name][-1, 0, 1, 0, 9:] = previous[name][-1, 0, 1, 0, 9:]
    with pytest.raises(AssertionError, match='indices' if fault == 'valid' else 'raster_depth'):
        check(model, frame(129, phase), wrong)


WORLD = '''
    <camera pos="0 0 4" resolution="28 16" fovy="90"/>
    <geom type="plane" pos=".31 .12 0" euler="14 19 0" size="3.41 2.52 .1"/>
    <geom type="plane" pos=".625 .09 0" size="1.125 .76 .1"/>
'''
TILE_DEPTH_EYES = [(0, .07), (-.81, .19), (.72, -.24), (.13, .91), (-.21, -.86), (.48, .53)]


def tile_depth_inputs():
    _, _, model, data = scene(WORLD, np.float32, len(TILE_DEPTH_EYES))
    eyes = data.cam_xpos.copy()
    eyes[:, 0, :2] = TILE_DEPTH_EYES
    return model, data.replace(cam_xpos=eyes)


def evaluate(model, data, env, rows, cols):
    """Solve for homogeneous barycentrics in world space, without setup or bins."""
    axes = data.geom_xmat[env].astype(float)[:, :, :2] * model.geom_size[:, None, :2]
    center = data.geom_xpos[env].astype(float) - data.cam_xpos[env, 0]
    corners = center[:, None] + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ axes.transpose(0, 2, 1)
    vertices = corners[:, [[0, 1, 2], [0, 2, 3]]].reshape(4, 3, 3)
    assert np.all(np.linalg.det(vertices) < 0)
    rays = np.stack(((cols - 14) / 8, (8 - rows) / 8, -np.ones_like(rows)), axis=-1)
    edges = np.einsum('...i,pij->...pj', rays, np.linalg.inv(vertices))
    return np.concatenate((edges, edges.sum(axis=-1, keepdims=True)), axis=-1)


def check_local(model, data, env, ids, packets):
    worst = 0.
    for tile, slots in enumerate(ids):
        top, left = 8 * (tile // 2), 16 * (tile % 2)
        width = min(16, 28 - left)
        corners = evaluate(model, data, env, top + np.array([0, 0, 8, 8]), left + np.array([0, width, 0, width]))
        margin = corners.max(axis=0).min(axis=-1)
        assert (abs(margin) >= EPS).all()
        live = slots[slots >= 0]
        np.testing.assert_array_equal(np.sort(live), np.flatnonzero(margin > 0))
        base, right, bottom = corners[:3, live]
        expected = np.stack(((right - base) / width, (bottom - base) / 8, base), axis=-1)
        actual = packets[tile, :len(live)].reshape(-1, 4, 3)
        error = np.max(abs(actual - expected) / (1 + abs(expected)))
        assert error <= EPS, ('local coefficients', env, tile, error)
        worst = max(worst, float(error))
    return worst


def reference(model, data, env):
    rows, cols = np.indices((16, 28)) + .5
    values = evaluate(model, data, env, rows, cols)
    signed = values[..., :3].min(axis=-1).reshape(16, 28, 2, 2)
    inverse = values[..., ::2, 3]
    must = (signed >= EPS).any(axis=-1) & (inverse > 0)
    may = (signed > -EPS).any(axis=-1) & (inverse > 0)
    boundary = (must != may).any(axis=-1)
    assert boundary.sum() <= .01 * boundary.size
    assert np.all(abs(inverse[..., 0] - inverse[..., 1])[may.all(axis=-1)] > EPS)
    return signed, inverse, must, may


def tile_depth_check_frame(ids, depth, ref):
    from tests.support import kernel_contract_checks as _testing
    _, inverse, must, may = ref
    assert ids.dtype == np.int32 and depth.dtype == np.float32
    best = np.where(must, inverse, 0).max(axis=-1)
    legal = (ids == -1) & (best == 0)
    for geom in (0, 1):
        legal |= (ids == geom) & may[..., geom] & (inverse[..., geom] >= best)
    assert legal.all(), 'illegal occlusion identity'
    np.testing.assert_array_equal(depth > 0, ids >= 0)
    np.testing.assert_array_equal(depth[ids == -1], -1)
    selected = np.take_along_axis(inverse, ids[..., None], axis=-1)[..., 0]
    target = np.where(ids == -1, -1, 1 / selected).astype(np.float32)
    _testing.assert_kernel_fields('raster', '*', {'raster_depth': depth}, {'raster_depth': target})
    return target


def compile_chip(kernel):
    start = perf_counter()
    chip = Chip(kernel)
    chip.stats['compile_load_s'] = round(perf_counter() - start, 3)
    return chip


def tile_depth_render(chip, data, shift=None):
    rows, cols = np.indices((8, 16), dtype=np.float32).reshape(2, 128) + .5
    xy = np.tile(np.stack((cols, rows)), (1, 1, 4, 1))
    if shift is not None:
        xy[0, 0, 6 + shift] -= (16, 8)[shift]
    result = chip.kernel.render(data, lambda *args: chip(*args[:6], xy, *args[7:]))
    np.testing.assert_array_equal(result.flags, data.flags)
    np.testing.assert_array_equal(result.overflow_count, data.overflow_count)
    return result.raster_geomid[:, 0], result.raster_depth[:, 0]


@pytest.fixture(scope='module')
def chain():
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    model, data = tile_depth_inputs()
    front = compile_chip(_raster_setup.build(model))
    batch, = front.kernel.batches(data)
    buckets = tuple(field[:data.nenv] for field in front(*batch))
    check_slots(buckets, ordered(model, data))
    local = compile_chip(local_kernel(model))
    image = tile_depth_render(local, data)
    yield model, data, buckets, local, image


def seams(ids, depth, target, ref):
    signed, inverse, must, _ = ref
    visible = (signed[..., 0, :] >= EPS) & (ids == 0)[..., None]
    witnesses = []
    for axis, cut in ((1, 16), (0, 8)):
        pairs = visible.take(cut - 1, axis) & visible.take(cut, axis)
        assert pairs.any()
        shared = pairs.any(axis=-1)
        adjacent = [cut - 1, cut]
        actual = np.diff(1 / depth.take(adjacent, axis).astype(float), axis=axis).squeeze(axis)[shared]
        steps = np.diff(inverse[..., 0].take(adjacent, axis), axis=axis).squeeze(axis)[shared]
        assert np.all(abs(steps) > EPS)
        error = float(np.max(abs(actual - steps) / (1 + abs(steps))))
        assert error <= EPS
        candidates = np.argwhere(pairs)
        along, tri = candidates[len(candidates) // 2]
        pixels = [[int(along), cut - 1], [int(along), cut]]
        if axis == 0:
            pixels = [point[::-1] for point in pixels]
        index = tuple(np.array(pixels).T)
        witnesses.append(dict(rc=pixels, triangle=int(tri), geom=ids[index].tolist(), depth=depth[index].tolist(),
                              reference=target[index].tolist(), inverse_step=np.diff(inverse[..., 0][index]).item(),
                              pairs=int(shared.sum()), max_step_scaled=error))
    overlap = must.all(axis=-1)
    assert all((overlap & (ids == geom)).any() for geom in (0, 1))
    return witnesses


@pytest.mark.parametrize('env', range(len(TILE_DEPTH_EYES)))
def test_tile_depth(chain, env):
    model, data, buckets, _, image = chain
    check_local(model, data, env, buckets[0][env, 0], buckets[1][env, 0])
    ids, depth = (field[env] for field in image)
    ref = reference(model, data, env)
    target = tile_depth_check_frame(ids, depth, ref)
    seams(ids, depth, target, ref)
    threshold = int((ref[2] != ref[3]).any(axis=-1).sum())
    if env == 0:
        assert threshold > 0


def test_translation_at_corner(chain):
    model, data, _, _, (ids, depth) = chain
    corner = np.s_[7:9, 15:17]
    for env in (0, 1):
        ref = reference(model, data, env)
        assert ref[2][corner].all()
        expected = ref[1][corner].argmax(axis=-1)
        np.testing.assert_array_equal(ids[env][corner], expected)
    assert (ids[0][corner] != ids[1][corner]).any()


@pytest.mark.parametrize('fault', ['left-origin', 'upper-origin', 'camera-coefficients', 'occlusion', 'depth', 'edge'])
def test_reject_fault(chain, fault):
    from neuron_sim.render.core.raster import kernel as raster
    model, data, _, local, image = chain
    ref = reference(model, data, 0)
    ids, depth = (field[0].copy() for field in image)
    if fault in ('left-origin', 'upper-origin'):
        bad = tile_depth_render(local, data, int(fault == 'upper-origin'))
        ids, depth = (field[0] for field in bad)
    elif fault == 'camera-coefficients':
        camera = compile_chip(raster.build(model))
        ids, depth = (field[0] for field in tile_depth_render(camera, data))
    elif fault == 'edge':
        boundary = (ref[2] != ref[3]).any(axis=-1)
        assert ref[2][boundary, 0].all()
        ids[boundary] = -1
        depth[boundary] = -1
    else:
        hidden = ref[2].all(axis=-1) & (ids == 1)
        depth[hidden] = 1 / ref[1][hidden, 0]
        if fault == 'occlusion':
            ids[hidden] = 0
    changed = int(((ids != image[0][0]) | (depth != image[1][0])).sum())
    assert changed > 0
    with pytest.raises(AssertionError, match='raster_depth' if fault == 'depth' else 'illegal occlusion identity'):
        tile_depth_check_frame(ids, depth, ref)


FOV = {'narrow': 48, 'wide': 90}
POSES = {
    'shared': (.47, .13, 2),
    'partial': (1.37, .13, 2),
    'clipped': (2.71, .13, 2),
    'outside': (3.61, .13, 2),
    'behind': (.47, .13, -.43),
    'return': (-.53, -.11, 2.1),
}
PLANES = '''
    <geom type="plane" pos=".17 .09 .5" size="1.81 1.21 .1" rgba=".2 .4 .8 1"/>
    <geom type="plane" size=".9375 .48 .1" rgba=".9 .3 .1 1"/>
'''


def run(order):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    cameras = ''.join(f'<camera name="{name}" pos="0 0 4" resolution="28 16" fovy="{FOV[name]}"/>'
                      for name in order)
    mjm, _, model, data = scene(cameras + PLANES, np.float32, len(POSES))
    names = tuple(mjm.camera(index).name for index in range(model.ncam))
    assert names == order
    np.testing.assert_array_equal(model.cam_fovy, [FOV[name] for name in names])
    np.testing.assert_array_equal(data.cam_xpos[:, 0], data.cam_xpos[:, 1])
    np.testing.assert_array_equal(data.cam_xmat[:, 0], data.cam_xmat[:, 1])
    positions = data.geom_xpos.copy()
    positions[:, 1] = list(POSES.values())
    data = data.replace(geom_xpos=positions)

    front = Chip(_raster_setup.build(model))
    batch, = front.kernel.batches(data)
    buckets = tuple(array[:data.nenv * model.ncam].reshape(data.nenv, model.ncam, *array.shape[2:])
                    for array in front(*batch))
    image, stats = render(model, data)
    check_slots(buckets, ordered(model, data))
    check_fields(fields(image), fields(camera_fov_reference.run(model, data)))
    check_fields(fields(image), analytic(model, data))
    frames = []
    for env, phase in enumerate(POSES):
        for cam, name in enumerate(names):
            signed, depths, hits, ratio = camera_fov_replay(model, data, buckets, env, cam)
            threshold = int((abs(signed) < EPS).any(axis=-1).sum())
            assert threshold == 0 and np.isfinite(signed).all() and depths[0] != depths[1]
            covered = hits.reshape(16, 28, 2, 2).any(axis=-1)
            error, scaled = check_frame(image, env, cam, covered, depths)
            ids = image.raster_geomid[env, cam]
            samples = []
            for geom in np.unique(ids):
                margin = signed[..., 2 * geom:2 * geom + 2].max(-1) if geom >= 0 else -signed.max(-1)
                row, col = np.unravel_index(np.where(ids == geom, margin, -np.inf).argmax(), ids.shape)
                samples.append([int(row), int(col), int(ids[row, col]), float(image.raster_depth[env, cam, row, col])])
            frames.append(dict(frame=env * model.ncam + cam, phase=phase, camera=name,
                               buckets=[slot[slot >= 0].tolist() for slot in buckets[0][env, cam]],
                               triangle_pixels=hits.sum(axis=(0, 1)).tolist(), overlap=int(covered.all(-1).sum()),
                               moving_visible=int((ids == 1).sum()), samples=samples, local_scaled=float(ratio),
                               depth_abs=error, depth_scaled=scaled))
    focal = {}
    for cam, name in enumerate(names):
        slopes = buckets[1][0, cam, ..., 0][buckets[0][0, cam] == 2].astype(float)
        assert slopes.size and np.all(slopes < 0)
        focal[name] = float(np.mean(-1 / (1.875 * slopes)))
        expected = 8 / np.tan(np.radians(FOV[name]) / 2)
        assert abs(focal[name] - expected) <= EPS * (1 + expected)
    assert focal['narrow'] > 2 * focal['wide']
    return names, buckets, fields(image), dict(order=names, setup=front.stats, occlusion=stats,
                                               focal_pixels_from_triangle_2=focal, frames=frames)


def camera_fov_exercise():
    forward = run(tuple(FOV))
    reverse = run(tuple(reversed(FOV)))
    indices = [reverse[0].index(name) for name in forward[0]]
    check_buckets(tuple(field[:, indices] for field in reverse[1]), forward[1])
    check_fields({name: field[:, indices] for name, field in reverse[2].items()}, forward[2])
    return forward, reverse


@pytest.fixture(scope='module')
def runs():
    return camera_fov_exercise()


@pytest.mark.parametrize('phase', POSES)
def test_projection(runs, phase):
    env = tuple(POSES).index(phase)
    center_x, center_y, center_z = POSES[phase]
    rows, cols = np.indices((16, 28)) + .5
    for names, buckets, image, report in runs:
        for cam, name in enumerate(names):
            scale = 8 / np.tan(np.radians(FOV[name]) / 2) / (4 - center_z)
            inside = ((abs(cols - (14 + center_x * scale)) < .9375 * scale)
                      & (abs(rows - (8 - center_y * scale)) < .48 * scale))
            visible = image['raster_geomid'][env, cam] == 1
            record = report['frames'][env * 2 + cam]
            assert sum(record['triangle_pixels'][2:]) == inside.sum()
            if phase == 'behind':
                assert record['overlap'] == inside.sum() > 0 and not visible.any()
            else:
                np.testing.assert_array_equal(visible, inside)
            if phase in ('shared', 'return'):
                assert record['overlap'] > 0 and all(record['triangle_pixels'])
                assert visible.any() and not visible[:, -1].any()
            elif phase == 'partial':
                assert visible.any() and visible[:, -1].any() == (name == 'narrow')
            elif phase in ('clipped', 'outside'):
                assert visible.any() == (name == 'wide')
                assert (buckets[0][env, cam] >= 2).any() == (name == 'wide' or phase == 'clipped')


@pytest.mark.parametrize('fault', ['shared-focus', 'bucket-camera', 'frame-order'])
def test_reject_fault_camera_fov(runs, fault):
    _, buckets, image, _ = runs[0]
    if fault == 'bucket-camera':
        with pytest.raises(AssertionError):
            check_buckets(tuple(field[:, ::-1] for field in buckets), buckets)
    elif fault == 'shared-focus':
        ids, local, overflow, lengths = buckets
        wrong = local.copy()
        np.testing.assert_array_equal(ids[0, 0], ids[0, 1])
        wrong[0, 1] = local[0, 0]
        with pytest.raises(AssertionError, match='camera-local coefficients'):
            check_buckets((ids, wrong, overflow, lengths), buckets)
    else:
        with pytest.raises(AssertionError):
            check_fields({key: field[:, ::-1] for key, field in image.items()}, image)


RASTER_SHARED_EDGE_WORLD = '''
    <camera pos="0 0 4" resolution="32 16" fovy="90"/>
    <geom type="plane" pos=".13 -.07 0" size="6.63 3.43 .1" rgba=".2 .4 .8 1"/>
    <geom type="plane" pos="0 0 2" size="2.625 1.125 .1" rgba=".9 .3 .1 1"/>
'''
STEPS = range(-3, 5)


def trajectory():
    _, _, model, data = scene(RASTER_SHARED_EDGE_WORLD, np.float32, len(STEPS))
    eyes, rotations = data.cam_xpos.copy(), data.cam_xmat.copy()
    for env, step in enumerate(STEPS):
        eyes[env, 0] = (-.125 + .10 * step, -.125 + .14 * step, 4 + .04 * step)
        roll, tilt = .038 * step, .014 * step
        cosine, sine = np.cos(roll), np.sin(roll)
        turn = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        cosine, sine = np.cos(tilt), np.sin(tilt)
        rotations[env, 0] = turn @ [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
    return model, data.replace(cam_xpos=eyes, cam_xmat=rotations)


@pytest.fixture(scope='module')
def capture():
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    model, data = trajectory()
    front = Chip(_raster_setup.build(model))
    batch, = front.kernel.batches(data)
    buckets = tuple(field[:data.nenv, 0] for field in front(*batch))
    image, stats = render(model, data)
    return model, data, buckets, image


def intersect(model, data, env, rows, cols):
    width, height = model.cam_resolution[0]
    pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[0])) / 2) / height
    rays = np.stack(((cols - width / 2) * pitch, (height / 2 - rows) * pitch, -np.ones_like(rows)), axis=-1)
    world = rays @ data.cam_xmat[env, 0].astype(float).T
    eye = data.cam_xpos[env, 0].astype(float)
    centers = data.geom_xpos[env].astype(float)
    depth = (centers[:, 2] - eye[2]) / world[..., 2, None]
    assert np.all(depth > 0)
    point = eye[:2] + depth[..., None] * world[..., None, :2]
    unit = .5 + (point - centers[:, :2]) / (2 * model.geom_size[:, :2].astype(float))
    horizontal, vertical = np.moveaxis(unit, -1, 0)
    lower = np.stack((1 - horizontal, horizontal - vertical, vertical), axis=-1)
    upper = np.stack((1 - vertical, horizontal, vertical - horizontal), axis=-1)
    edges = np.stack((lower, upper), axis=-2).reshape(*rows.shape, 4, 3)
    inverse = np.repeat(1 / depth, 2, axis=-1)
    values = np.concatenate((edges, np.ones_like(edges[..., :1])), axis=-1) * inverse[..., None]
    covered = ((unit >= 0) & (unit <= 1)).all(axis=-1)
    return values, covered, depth


def raster_shared_edge_replay(model, data, buckets, env):
    ids, local, overflow, lengths = (field[env] for field in buckets)
    assert ids.dtype == lengths.dtype == overflow.dtype == np.int32 and local.dtype == np.float32
    np.testing.assert_array_equal(overflow, 0)
    hits = np.zeros((16, 32, 4), bool)
    rows, cols = np.indices((8, 16), dtype=np.float32) + .5
    xy = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
    worst = 0.
    for tile, length in enumerate(lengths):
        top, left = 8 * (tile // 2), 16 * (tile % 2)
        corners, _, _ = intersect(model, data, env, top + np.array([0, 0, 8, 8]), left + np.array([0, 16, 0, 16]))
        margin = corners[..., :3].max(axis=0).min(axis=-1)
        assert np.all(abs(margin) >= EPS)
        live = ids[tile, :length]
        np.testing.assert_array_equal(np.sort(live), np.flatnonzero(margin >= 0), err_msg='primitive map')
        assert np.all(ids[tile, length:] == -1)
        base = corners[0]
        expected = np.stack(((corners[1] - base) / 16, (corners[2] - base) / 8, base), axis=-1)[live]
        packet = local[tile, :length].reshape(-1, 4, 3)
        error = abs(packet - expected) / (1 + abs(expected))
        assert np.all(error <= EPS), ('local coefficients', tile, error.max())
        worst = max(worst, float(error.max()))
        values = (xy @ packet.reshape(-1, 3).T).reshape(8, 16, length, 4)
        hits[top:top + 8, left:left + 16, live] = (values[..., :3] >= 0).all(axis=-1) & (values[..., 3] > 0)
    return hits, worst


def raster_shared_edge_reference(model, data, env):
    rows, cols = np.indices((16, 32)) + .5
    return intersect(model, data, env, rows, cols)


@pytest.mark.parametrize('step', STEPS)
def test_continuity(capture, step):
    model, data, buckets, image = capture
    env = STEPS.index(step)
    values, covered, depth = raster_shared_edge_reference(model, data, env)
    assert np.all(covered[..., 0][covered[..., 1]])
    hits, worst = raster_shared_edge_replay(model, data, buckets, env)
    signed = values[..., :3].min(axis=-1)
    stable = abs(signed) >= EPS
    threshold = int((~stable).any(axis=-1).sum())
    assert threshold <= .01 * signed.shape[0] * signed.shape[1]
    np.testing.assert_array_equal(hits[stable], signed[stable] >= 0)
    np.testing.assert_array_equal(hits.reshape(16, 32, 2, 2).any(axis=-1), covered, err_msg='plane continuity')
    absolute, scaled = check_frame(image, env, 0, covered, depth)
    counts = np.bincount(image.raster_geomid[env, 0].ravel() + 1, minlength=3)
    assert np.all(counts > 0)


def test_crossings(capture):
    model, data, buckets, image = capture
    env = STEPS.index(0)
    values, covered, _ = raster_shared_edge_reference(model, data, env)
    diagonal = covered[..., 1] & (abs(values[..., 2, 1]) < EPS)
    rows, cols = np.nonzero(diagonal)
    assert len(np.unique(rows // 8 * 2 + cols // 16)) >= 2
    assert diagonal[7, 16]
    np.testing.assert_array_equal(image.raster_geomid[env, 0][diagonal], 1)
    sides = []
    for index in range(data.nenv):
        corners, inside, _ = intersect(model, data, index, np.array([8]), np.array([16]))
        assert inside[0, 1]
        sides.append(corners[0, 2, 1])
    assert sides[0] * sides[-1] < 0
    first, _ = raster_shared_edge_replay(model, data, buckets, 0)
    last, _ = raster_shared_edge_replay(model, data, buckets, data.nenv - 1)
    assert first[7:9, 15:17, 2].all() and last[7:9, 15:17, 3].all()
    assert np.all(image.raster_geomid[:, 0, 7:9, 15:17] == 1)


@pytest.mark.parametrize('primitive', [2, 3])
def test_missing_side(capture, primitive):
    model, data, buckets, _ = capture
    env = STEPS.index(0)
    ids, local, overflow, lengths = (field.copy() for field in buckets)
    for tile, slot in zip(*np.nonzero(ids[env] == primitive), strict=True):
        lengths[env, tile] -= 1
        last = lengths[env, tile]
        ids[env, tile, slot] = ids[env, tile, last]
        local[env, tile, slot] = local[env, tile, last]
        ids[env, tile, last] = -1
    with pytest.raises(AssertionError, match='primitive map'):
        raster_shared_edge_replay(model, data, (ids, local, overflow, lengths), env)


def test_wrong_tie_depth(capture):
    model, data, _, image = capture
    env = STEPS.index(0)
    _, covered, depth = raster_shared_edge_reference(model, data, env)
    corrupted = image.raster_depth.copy()
    corrupted[env, 0, 7, 16] = depth[7, 16, 0]
    with pytest.raises(AssertionError, match='raster_depth'):
        check_frame(image.replace(raster_depth=corrupted), env, 0, covered, depth)


def test_shifted_local_packet(capture):
    model, data, _, image = capture
    bad, stats = render(model, data, mismatch=True)
    env = STEPS.index(0)
    _, covered, depth = raster_shared_edge_reference(model, data, env)
    changed = bad.raster_geomid[env, 0] != image.raster_geomid[env, 0]
    cracks = changed & covered[..., 1]
    spill = (bad.raster_geomid[env, 0] == 1) & ~covered[..., 1]
    assert cracks.any() and spill.any()
    with pytest.raises(AssertionError, match='occlusion identity'):
        check_frame(bad, env, 0, covered, depth)


CAMERA_DEPTH_ORDER_PHASES = ('initial', 'move', 'restore')
CAMERAS = {
    'L': '<camera name="L" pos="-1.6 0 4" xyaxes=".96 0 -.28 0 1 0" resolution="16 8" fovy="22"/>',
    'R': '<camera name="R" pos="1.6 0 4" xyaxes=".96 0 .28 0 1 0" resolution="16 8" fovy="22"/>',
}
CAMERA_DEPTH_ORDER_PLANES = '''
    <geom type="plane" pos="0 -.21 0" xyaxes=".96 0 -.28 0 1 0" size="4.4 .47 .1" rgba=".8 .2 .1 1"/>
    <geom type="plane" pos="0 .21 0" xyaxes=".96 0 .28 0 1 0" size="4.4 .47 .1" rgba=".1 .3 .9 1"/>
'''


def camera_depth_order_inputs(order, count):
    world = ''.join(CAMERAS[name] for name in order) + CAMERA_DEPTH_ORDER_PLANES
    _, _, model, data = scene(world, np.float32, count)
    positions = data.geom_xpos.copy()
    positions[:, 0, 1] += (np.arange(count) % 5) / 256
    return model, data.replace(geom_xpos=positions)


def camera_depth_order_check_buckets(model, data, buckets):
    ids, local, overflow, lengths = buckets
    tiles = make_raster_tiles(model)
    coef, valid = setup.coefficients(setup.transform(model, data))
    expected = setup.bin(coef, valid & drawn_primitives(model), tiles)
    np.testing.assert_array_equal(ids, expected.indices, strict=True, err_msg='bucket order')
    np.testing.assert_array_equal(overflow, expected.overflow, strict=True)
    np.testing.assert_array_equal(lengths, (ids >= 0).sum(-1, dtype=np.int32), strict=True)
    assert not overflow.any() and (lengths == 4).all()
    env, cam, tile, slot = np.nonzero(ids >= 0)
    rows = coef[env, cam, ids[env, cam, tile, slot]].reshape(-1, 12)
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy) / 2) / np.float32(data.raster_depth.shape[-2])
    target = localize(rows, tiles.corners[cam, tile, 0], pitch[cam, None]).astype(float)
    assert local.dtype == np.float32 and local.shape == (*ids.shape, 12)
    ratio = abs(local[ids >= 0] - target) / ((1 + abs(target)) * 16 * np.finfo(np.float32).eps)
    assert ratio.max() <= 1, ratio.max()
    return float(ratio.max())


def check_image(image, expected):
    from tests.support import kernel_contract_checks as _testing
    for name in ('raster_geomid', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(image, name), getattr(expected, name), strict=True, err_msg=name)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    ratios = {}
    for name in ('raster_depth', 'raster_rgb', 'raster_normal'):
        actual, target = getattr(image, name), getattr(expected, name)
        _testing.assert_kernel_fields('raster', '*', {name: actual}, {name: target})
        rule = testing._comparison_entry(table, 'raster', '*', name, target.astype(float))
        diff = abs(actual - target.astype(float))
        ratios[name] = float((diff / (rule['kernel'] * (abs(target.astype(float)) + rule['floor']))).max())
    return ratios


def intersections(model, data):
    height, width = data.raster_depth.shape[-2:]
    rows, cols = np.indices((height, width)) + .5
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy.astype(float)) / 2)[:, None, None] / height
    rays = np.stack(((cols - width / 2) * pitch, (height / 2 - rows) * pitch,
                     -np.ones((model.ncam, height, width))), axis=-1)
    world = np.einsum('ecij,chwj->echwi', data.cam_xmat, rays)
    direction = np.einsum('egij,echwi->echwgj', data.geom_xmat, world)
    delta = data.cam_xpos[:, :, None].astype(float) - data.geom_xpos[:, None]
    origin = np.einsum('egij,ecgi->ecgj', data.geom_xmat, delta)[:, :, None, None]
    depth = -origin[..., 2] / direction[..., 2]
    point = origin[..., :2] + depth[..., None] * direction[..., :2]
    margin = model.geom_size[:, :2] - abs(point)
    inside = (margin > 0).all(-1) & (depth > 0)
    return inside, depth, abs(margin).min(-1)


def verify(model, data, order, buckets, image):
    from tests.support import kernel_contract_checks as _testing
    local_ratio = camera_depth_order_check_buckets(model, data, buckets)
    ratios = check_image(image, camera_depth_order_reference.run(model, data))
    inside, depth, edge = intersections(model, data)
    overlap = inside.all(-1)
    assert overlap.all(1).any((1, 2)).all()
    gap = abs(depth[..., 0] - depth[..., 1])
    limit = 16 * np.finfo(np.float32).eps
    threshold = int(((edge < limit).any(-1) | (overlap & (gap < limit))).sum())
    assert threshold == 0, threshold
    nearest = np.where(inside, depth, np.inf)
    ids = np.where(inside.any(-1), nearest.argmin(-1), -1)
    np.testing.assert_array_equal(image.raster_geomid, ids)
    target = np.where(ids >= 0, nearest.min(-1), -1).astype(np.float32)
    _testing.assert_kernel_fields('raster', '*', {'raster_depth': image.raster_depth}, {'raster_depth': target})
    mapping = make_render_mesh(model).tri_geom
    views = {}
    for cam, name in enumerate(order):
        winner = 'LR'.index(name)
        live = buckets[0][:, cam, 0, :4]
        np.testing.assert_array_equal(np.sort(live), np.broadcast_to(np.arange(4), live.shape))
        assert (mapping[live[:, :2]] == winner).all()
        mask = overlap[:, cam]
        actual = image.raster_geomid[:, cam]
        assert (actual[mask] == winner).all()
        assert all((actual == geom).any((1, 2)).all() for geom in (0, 1))
        views[name] = dict(bucket=live[-1].tolist(), overlap=int(mask.sum()), winner=int(actual[mask][0]),
                           min_gap=float(gap[:, cam][mask].min()),
                           depth_min=float(image.raster_depth[:, cam][mask].min()),
                           visible=[int((actual == geom).sum()) for geom in (0, 1)])
    return dict(views=views, threshold=threshold, local_ratio=local_ratio, image_ratios=ratios), overlap


def camera_depth_order_exercise():
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster
    cases = {}
    report = dict(target='trn2', visible_cores=os.environ.get('NEURON_RT_VISIBLE_CORES'), core_id=0,
                  resolution=[16, 8], dtype='float32', cameras=CAMERAS, planes=CAMERA_DEPTH_ORDER_PLANES.strip(), runs=[])
    for order in ('LR', 'RL'):
        for count in (1, 7, 129):
            model, initial = camera_depth_order_inputs(order, count)
            if count == 1:
                front = Chip(_raster_setup.build(model))
                pixels = Chip(raster.build(model))
                report[order] = dict(setup=front.stats, raster=pixels.stats)
            for phase in CAMERA_DEPTH_ORDER_PHASES:
                positions = initial.geom_xpos.copy()
                if phase == 'move':
                    positions[:, 1] += [0, .14, .21]
                data = initial.replace(geom_xpos=positions)
                start = len(pixels.stats['launch_us'])
                batches = [front(*args) for args in front.kernel.batches(data)]
                buckets = tuple(np.concatenate(field)[:count * 2].reshape(count, 2, *field[0].shape[2:])
                                for field in zip(*batches, strict=True))
                image = pixels.kernel.render(data, pixels)
                metrics, overlap = verify(model, data, order, buckets, image)
                launches = len(pixels.stats['launch_us']) - start
                assert launches == 2 * ((count + pixels.kernel.frames - 1) // pixels.kernel.frames)
                report['runs'].append(dict(order=order, count=count, phase=phase, setup_launches=len(batches),
                                           raster_launches=launches, **metrics))
                cases[count, order, phase] = model, data, buckets, image, overlap
    return cases, report


@pytest.fixture(scope='module')
def camera_depth_order_cases():
    return camera_depth_order_exercise()[0]


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('phase', CAMERA_DEPTH_ORDER_PHASES)
def test_declaration_order(camera_depth_order_cases, count, phase):
    _, _, buckets, image, _ = camera_depth_order_cases[count, 'LR', phase]
    _, _, reverse, other, _ = camera_depth_order_cases[count, 'RL', phase]
    for index, (forward, backward) in enumerate(zip(buckets, reverse, strict=True)):
        if index == 1:
            np.testing.assert_array_equal(forward[buckets[0] >= 0], backward[:, ::-1][buckets[0] >= 0])
        else:
            np.testing.assert_array_equal(forward, backward[:, ::-1])
    for name in CAMERA_DEPTH_ORDER_OUTPUTS:
        np.testing.assert_array_equal(getattr(image, name), getattr(other, name)[:, ::-1])


@pytest.mark.parametrize('order', ['LR', 'RL'])
def test_restore(camera_depth_order_cases, order):
    initial, moved, restored = [camera_depth_order_cases[129, order, phase] for phase in CAMERA_DEPTH_ORDER_PHASES]
    assert (initial[3].raster_geomid != moved[3].raster_geomid).any((2, 3)).all()
    for name in CAMERA_DEPTH_ORDER_OUTPUTS:
        np.testing.assert_array_equal(getattr(initial[3], name), getattr(restored[3], name))
    np.testing.assert_array_equal(initial[2][1][initial[2][0] >= 0], restored[2][1][restored[2][0] >= 0])


@pytest.mark.parametrize('fault', ['other_order', 'other_winner', 'swap_frames', 'stale_depth'])
def test_reject_corruption_camera_depth_order(camera_depth_order_cases, fault):
    model, data, buckets, image, overlap = camera_depth_order_cases[129, 'LR', 'move']
    if fault == 'other_order':
        ids, local, overflow, lengths = buckets
        bad_ids, bad_local = ids.copy(), local.copy()
        bad_ids[-1, 0] = ids[-1, 1]
        for slot, primitive in enumerate(ids[-1, 1, 0, :4]):
            source, = np.flatnonzero(ids[-1, 0, 0] == primitive)
            bad_local[-1, 0, 0, slot] = local[-1, 0, 0, source]
        with pytest.raises(AssertionError, match='bucket order'):
            camera_depth_order_check_buckets(model, data, (bad_ids, bad_local, overflow, lengths))
        return
    reason = 'raster_geomid'
    if fault == 'swap_frames':
        bad = image.replace(**{name: getattr(image, name)[:, ::-1].copy() for name in CAMERA_DEPTH_ORDER_OUTPUTS})
    elif fault == 'other_winner':
        shared = overlap[-1].all(0)
        assert shared.any()
        ids = image.raster_geomid.copy()
        ids[-1, 0][shared] = ids[-1, 1][shared]
        bad = image.replace(raster_geomid=ids)
    else:
        bad = image.replace(raster_depth=camera_depth_order_cases[129, 'LR', 'initial'][3].raster_depth)
        reason = 'raster_depth'
    with pytest.raises(AssertionError, match=reason):
        check_image(bad, camera_depth_order_reference.run(model, data))


CAMERA_REBIND_WORLD = '''
    <camera name="A" pos="-1.4 0 4" resolution="28 16" fovy="54"/>
    <camera name="B" pos="1.5 .2 4.3" quat="1 0 .035 0" resolution="28 16" fovy="82"/>
    <geom type="plane" size="3 1.6 .1" pos="0 .137 0" quat="1 0 .16 0" rgba="1 .2 .1 1"/>
    <geom type="plane" size="3 1.6 .1" pos="0 .137 .04" quat="1 0 -.16 0" rgba=".1 .9 .3 1"/>
    <geom type="plane" size=".7 .8 .1" pos="4.6 .2 .5" rgba=".2 .3 1 1"/>
'''
ORDER = (0, 1, 1, 0)


def camera_rebind_launch(chip, args):
    from neuron_sim.runtime import device as _device
    runtime, session = _device._runtime()
    trace = Mock(wraps=session)
    with patch.object(_device, '_runtime', return_value=(runtime, trace)):
        result = chip(*args)
    trace.execute.assert_called_once()
    executable, reads, writes = trace.execute.call_args.args
    assert executable == chip.model.model_ref and writes.keys() == chip.targets.keys()
    bound = {}
    for key, ref in reads.items():
        name = chip.sources[key]
        value = np.empty_like(args[chip.kernel.input_names.index(name)])
        session.tensor_read_to_pybuffer(ref, value)
        bound[name] = value
    return tuple(bound[name] for name in chip.kernel.input_names), result


def camera_rebind_capture(front, image, data, cam):
    batch, = front.kernel.batches(data)
    single = tuple(np.repeat(field[cam:cam+1], len(field), axis=0) for field in batch)
    setup_args, buckets = camera_rebind_launch(front, single)
    kernel = image.kernel
    (_, env), = kernel._groups(data)
    args = kernel._args(data, env, cam, data.flags, data.overflow_count)
    raster_args, raw = camera_rebind_launch(image, args)
    fields = {}
    tiles = kernel.tiles
    for name, values in zip(kernel.writes[:4], raw[:4], strict=True):
        frame = np.empty_like(getattr(data, name)[0, cam])
        frame.reshape(-1, values.shape[-1])[tiles.indices[tiles.valid]] = values[:, 0].transpose(1, 0, 2)[tiles.valid]
        fields[name] = frame
    fields['flags'] = raw[4].reshape(-1)[:1].copy()
    fields['overflow_count'] = raw[5].reshape(-1)[:1].copy()
    return SimpleNamespace(front=setup_args, raster=raster_args, buckets=tuple(item[0, 0].copy() for item in buckets),
                           fields=fields)


def camera_rebind_run():
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster
    _, _, model, data = scene(CAMERA_REBIND_WORLD, np.float32)
    np.testing.assert_array_equal(model.cam_resolution[0], model.cam_resolution[1])
    assert model.cam_fovy[0] != model.cam_fovy[1]
    front, image = Chip(_raster_setup.build(model)), Chip(raster.build(model))
    groups = {}
    for label, source in [('pose', data), ('fov', data.replace(cam_xpos=data.cam_xpos[:, [0, 0]],
                                                              cam_xmat=data.cam_xmat[:, [0, 0]]))]:
        frames = []
        for cam in ORDER:
            frame = camera_rebind_capture(front, image, source, cam)
            if not frames:
                snapshot = {name: value.copy() for name, value in frame.fields.items()}
            frames.append(frame)
        coef, valid = setup.coefficients(setup.transform(model, source))
        bins = setup.bin(coef, valid & drawn_primitives(model), make_raster_tiles(model))
        groups[label] = SimpleNamespace(label=label, model=model, data=source, frames=frames, snapshot=snapshot,
                                        coef=coef[0], bins=bins, expected=camera_rebind_reference.run(model, source),
                                        counter=image.kernel.counter)
    for chip in (front, image):
        assert 0 < chip.kernel.sbuf_allocated <= 212984
        assert len(chip.stats['launch_us']) == len(groups) * len(ORDER)
        chip.stats['allocated_bytes_per_partition'] = chip.kernel.sbuf_allocated
        chip.stats['input_shapes'] = chip.kernel.shapes
        chip.stats['output_shapes'] = chip.shapes
    return groups, [front.stats, image.stats]


@pytest.fixture(scope='module')
def camera_rebind_runs():
    return camera_rebind_run()[0]


@pytest.fixture(scope='module', params=['pose', 'fov'])
def group(camera_rebind_runs, request):
    return camera_rebind_runs[request.param]


def check_inputs(group, cam, frame):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    data = group.data
    expected = (data.geom_xpos[0], data.geom_xmat[0], data.cam_xpos[0, cam], data.cam_xmat[0, cam],
                _raster_setup.frame_coordinates(group.model)[cam])
    for args in (frame.front, frame.raster):
        for actual, source in zip(args[:5], expected, strict=True):
            np.testing.assert_array_equal(actual, np.broadcast_to(source.reshape(actual.shape[2:]), actual.shape),
                                          err_msg='device binding', strict=True)
    rays = pixels(group.model)[1][cam]
    pixel, xy = frame.raster[5:7]
    np.testing.assert_array_equal(pixel, np.broadcast_to(rays.transpose(1, 0, 2)[:, None], pixel.shape))
    np.testing.assert_array_equal(xy, rays[:, :, :2].transpose(0, 2, 1).reshape(xy.shape))


def camera_rebind_check_buckets(group, cam, buckets):
    from tests.support import kernel_contract_checks as _testing
    ids, local, overflow, lengths = buckets
    want = group.bins.indices[0, cam]
    np.testing.assert_array_equal(ids, want, err_msg='bucket IDs', strict=True)
    np.testing.assert_array_equal(overflow, group.bins.overflow[0, cam])
    np.testing.assert_array_equal(overflow, 0)
    np.testing.assert_array_equal(lengths, (want >= 0).sum(-1))
    tile, slot = np.nonzero(want >= 0)
    coef = group.coef[cam, want[tile, slot]]
    origin = make_raster_tiles(group.model).corners[cam, tile, 0]
    pitch = 2 * np.tan(np.deg2rad(float(group.model.cam_fovy[cam])) / 2) / group.model.cam_resolution[cam, 1]
    target = np.stack((pitch * coef[..., 0], -pitch * coef[..., 1],
                       (coef * origin[:, None]).sum(-1)), axis=-1).astype(np.float32)
    _testing.assert_kernel_fields('raster', '*', {'raster_depth': local[tile, slot].reshape(target.shape)},
                                  {'raster_depth': target})


def camera_rebind_check_image(group, cam, fields):
    from tests.support import kernel_contract_checks as _testing
    expected = {name: getattr(group.expected, name)[0, cam] for name in CAMERA_REBIND_OUTPUTS}
    expected.update(flags=group.data.flags, overflow_count=group.data.overflow_count[:, group.counter])
    np.testing.assert_array_equal(fields['raster_geomid'], expected['raster_geomid'], err_msg='camera identity',
                                  strict=True)
    np.testing.assert_array_equal(fields['raster_depth'][expected['raster_geomid'] == -1], -1)
    _testing.assert_kernel_fields('raster', '*', fields, expected)


def camera_rebind_intersections(group, cam):
    model, data = group.model, group.data
    width, height = model.cam_resolution[cam]
    rows, cols = np.indices((height, width)) + .5
    pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[cam])) / 2) / height
    camera = data.cam_xmat[0, cam].astype(float)
    rays = np.stack(((cols - width / 2) * pitch, (height / 2 - rows) * pitch, -np.ones_like(rows)), axis=-1)
    rotation = data.geom_xmat[0].astype(float)
    normal = rotation[:, :, 2]
    offset = data.cam_xpos[0, cam].astype(float) - data.geom_xpos[0]
    world = rays @ camera.T
    depth = -(normal * offset).sum(-1) / (world @ normal.T)
    points = offset + world[..., None, :] * depth[..., None]
    local = np.einsum('hwgi,gij->hwgj', points, rotation[:, :, :2])
    inside = (abs(local) < model.geom_size[:, :2]).all(-1) & (depth > 0)
    distances = np.where(inside, depth, np.inf)
    hit = inside.any(-1)
    winner = np.where(hit, distances.argmin(-1), -1).astype(np.int32)
    shade = .3 + .7 * np.maximum(0, normal @ camera[:, 2])
    colors = model.geom_rgba[:, :3] * shade[:, None]
    expected = dict(raster_geomid=winner, raster_depth=np.where(hit, distances.min(-1), -1).astype(np.float32),
                    raster_rgb=np.where(hit[..., None], colors[winner], 0).astype(np.float32),
                    raster_normal=np.where(hit[..., None], normal[winner], 0).astype(np.float32))
    return distances, expected


def test_occlusion(group):
    from tests.support import kernel_contract_checks as _testing
    layers = []
    for cam, frame in zip((0, 1), group.frames[:2], strict=True):
        distances, expected = camera_rebind_intersections(group, cam)
        _testing.assert_kernel_fields('raster', '*', frame.fields, expected)
        layers.append(distances)
    if group.label == 'pose':
        for index in (2, 3):
            assert not np.array_equal(group.frames[0].front[index], group.frames[1].front[index])
        left, right = layers
        overlap = np.isfinite(left[..., :2]).all(-1) & np.isfinite(right[..., :2]).all(-1)
        assert np.any(overlap & (left[..., 0] < left[..., 1]) & (right[..., 1] < right[..., 0]))
        first, second = group.frames[:2]
        assert set(np.unique(first.fields['raster_geomid'])) != set(np.unique(second.fields['raster_geomid']))


@pytest.mark.parametrize('index', range(4))
def test_launch(group, index):
    cam, frame = ORDER[index], group.frames[index]
    check_inputs(group, cam, frame)
    camera_rebind_check_buckets(group, cam, frame.buckets)
    camera_rebind_check_image(group, cam, frame.fields)


def test_replay_and_snapshot(group):
    assert ORDER == (0, 1, 1, 0)
    camera_rebind_check_image(group, 0, group.snapshot)
    for name, saved in group.snapshot.items():
        first, second, third, last = (frame.fields[name] for frame in group.frames)
        assert not any(np.shares_memory(saved, frame.fields[name]) for frame in group.frames)
        np.testing.assert_array_equal(saved, first)
        np.testing.assert_array_equal(saved, last)
        np.testing.assert_array_equal(second, third)


def test_fov_only(camera_rebind_runs):
    first, second = camera_rebind_runs['fov'].frames[:2]
    for leaf, varying in [('front', {4}), ('raster', {4, 5, 6})]:
        pairs = zip(getattr(first, leaf), getattr(second, leaf), strict=True)
        assert {index for index, (left, right) in enumerate(pairs) if not np.array_equal(left, right)} == varying
    for name in ('raster_depth', 'raster_rgb', 'raster_geomid'):
        assert not np.array_equal(first.fields[name], second.fields[name])


@pytest.mark.parametrize('fault', ['swap', 'stale', 'coefficients', 'overwrite'])
def test_reject_fault_camera_rebind(group, fault):
    first, second = group.frames[:2]
    if fault == 'swap':
        with pytest.raises(AssertionError, match='device binding'):
            check_inputs(group, 0, second)
        with pytest.raises(AssertionError, match='camera identity'):
            camera_rebind_check_image(group, 1, first.fields)
    elif fault == 'stale':
        with pytest.raises(AssertionError, match='bucket IDs'):
            camera_rebind_check_buckets(group, 1, first.buckets)
    elif fault == 'coefficients':
        ids, local, overflow, lengths = second.buckets
        previous, old, _, _ = first.buckets
        tile, slot = np.argwhere((ids == previous) & (ids >= 0))[0]
        stale = local.copy()
        stale[tile, slot] = old[tile, slot]
        with pytest.raises(AssertionError, match='raster_depth'):
            camera_rebind_check_buckets(group, 1, (ids, stale, overflow, lengths))
    else:
        damaged = {name: value.copy() for name, value in group.snapshot.items()}
        for name, value in second.fields.items():
            damaged[name][...] = value
        with pytest.raises(AssertionError, match='camera identity'):
            camera_rebind_check_image(group, 0, damaged)


def encode(fields):
    return {name: dict(dtype=value.dtype.str, shape=value.shape,
                       data=base64.b64encode(zlib.compress(value.tobytes())).decode('ascii'))
            for name, value in fields.items()}


def report():
    groups, resources = camera_rebind_run()
    records = {}
    for label, group in groups.items():
        launches = []
        for cam, frame in zip(ORDER, group.frames, strict=True):
            check_inputs(group, cam, frame)
            camera_rebind_check_buckets(group, cam, frame.buckets)
            camera_rebind_check_image(group, cam, frame.fields)
            ids, _, _, lengths = frame.buckets
            errors = {name: float(abs(frame.fields[name].astype(float) - getattr(group.expected, name)[0, cam]).max())
                      for name in CAMERA_REBIND_OUTPUTS}
            launches.append(dict(camera='AB'[cam], eye=frame.front[2][0].reshape(3).tolist(),
                                 rotation=frame.front[3][0].reshape(3, 3).tolist(),
                                 fovy=float(group.model.cam_fovy[cam]),
                                 slots=[row[:size].tolist() for row, size in zip(ids, lengths, strict=True)],
                                 max_abs_vs_reference=errors, outputs=encode(frame.fields)))
        test_replay_and_snapshot(group)
        test_occlusion(group)
        records[label] = dict(launches=launches, first_A_snapshot=encode(group.snapshot))
    test_fov_only(groups)
    return dict(target='trn2', core=0, resolution=groups['pose'].model.cam_resolution[0].tolist(),
                order='pose ABBA then fov ABBA; setup then fused raster per call', resources=resources,
                encoding='base64(zlib(C-order bytes)); overflow_count is the raster counter', groups=records)
