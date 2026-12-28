"""Scalar, per-node replay using dot-product derivatives for both triples, then the kernel against the reference.

The kernel cases replay runtime schedules against the reference on both CPU simulation levels.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import ScheduleFamily, pbd_mixed_schedule
from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import pbd_mixed_schedule as reference
from tests.support.chip_probe import resources

NAMES = ('distance', 'angle', 'area')
SYNC = (NAMES,)
SERIAL = (('distance',), ('angle',), ('area',))
MIXED = ((), ('area', 'distance'), (), ('angle',))


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    def family(indices, targets, compliance):
        return ScheduleFamily(np.array(indices), batch(targets), batch(compliance), np.ones((count, 2), bool))

    position = batch([[0, 0, 0], [1.25, .25, .125], [.25, 1, -.25], [1, 1.25, .5], [-.5, .5, 1]])
    position[:, 1, 2] += np.arange(count) / 512
    velocity = np.full_like(position, .125)
    velocity[:, 2, 0] = -.25
    acceleration = np.full_like(position, -.25)
    acceleration[:, 1, 2] = .5
    distance = family([[0, 1], [1, 3]], [1, 1.125], [0, .0625])
    angle = family([[0, 1, 2], [1, 2, 3]], [.5, .25], [.125, .0625])
    area = family([[0, 1, 2], [1, 3, 4]], [.5, .875], [.03125, .125])
    angle.rest[:, 0] += np.arange(count) / 1024
    area.compliance[:, 1] += np.arange(count) / 2048
    distance.valid[1::3, 1] = False
    valid = np.ones((count, 5), bool)
    valid[2::5, 4] = False
    return dict(timestep=.25, position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=batch([0, 1, .5, 2, .75]), valid=valid, distance=distance, angle=angle, area=area)


def _measure(name, points, target):
    first, second = points[:2]
    if name == 'distance':
        length = np.linalg.norm(first - second)
        direction = (first - second) / length if length else np.zeros(3)
        return length - target, (direction, -direction)
    left, right = first - second, points[2] - second
    left_sq, right_sq, dot = left @ left, right @ right, left @ right
    if name == 'angle':
        product = np.sqrt(left_sq * right_sq)
        if not product:
            return 0., np.zeros((3, 3))
        value = dot / product
        start = (right - left * (dot / left_sq)) / product
        end = (left - right * (dot / right_sq)) / product
    else:
        value = np.sqrt(max(0., left_sq * right_sq - dot**2)) / 2
        if not value:
            return -target, np.zeros((3, 3))
        start = (right_sq * left - dot * right) / (4 * value)
        end = (left_sq * right - dot * left) / (4 * value)
    return value - target, (start, -start - end, end)


def _reference(data, schedule):
    dt = data['timestep']
    original = data['position'].astype(float)
    predicted = np.zeros_like(original)
    velocity = np.zeros_like(original)
    multiplier = {name: np.zeros_like(data[name].rest, dtype=float) for name in NAMES}
    increments = {name: np.zeros_like(multiplier[name]) for name in NAMES}
    residual = {name: np.zeros((len(original), len(schedule), len(data[name].endpoints))) for name in NAMES}
    position = np.zeros_like(original)
    for env, nodes in enumerate(position):
        valid = data['valid'][env]
        weights = data['inv_mass'][env].astype(float)
        for node in np.flatnonzero(valid):
            nodes[node] = original[env, node]
            if weights[node]:
                nodes[node] += dt * data['velocity'][env, node].astype(float)
                nodes[node] += dt**2 * data['acceleration'][env, node].astype(float)
        predicted[env] = nodes
        active = [(name, row, ids) for name in NAMES for row, ids in enumerate(data[name].endpoints)
                  if data[name].valid[env, row] and all(valid[ids])]
        for sweep, groups in enumerate(schedule):
            for group in groups:
                snapshot = nodes.copy()
                moved, hits, solved = np.zeros_like(nodes), np.zeros(len(nodes)), []
                for name, row, ids in active:
                    if name not in group:
                        continue
                    gap, gradients = _measure(name, snapshot[ids], float(data[name].rest[env, row]))
                    response = sum(weights[node] * (grad @ grad) for node, grad in zip(ids, gradients, strict=True))
                    if not response:
                        continue
                    hits[ids] += weights[ids] > 0
                    solved.append((name, row, ids, gap, gradients, response))
                # Each row's change is scaled by the reciprocal of the largest solved-row count of the group among
                # its movable nodes, for the multiplier and the motion alike: the plain sum over-shoots, and scaling
                # each node's sum instead would soften a compliant row.
                for name, row, ids, gap, gradients, response in solved:
                    softness = float(data[name].compliance[env, row])
                    old = multiplier[name][env, row]
                    change = -(gap + softness / dt**2 * old) / (response + softness / dt**2) / hits[ids].max()
                    multiplier[name][env, row] = old + change
                    increments[name][env, row] += abs(change)
                    for node, grad in zip(ids, gradients, strict=True):
                        moved[node] += weights[node] * grad * change
                nodes += moved
            for name, row, ids in active:
                residual[name][env, sweep, row] = _measure(name, nodes[ids], float(data[name].rest[env, row]))[0]
        for node in np.flatnonzero(valid & (weights > 0)):
            velocity[env, node] = (nodes[node] - original[env, node]) / dt
    return predicted, position, velocity, multiplier, increments, residual


def _reference_check(actual, expected, dtype, scale=None, rounds=1):
    assert actual.dtype == dtype and actual.shape == expected.shape
    assert np.isfinite(actual).all()
    bound = 16 * np.finfo(dtype).eps * rounds * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert ratio.max(initial=0) <= 1


def _compare(data, schedule):
    predicted, position, velocity, multiplier, increments, residual = _reference(data, schedule)
    dtype = data['position'].dtype
    result = pbd_mixed_schedule(**data, schedule=schedule)
    _reference_check(result.predicted_position, predicted, dtype)
    _reference_check(result.position, position, dtype)
    moving = data['valid'] & (data['inv_mass'] > 0)
    initial = np.where(moving[..., None], data['position'], 0).astype(float)
    _reference_check(result.velocity, velocity, dtype, (abs(position) + abs(initial)) / data['timestep'])
    np.testing.assert_array_equal(result.velocity[moving],
                                  (result.position[moving] - data['position'][moving]) / data['timestep'])
    np.testing.assert_array_equal(result.velocity[~moving], 0)
    for points in (result.predicted_position, result.position):
        np.testing.assert_array_equal(points[~moving], predicted[~moving])
    for name in NAMES:
        family = data[name]
        masked = ~(family.valid & data['valid'][:, family.endpoints].all(axis=-1))
        _reference_check(result.multiplier[name], multiplier[name], dtype, increments[name], max(1, len(schedule)))
        target = np.where(masked, 0, family.rest).astype(float)[:, None]
        scale = abs(residual[name] + target) + abs(target)
        _reference_check(result.residual[name], residual[name], dtype, scale,
                         np.arange(1, len(schedule) + 1)[None, :, None])
        np.testing.assert_array_equal(result.multiplier[name][masked], 0)
        np.testing.assert_array_equal(result.residual[name].swapaxes(1, 2)[masked], 0)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('schedule', [(), (SYNC,), (SERIAL,), (MIXED, SYNC, SERIAL), ((), ((),), MIXED)])
def test_round_replay(dtype, count, schedule):
    data = _scene(dtype, count)
    for value in data.values():
        for field in value if isinstance(value, ScheduleFamily) else (value,):
            if isinstance(field, np.ndarray):
                field.setflags(write=False)
    _compare(data, schedule)


def test_group_order(dtype):
    data = _scene(dtype, 7)
    together = _compare(data, (SYNC,))
    reordered = _compare(data, ((NAMES[::-1],),))
    for name in NAMES:
        np.testing.assert_array_equal(together.multiplier[name], reordered.multiplier[name])
        np.testing.assert_array_equal(together.residual[name], reordered.residual[name])
    np.testing.assert_array_equal(together.position, reordered.position)
    serial = _compare(data, (SERIAL,))
    reverse = _compare(data, (SERIAL[::-1],))
    assert np.linalg.norm(serial.position[0, 1] - together.position[0, 1]) > .01
    assert np.linalg.norm(serial.position[0, 1] - reverse.position[0, 1]) > .01


def test_exact_shared_average(dtype):
    """Node 1 is the only mobile node of a distance row and an area row that each want it at x = 1.

    One synchronous group halves each row's change (node 1 carries two rows): the node lands at x = 1, both rows
    hold, and each row's multiplier holds half the impulse (-1 / 2). A plain sum would move it by both, to x = 0,
    overshooting each row by its whole correction.
    """
    data = _scene(dtype)
    data['position'][0, :3] = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['inv_mass'][0, 2:] = 0
    for name in NAMES:
        data[name].valid[0, 1] = False
        data[name].compliance.fill(0)
    data['area'].rest[0, 0] = 1
    sync = _compare(data, ((('distance', 'area'),),) * 2)
    serial = _compare(data, ((('distance',), ('area',)),))
    np.testing.assert_array_equal(sync.position[0, 1], [1, 0, 0])
    np.testing.assert_array_equal(serial.position[0, 1], [1, 0, 0])
    assert sync.multiplier['area'][0, 0] == -0.5 and serial.multiplier['area'][0, 0] == 0
    assert sync.multiplier['distance'][0, 0] == -0.5
    np.testing.assert_array_equal(sync.residual['area'][0, :, 0], [0, 0])
    np.testing.assert_array_equal(sync.residual['distance'][0, :, 0], [0, 0])


@pytest.mark.parametrize('name', NAMES)
def test_reference_empty_family(dtype, name):
    data = _scene(dtype, 7)
    family = data[name]
    data[name] = ScheduleFamily(family.endpoints[:0], family.rest[:, :0], family.compliance[:, :0], family.valid[:, :0])
    _compare(data, (SYNC, MIXED))


def test_degenerate_fixed_and_padding(dtype):
    data = _scene(dtype, 4)
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['position'][0] = 0
    data['position'][1, :, 0] = np.arange(5)
    data['position'][1, :, 1:] = 0
    data['distance'].valid[1] = False
    data['inv_mass'][2] = 0
    data['valid'][3, 1] = False
    data['position'][3, 1] = np.nan
    for name in NAMES:
        data[name].rest[3] = np.nan
        data[name].compliance[3] = np.nan
    result = _compare(data, (SERIAL, SYNC))
    np.testing.assert_array_equal(result.position, result.predicted_position)
    for name in NAMES:
        np.testing.assert_array_equal(result.multiplier[name], 0)


def test_consecutive_steps(dtype):
    data = _scene(dtype, 7)
    for schedule in ((MIXED, SERIAL), (SYNC, MIXED), (SERIAL, SERIAL)):
        result = _compare(data, schedule)
        data.update(position=result.position, velocity=result.velocity)


@pytest.mark.parametrize('fault', ['step', 'name', 'duplicate', 'index', 'cosine', 'area', 'softness'])
def test_reject_invalid(fault):
    data = _scene(np.float64)
    schedule = (SYNC,)
    if fault == 'step':
        data['timestep'] = 0
    elif fault == 'name':
        schedule = ((('volume',),),)
    elif fault == 'duplicate':
        schedule = ((('angle', 'angle'),),)
    elif fault == 'index':
        data['distance'].endpoints[0, 1] = 5
    elif fault == 'cosine':
        data['angle'].rest[0, 0] = 2
    elif fault == 'area':
        data['area'].rest[0, 0] = -1
    else:
        data['distance'].compliance[0, 0] = np.nan
    with pytest.raises(ValueError):
        pbd_mixed_schedule(**data, schedule=schedule)


def _diverged(dtype):
    """Two environments; node 1 of row 0 is NaN and joins fixed node 0 by a distance edge, an angle and an area."""
    clean, broken = _scene(dtype, 2), _scene(dtype, 2)
    broken['position'][0, 1] = np.nan
    assert clean['inv_mass'][0, 0] == 0
    return clean, broken


@pytest.mark.parametrize('schedule', [(SYNC,), (SERIAL, MIXED)])
def test_nan_node_holds_anchor(dtype, schedule):
    clean, broken = _diverged(dtype)
    expected = pbd_mixed_schedule(**clean, schedule=schedule)
    result = pbd_mixed_schedule(**broken, schedule=schedule)
    np.testing.assert_array_equal(result.position[0, 0], broken['position'][0, 0])
    np.testing.assert_array_equal(result.velocity[0, 0], 0)
    assert np.isfinite(np.delete(result.position[0], 1, axis=0)).all()
    for field in ('predicted_position', 'position', 'velocity'):
        np.testing.assert_array_equal(getattr(result, field)[1], getattr(expected, field)[1])
    for name in NAMES:
        assert np.isfinite(result.multiplier[name]).all()
        np.testing.assert_array_equal(result.multiplier[name][1], expected.multiplier[name][1])
        np.testing.assert_array_equal(result.residual[name][1], expected.residual[name][1])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support

    compiler = compiled_support.namespace()

    def compiled(kernel, args):
        folder = tmp_path_factory.mktemp('schedule')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    return compiled


def _build(data, rounds, groups, width=1):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.scheduling.pbd_mixed_schedule import kernel as pbd_mixed_schedule

    topology = tuple(data[name].endpoints for name in NAMES)
    kernel = pbd_mixed_schedule.build((data['valid'].shape[1], *topology, rounds, groups), G=width)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    return kernel


def _kernel_check(name, actual, expected, scale=None, rounds=1):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    if scale is None:
        scale = abs(expected.astype(float))
    bound = 16 * np.finfo(np.float32).eps * rounds * (1 + scale)
    ratio = (abs(actual.astype(float) - expected) / bound).max(initial=0)
    assert ratio <= 1, (name, ratio)


def _launch(launch, kernel, data, schedules, groups):
    count, particles = data['valid'].shape
    rounds = len(schedules[0])
    codes = np.zeros((count, rounds, groups, 3), np.int32)
    for env, schedule in enumerate(schedules):
        for sweep, ordered in enumerate(schedule):
            for index, group in enumerate(ordered):
                codes[env, sweep, index, :len(group)] = [NAMES.index(name) + 1 for name in group]
    packed = SimpleNamespace(nenv=count, **data)
    packed.timestep = np.full((count, 3), data['timestep'], np.float32)
    packed.schedule = codes
    packed.rest, packed.compliance, packed.constraint_valid = (
        np.concatenate([data[name][index] for name in NAMES], axis=1) for index in (1, 2, 3))
    batches = [launch(kernel, args) for args in kernel.batches(packed)]
    assert len(batches) == (count + 128 * kernel.G - 1) // (128 * kernel.G)
    rows = packed.rest.shape[1]
    shapes = [(particles, 3)] * 3 + [(rows,), (rounds, rows)]
    parts = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    actual = {}
    for name, shape in zip(kernel.writes, shapes, strict=True):
        if not np.prod(shape):
            assert name not in parts
            actual[name] = np.empty((count, *shape), np.float32)
        else:
            assert all(tile.shape[:2] == (128, kernel.G) for tile in parts[name])
            actual[name] = np.concatenate(parts[name]).reshape(-1, *shape)[:count]
    return actual


def _run(launch, kernel, data, schedules, groups):
    actual = _launch(launch, kernel, data, schedules, groups)
    rounds = len(schedules[0])
    for schedule in dict.fromkeys(schedules):
        env = np.array([item == schedule for item in schedules])
        expected = reference(**data, schedule=schedule)
        fixed = ~data['valid'] | (data['inv_mass'] == 0)
        for name in kernel.writes[:3]:
            target = getattr(expected, name)
            scale = None
            if name == 'velocity':
                initial = np.where(fixed[..., None], 0., data['position'])
                scale = (abs(initial[env].astype(float)) + abs(expected.position[env].astype(float))) / data['timestep']
            _kernel_check(name, actual[name][env], target[env], scale)
            exact = fixed & env[:, None]
            np.testing.assert_array_equal(actual[name][exact].view('u4'), target[exact].view('u4'))
        start = 0
        for name in NAMES:
            family = data[name]
            stop = start + len(family.endpoints)
            multiplier = actual['multiplier'][env, start:stop]
            residual = actual['residual'][env, :, start:stop]
            target = expected.multiplier[name][env]
            _kernel_check(name + '_multiplier', multiplier, target)
            np.testing.assert_array_equal(multiplier[target == 0], 0.)
            gaps = expected.residual[name][env]
            masked = ~(family.valid & data['valid'][:, family.endpoints].all(axis=-1))
            rest = np.where(masked, 0., family.rest)[env, None].astype(float)
            _kernel_check(name + '_residual', residual, gaps, abs(gaps + rest) + abs(rest),
                          np.arange(1, rounds + 1)[None, :, None])
            np.testing.assert_array_equal(residual.swapaxes(1, 2)[masked[env]], 0.)
            start = stop
    return actual


@pytest.mark.parametrize('count,schedule', [
    (1, (SYNC,)), (7, (SERIAL,)), (7, (SERIAL[::-1],)), (7, (MIXED,)), (129, (SYNC, SYNC)),
    (7, ((),)), (1, ()), (7, ((('angle',), ('angle',)),)), (7, ((('area',),),)),
])
def test_replay(launch, count, schedule):
    data = _scene(np.float32, count)
    groups = max(map(len, schedule), default=0)
    kernel = _build(data, len(schedule), groups)
    _run(launch, kernel, data, [schedule] * count, groups)


@pytest.mark.parametrize('empty', [*NAMES, 'all'])
def test_kernel_empty_family(launch, empty):
    data = _scene(np.float32, 7)
    for name in NAMES:
        if name == empty or empty == 'all':
            family = data[name]
            data[name] = ScheduleFamily(family.endpoints[:0], *(field[:, :0] for field in family[1:]))
    _run(launch, _build(data, 1, 1), data, [(SYNC,)] * 7, 1)


def test_dynamic_order(launch):
    data = _scene(np.float32, 7)
    kernel = _build(data, 1, 3, width=2)
    schedules = [(SYNC,), (SERIAL,), (SERIAL[::-1],), ((NAMES[::-1],),), ((),), (SYNC,), (SERIAL,)]
    first = _run(launch, kernel, data, schedules, 3)
    second = _run(launch, kernel, data, schedules[1:] + schedules[:1], 3)
    assert np.linalg.norm(first['position'][0] - second['position'][0]) > .01
    assert np.linalg.norm(first['position'][1] - second['position'][1]) > .01


def test_shared_commit(launch):
    data = _scene(np.float32, 2)
    data['position'][:, :3] = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['inv_mass'][:, 2:] = 0
    for name in NAMES:
        data[name].valid[:, 1] = False
        data[name].compliance.fill(0)
    data['area'].rest[:, 0] = 1
    sync = (('distance', 'area'),)
    serial = (('distance',), ('area',))
    actual = _run(launch, _build(data, 2, 2), data, [(sync, sync), (serial, serial)], 2)
    # the synchronous group halves both rows' changes (node 1 carries two rows): both rows hold, as after the serial
    # groups, and each multiplier holds half the impulse
    np.testing.assert_array_equal(actual['position'][:, 1, 0], [1, 1])
    np.testing.assert_array_equal(actual['multiplier'][:, 4], [-0.5, 0])
    np.testing.assert_array_equal(actual['multiplier'][:, 0], [-0.5, -1])
    np.testing.assert_array_equal(actual['residual'][0, :, 4], [0, 0])


def test_no_response(launch):
    data = _scene(np.float32, 4)
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['position'][0] = 0
    data['position'][1, :, 0] = np.arange(5)
    data['position'][1, :, 1:] = 0
    data['distance'].valid[1] = False
    data['inv_mass'][2] = 0
    data['valid'][3, 1] = False
    data['position'][3, 1] = np.nan
    for name in NAMES:
        data[name].rest[3] = np.nan
        data[name].compliance[3] = np.nan
    actual = _run(launch, _build(data, 1, 1), data, [(SYNC,)] * 4, 1)
    np.testing.assert_array_equal(actual['position'].view('u4'), actual['predicted_position'].view('u4'))
    np.testing.assert_array_equal(actual['multiplier'], 0.)
    np.testing.assert_array_equal(actual['residual'][0, :, 2:4], 0.)


def test_nan_node_holds_anchor_kernel(launch):
    clean, broken = _diverged(np.float32)
    kernel = _build(clean, 1, 1)
    expected = _launch(launch, kernel, clean, [(SYNC,)] * 2, 1)
    actual = _launch(launch, kernel, broken, [(SYNC,)] * 2, 1)
    anchor = broken['position'][0, 0].view('u4')
    for name in ('predicted_position', 'position'):
        np.testing.assert_array_equal(actual[name][0, 0].view('u4'), anchor)
    np.testing.assert_array_equal(actual['velocity'][0, 0], 0.)
    assert np.isfinite(np.delete(actual['position'][0], 1, axis=0)).all()
    assert np.isfinite(actual['multiplier']).all()
    for name in kernel.writes:
        np.testing.assert_array_equal(actual[name][1].view('u4'), expected[name][1].view('u4'), err_msg=name)
