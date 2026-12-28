"""Closed form and dense constraint-space checks for material attachments.

Float32 full-write comparisons, including independently advanced history.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.pbd_cloth_anchor import reference as numpy_ref
from neuron_sim.coupling.deformable.pbd_cloth_anchor import static
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape and actual.dtype == dtype
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


def case(dtype, count=1, links=1):
    def batch(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    position = batch([[1, 1, 1], [-1, .5, -.5]])
    cloth = batch([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, .5]])
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=batch([2, .5]), valid=np.ones((count, 2), bool),
                cloth_position=cloth, cloth_velocity=np.zeros_like(cloth), cloth_acceleration=np.zeros_like(cloth),
                cloth_inv_mass=batch([1, 2, 3, 1]), cloth_valid=np.ones((count, 4), bool),
                particle=np.arange(links), face_nodes=np.array([[0, 1, 2], [2, 1, 3]])[:links],
                weights=batch([[.5, .125, .375], [.25, .5, .25]])[:, :links],
                compliance=batch([.125, .0625])[:, :links], constraint_valid=np.ones((count, links), bool),
                constraint_id=np.array([41, 43])[:links], face_id=np.array([5, 7])[:links], iterations=1)


def test_binding():
    assert numpy_ref.BINDING is static.BINDING
    assert static.BINDING.segment == 'pbd_cloth_anchor' and static.STAGES == ()
    assert static.BINDING.reads == tuple(inspect.signature(numpy_ref.pbd_cloth_anchor).parameters)
    assert static.BINDING.writes == numpy_ref.AnchorStep._fields


@pytest.mark.parametrize('weights', [(1, 0, 0), (0, 0, 1), (0, .5, .5), (.5, .125, .375)])
@pytest.mark.parametrize('soft', [0, .125])
def test_single_link(dtype, weights, soft):
    data = case(dtype)
    data['weights'][:] = weights
    data['compliance'][:] = soft
    result = numpy_ref.pbd_cloth_anchor(**data)
    left, middle, right = weights
    response = 2 + left**2 + 2 * middle**2 + 3 * right**2
    impulse = np.array([2 * middle - 1, 2 * right - 1, -1]) / (response + 4 * soft)
    cloth_move = -np.outer([left, 2 * middle, 3 * right, 0], impulse)
    move = np.outer([2, 0], impulse)
    check(result.response, [[response]], dtype)
    check(result.multiplier, [[impulse]], dtype)
    check(result.position, data['position'] + move, dtype)
    check(result.cloth_position, data['cloth_position'] + cloth_move, dtype)
    check(result.velocity, 2 * move[None], dtype)
    check(result.cloth_velocity, 2 * cloth_move[None], dtype)
    check(result.anchor, [[np.ones(3) + (2 + 4 * soft) * impulse]], dtype)
    cloth_momentum = (result.cloth_velocity[0] / np.array([[1], [2], [3], [1]])).sum(0)
    momentum = result.velocity[0, 0].astype(float) / 2 + cloth_momentum
    check(momentum.astype(dtype), np.zeros(3), dtype)
    np.testing.assert_array_equal(result.reaction, 0)
    np.testing.assert_array_equal(result.cloth_reaction, 0)


def test_support_distribution(dtype):
    data = case(dtype)
    data['cloth_inv_mass'][:] = 0
    result = numpy_ref.pbd_cloth_anchor(**data)
    force = np.array([-.75, -.25, -1]) * 4 / 2.5
    expected = np.outer([.5, .125, .375, 0], force)
    check(result.cloth_reaction[0], expected, dtype)
    check(result.cloth_reaction.sum(axis=1), force[None], dtype)
    np.testing.assert_array_equal(result.cloth_position, data['cloth_position'])
    np.testing.assert_array_equal(result.cloth_velocity, 0)
    wrong = np.outer([1/3, 1/3, 1/3, 0], force)
    with pytest.raises(AssertionError):
        check(wrong.astype(dtype), expected, dtype)


def test_collapse_at_commit(dtype):
    data = case(dtype)
    data['inv_mass'][:] = 0
    data['position'][0, 0] = [1, 1, 0]
    data['weights'][:] = [1, 0, 0]
    data['compliance'][:] = 0
    result = numpy_ref.pbd_cloth_anchor(**data)
    np.testing.assert_array_equal(result.cloth_position[0, 0], [1, 1, 0])
    np.testing.assert_array_equal(result.multiplier[0, 0], [-1, -1, 0])
    np.testing.assert_array_equal(result.reaction[0, 0], [4, 4, 0])
    np.testing.assert_array_equal(result.history.valid, False)
    np.testing.assert_array_equal(result.history.multiplier, 0)


def dense(data, row, seed):
    def join(name):
        return np.concatenate([data[name][row], data['cloth_' + name][row]]).astype(float)

    start, speed, accel, mass = map(join, ('position', 'velocity', 'acceleration', 'inv_mass'))
    step = float(data['timestep'])
    prediction = start + np.where(mass[:, None] > 0, step * speed + step**2 * accel, 0)
    jacobian = np.zeros((len(seed), len(start)))
    incidence = np.zeros_like(jacobian)
    for slot in np.flatnonzero(data['constraint_valid'][row]):
        jacobian[slot, data['particle'][slot]] = 1
        jacobian[slot, 2 + data['face_nodes'][slot]] = -data['weights'][row, slot]
        incidence[slot, [data['particle'][slot], *(2 + data['face_nodes'][slot])]] = 1
    gram = jacobian @ np.diag(mass) @ jacobian.T
    alpha = data['compliance'][row].astype(float)[:, None] / step**2
    # A link counts at its particle and at every face node. Each round scales a link's change by the reciprocal of
    # the largest solved-link count among its nodes, for the multiplier and the motion alike (the plain sum
    # over-shoots a node with several links, which diverges on a mesh); the seed moves all links at once and
    # takes the same fraction.
    counts = np.maximum(incidence[np.diag(gram) > 0].sum(axis=0), 1)
    scale = 1 / np.maximum((incidence * counts).max(axis=1), 1)
    seed = seed * scale[:, None]
    total = seed.astype(float)
    final = prediction + mass[:, None] * (jacobian.T @ total)
    changes = []
    for _ in range(data['iterations']):
        change = -(jacobian @ final + alpha * total) / (np.diag(gram)[:, None] + alpha) * scale[:, None]
        changes.append(change)
        total += change
        final += mass[:, None] * (jacobian.T @ change)
    load = jacobian.T @ total
    support = np.where(mass[:, None] == 0, -load / step**2, 0)
    anchor = -jacobian[:, 2:] @ final[2:]
    return (prediction, final, (final - start) / step, support, anchor, np.diag(gram), changes, total, seed)


def compare(data, result, seed):
    dtype = data['position'].dtype
    fields = [dense(data, row, value) for row, value in enumerate(seed)]
    expected = [np.array(group) for group in zip(*fields, strict=True)]
    for pair, reference in zip(((result.predicted_position, result.predicted_cloth_position),
                                (result.position, result.cloth_position), (result.velocity, result.cloth_velocity),
                                (result.reaction, result.cloth_reaction)), expected[:4], strict=True):
        check(pair[0], reference[:, :2], dtype)
        check(pair[1], reference[:, 2:], dtype)
    for actual, reference in zip((result.anchor, result.response, result.delta_multiplier, result.multiplier),
                                 expected[4:8], strict=True):
        check(actual, reference, dtype)
    check(result.initial_multiplier, expected[8], dtype)
    check(result.history.multiplier, expected[7], dtype)
    np.testing.assert_array_equal(result.history.valid, data['constraint_valid'])
    return expected[7]


@pytest.mark.parametrize('count,rounds,shared', [(1, 1, False), (7, 2, True), (129, 5, False)])
def test_shared_edge(dtype, count, rounds, shared):
    data = case(dtype, count, 2)
    data['iterations'] = rounds
    if shared:
        data['particle'][1] = 0
    rng = np.random.default_rng(78)
    for name in ('velocity', 'cloth_velocity', 'acceleration', 'cloth_acceleration'):
        data[name][:] = rng.integers(-8, 9, data[name].shape) / 16
    data['constraint_valid'][1::4, 0] = False
    data['cloth_inv_mass'][2::3, 1] = 0
    data['inv_mass'][3::5, 1] = 0
    original = {key: np.copy(value) for key, value in data.items()}
    result = numpy_ref.pbd_cloth_anchor(**data)
    compare(data, result, np.zeros_like(data['weights']))
    for key, value in original.items():
        np.testing.assert_array_equal(data[key], value)
    for prefix in ('', 'cloth_'):
        fixed = data[prefix + 'inv_mass'] == 0
        np.testing.assert_array_equal(getattr(result, prefix + 'position')[fixed], data[prefix + 'position'][fixed])
        np.testing.assert_array_equal(getattr(result, prefix + 'velocity')[fixed], 0)


def test_history(dtype):
    data = case(dtype, 7, 2)
    data['iterations'] = 3
    data['cloth_velocity'][:, 1] = [.5, -.25, .125]
    first = numpy_ref.pbd_cloth_anchor(**data)
    previous = compare(data, first, np.zeros_like(data['weights']))
    for name in ('position', 'cloth_position', 'velocity', 'cloth_velocity'):
        data[name] = getattr(first, name).copy()
    for name in ('constraint_id', 'particle', 'face_id', 'face_nodes'):
        data[name] = data[name][::-1].copy()
    for name in ('weights', 'compliance'):
        data[name] = data[name][:, ::-1].copy()
    data['timestep'] = dtype(1)
    data['compliance'] *= 2
    data['face_id'] = np.tile(data['face_id'], (7, 1))
    data['face_id'][1, 0] += 10
    data['constraint_valid'][2, 0] = False
    data['weights'][3, 0] = [.5, .25, .25]
    data['compliance'][4, 0] = 0
    data['cloth_position'][:, 3, 2] += .25
    data['history'] = first.history
    second = numpy_ref.pbd_cloth_anchor(**data)
    slots = np.tile([1, 0], (7, 1))
    slots[1:5, 0] = -1
    np.testing.assert_array_equal(second.claimed_slot, slots)
    seed = previous[:, ::-1]           # half the force-preserving 2 * previous (compliance doubled), before scaling
    seed[1:5, 0] = 0
    compare(data, second, seed)
    data['history'] = second.history
    for name in ('position', 'cloth_position', 'velocity', 'cloth_velocity'):
        data[name] = getattr(second, name)
    data['constraint_valid'][2, 0] = True
    third = numpy_ref.pbd_cloth_anchor(**data)
    assert third.claimed_slot[2, 0] == -1
    np.testing.assert_array_equal(third.initial_multiplier[2, 0], 0)
    np.testing.assert_array_equal(third.claimed_slot[:, 1], 1)


@pytest.mark.parametrize('reason', ['fixed', 'zero_gradient', 'disabled', 'invalid', 'collapsed', 'zero_rounds'])
def test_no_response(dtype, reason):
    data = case(dtype)
    data['history'] = numpy_ref.pbd_cloth_anchor(**data).history
    if reason == 'fixed':
        data['inv_mass'][:] = data['cloth_inv_mass'][:] = 0
        data['velocity'][:] = data['cloth_velocity'][:] = 4
    elif reason == 'zero_gradient':
        data['inv_mass'][:, 0] = data['cloth_inv_mass'][:, 0] = 0
        data['weights'][:] = [1, 0, 0]
    elif reason == 'disabled':
        data['constraint_valid'][:] = False
        data['face_nodes'][:] = -1
        data['weights'][:] = np.nan
    elif reason == 'invalid':
        data['cloth_valid'][:, 0] = False
        data['cloth_position'][:, 0] = np.nan
    elif reason == 'collapsed':
        data['cloth_position'][:, 2] = [1, 0, 0]
    else:
        data['iterations'] = 0
    result = numpy_ref.pbd_cloth_anchor(**data)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.cloth_position, np.nan_to_num(data['cloth_position']))
    np.testing.assert_array_equal(result.claimed_slot, -1)
    for field in (result.velocity, result.cloth_velocity, result.reaction, result.cloth_reaction,
                  result.initial_multiplier, result.delta_multiplier, result.multiplier,
                  result.history.valid, result.history.multiplier):
        np.testing.assert_array_equal(field, 0)


def test_empty(dtype):
    data = case(dtype, 7, 0)
    data['acceleration'][:] = 2
    data['cloth_velocity'][:] = -1
    result = numpy_ref.pbd_cloth_anchor(**data)
    np.testing.assert_array_equal(result.position, data['position'] + .5)
    np.testing.assert_array_equal(result.cloth_position, data['cloth_position'] - .5)
    assert result.delta_multiplier.shape == (7, 1, 0, 3)


@pytest.mark.parametrize('field,value', [('weights', [-1, 1, 1]), ('weights', [.5, .25, .5]),
                                         ('compliance', -1), ('particle', -1), ('constraint_id', 1),
                                         ('iterations', -1), ('timestep', 0)])
def test_reject(dtype, field, value):
    data = case(dtype, 1, 2)
    if field in ('iterations', 'timestep'):
        data[field] = value
    else:
        data[field][:] = value
    with pytest.raises(ValueError):
        numpy_ref.pbd_cloth_anchor(**data)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from nki import _config

    from tests.support import kernel_contract_checks as _testing

    builds = []
    if request.param == 'trn2':
        tools = compiled.namespace()

    def run(kernel, *args):
        assert kernel.sbuf_peak <= 212984
        assert kernel.reads == numpy_ref.BINDING.reads and kernel.writes == numpy_ref.BINDING.writes
        if builds:
            assert kernel is builds[0]
        builds.append(kernel)
        if request.param == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(builds))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            report = segment_resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= 212984
            assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        assert np.isin(outputs[-2], (0, 1)).all()
        return outputs

    yield run
    assert builds


def _case(count, rounds=2):
    rng = np.random.default_rng(178)

    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    data = dict(timestep=np.float32(.5), iterations=rounds, position=batch([[1, 1, 1], [-1, .5, -.5]]),
                cloth_position=batch([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, .5]]),
                inv_mass=batch([1, .5]), cloth_inv_mass=batch([1, 2, .5, 1]),
                particle=batch([0, 0], np.int32), face_nodes=batch([[0, 1, 2], [2, 1, 3]], np.int64),
                constraint_valid=batch([True, True], bool), constraint_id=batch([2**40, 2**40 + 1], np.int64),
                face_id=batch([2**31 + 1, -2], np.int64), compliance=batch([.125, .25]),
                weights=batch([[.5, .125, .375], [.25, .5, .25]]))
    for prefix in ('', 'cloth_'):
        shape = data[prefix + 'position'].shape
        data[prefix + 'valid'] = np.ones(shape[:2], bool)
        for name in ('velocity', 'acceleration'):
            data[prefix + name] = rng.uniform(-.125, .125, shape).astype(np.float32)
    return data


def _check(actual, expected, data):
    worst = 0.
    for result, target in ((actual, expected), (actual.history, expected.history)):
        assert result._fields == target._fields
        for name in target._fields:
            if name == 'history':
                continue
            got, want = getattr(result, name), getattr(target, name)
            assert got.shape == want.shape and got.dtype == want.dtype
            if want.dtype != np.float32 or (result is actual.history and name != 'multiplier'):
                np.testing.assert_array_equal(got, want, strict=True)
                continue
            assert np.isfinite(got).all()
            ratio = np.abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + np.abs(want)))
            worst = max(worst, ratio.max(initial=0))
            assert worst <= 1, (name, worst)
    for prefix in ('', 'cloth_'):
        fixed = ~data[prefix + 'valid'] | (data[prefix + 'inv_mass'] == 0)
        start = np.where(data[prefix + 'valid'][..., None], data[prefix + 'position'], 0.)
        for field in ('predicted_' + prefix + 'position', prefix + 'position'):
            assert getattr(actual, field)[fixed].tobytes() == start[fixed].tobytes()
        assert getattr(actual, prefix + 'velocity')[fixed].tobytes() == bytes(start[fixed].nbytes)
    inactive = (expected.response == 0) | (data['iterations'] == 0)
    for field in ('initial_multiplier', 'multiplier', 'response'):
        np.testing.assert_array_equal(getattr(actual, field)[inactive], getattr(expected, field)[inactive])
    np.testing.assert_array_equal(actual.delta_multiplier.swapaxes(1, 2)[inactive], 0)
    np.testing.assert_array_equal(actual.history.multiplier[~expected.history.valid], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('scene,count,rounds', [
    ('shared', 7, 3), ('fixed_particle', 1, 2), ('fixed_cloth', 7, 2), ('fixed_all', 1, 1),
    ('zero_gradient', 7, 1), ('disabled', 7, 2), ('invalid', 7, 2), ('degenerate', 7, 1),
    ('collapse', 1, 1), ('zero_rounds', 7, 0), ('empty', 7, 2), ('broadcast', 7, 2),
])
def test_step(launch, scene, count, rounds):
    from neuron_sim.coupling.deformable.pbd_cloth_anchor import kernel as device

    data = _case(count, rounds)
    if scene in ('fixed_particle', 'fixed_all', 'collapse'):
        data['inv_mass'].fill(0)
        data['position'][:, 1, 2] = -0.
    if scene in ('fixed_cloth', 'fixed_all'):
        data['cloth_inv_mass'].fill(0)
    if scene == 'shared':
        data['cloth_inv_mass'][::2, 1] = 0
        data['weights'][:] = np.random.default_rng(13).dirichlet([1, 2, 3], (count, 2))
    elif scene == 'zero_gradient':
        data['inv_mass'][:, 0] = data['cloth_inv_mass'][:, 1] = 0
        data['weights'][:] = [0, 1, 0]
    elif scene == 'disabled':
        data['constraint_valid'][::2] = False
        data['face_nodes'][::2] = -999
        data['particle'][::2] = 100
        data['weights'][::2] = np.nan
        data['compliance'][::2] = np.inf
    elif scene == 'invalid':
        data['cloth_valid'][::2, 0] = False
        data['cloth_position'][::2, 0] = data['cloth_inv_mass'][::2, 0] = np.nan
        data['valid'][1::2, 0] = False
    elif scene == 'degenerate':
        data['cloth_velocity'].fill(0)
        data['cloth_acceleration'].fill(0)
        data['cloth_position'][:, 2] = [1, 0, 0]
        data['cloth_position'][::2, 2, 1] = 2.**-25
    elif scene == 'collapse':
        data['cloth_velocity'].fill(0)
        data['cloth_acceleration'].fill(0)
        data['position'][0, 0] = [1, 1, 0]
        data['weights'][0, 0] = [1, 0, 0]
        data['compliance'].fill(0)
        data['constraint_valid'][0, 1] = False
    elif scene in ('empty', 'broadcast'):
        for name in numpy_ref.BINDING.reads[11:18]:
            if scene == 'empty':
                data[name] = data[name][:, :0]
            elif name != 'constraint_valid':
                data[name] = data[name][0]
    expected = numpy_ref.pbd_cloth_anchor(**data)
    result = device.pbd_cloth_anchor(**data, launch=launch)
    _check(result, expected, data)
    if scene == 'collapse':
        assert result.multiplier.any() and not result.history.valid.any()


def _advance(data, previous):
    if previous is None:
        return data
    return dict(data, position=previous.position, velocity=previous.velocity, cloth_position=previous.cloth_position,
                cloth_velocity=previous.cloth_velocity, history=previous.history)


@pytest.mark.simulator
def test_resize_history(launch):
    from neuron_sim.coupling.deformable.pbd_cloth_anchor import kernel as device

    data = _case(7)
    for name in numpy_ref.BINDING.reads[11:18]:
        data[name] = data[name][:, :1]
    data['timestep'] = np.float32(.35)
    data['compliance'].fill(.09375)
    prior = {name: np.repeat(data[name], 3, axis=1) for name in numpy_ref.AnchorHistory._fields[1:7]}
    prior['constraint_id'] += np.array([1, 0, 2])
    prior['compliance'].fill(.125)
    data['history'] = numpy_ref.AnchorHistory(timestep=np.float32(.45), **prior, valid=np.ones((7, 3), bool),
                                              multiplier=np.arange(63, dtype=np.float32).reshape(7, 3, 3) / 64)
    expected = numpy_ref.pbd_cloth_anchor(**data)
    actual = device.pbd_cloth_anchor(**data, launch=launch)
    _check(actual, expected, data)
    np.testing.assert_array_equal(actual.claimed_slot, 1)


@pytest.mark.simulator
def test_replay(launch):
    from neuron_sim.coupling.deformable.pbd_cloth_anchor import kernel as device

    data = _case(129)
    data['particle'][::2, 1] = 1
    data['cloth_acceleration'][128, 3, 2] = 1
    data['compliance'][::4, 1] = 0
    actual = expected = None
    for frame, step in enumerate((.5, .25, .5)):
        data['timestep'] = np.float32(step)
        if frame == 1:
            for name in numpy_ref.BINDING.reads[11:18]:
                data[name] = data[name][:, ::-1].copy()
            data['face_id'][1::9, 0] += 2**32
            data['particle'][2::9, 0] ^= 1
            data['face_nodes'][3::9, 0] = [0, 2, 3]
            data['weights'][4::9, 0] = [.25, .25, .5]
            data['compliance'] *= 2
            data['compliance'][5::9, 0] = 0
            data['constraint_valid'][6::9, 0] = False
            data['constraint_id'][7::9, 0] += 2**32
            data['cloth_inv_mass'][8::9, 1] = 0
            data['cloth_acceleration'][:, 2, 2] += .5
        if frame == 2:
            data['constraint_valid'].fill(True)
            data['inv_mass'][::3, 0] = 0
        inputs = _advance(data, expected)
        expected = numpy_ref.pbd_cloth_anchor(**inputs)
        device_inputs = _advance(data, actual)
        actual = device.pbd_cloth_anchor(**device_inputs, launch=launch)
        _check(actual, expected, device_inputs)
        if frame:
            _check(actual, numpy_ref.pbd_cloth_anchor(**device_inputs), device_inputs)
        if frame == 1:
            np.testing.assert_array_equal(actual.claimed_slot[:9, 0], [1, -1, -1, -1, -1, -1, -1, -1, 1])
            assert actual.initial_multiplier[128, 1].any()
        if frame == 2:
            assert actual.claimed_slot[6, 0] == -1
