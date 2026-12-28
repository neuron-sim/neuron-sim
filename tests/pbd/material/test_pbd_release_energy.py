"""Check tensile releases against reduced-mass mechanics and frame replay, then the kernel against the reference.

The kernel cases replay release frames through NKI and compiled trn2 instructions.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory
from neuron_sim.pbd.material.pbd_release_energy.reference import pbd_release_energy
from neuron_sim.pbd.material.pbd_release_energy.reference import pbd_release_energy as kernel_reference
from neuron_sim.pbd.scheduling.pbd_variable_history.reference import pbd_variable_history
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1, edges=((0, 1),)):
    pairs = np.asarray(edges, int).reshape(-1, 2)
    shape = (count, len(pairs))
    position = np.tile(np.array([[0, 0, 0], [3, 4, 0], [6, 3, 2], [2, 0, 1]], dtype), (count, 1, 1))
    history = FrameHistory(dtype(.25), np.tile(np.arange(len(pairs)) + 10, (count, 1)), pairs,
                           np.full(shape, 2, dtype), np.full(shape, .75, dtype), np.ones(shape, bool),
                           np.full(shape, -.125, dtype))
    return dict(position=position, velocity=np.zeros_like(position), inv_mass=np.ones((count, 4), dtype),
                valid=np.ones((count, 4), bool), constraint_valid=np.ones(shape, bool), history=history,
                release=np.ones(shape, bool), return_fraction=np.full(shape, .5, dtype))


def check(actual, expected):
    expected = np.asarray(expected, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (abs(expected) + 1)
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def reference_reference(data):
    history = data['history']
    velocity = data['velocity'].astype(float)
    ledger = np.zeros((4, *history.valid.shape))
    events = np.zeros_like(history.valid)
    for env, points in enumerate(data['position'].astype(float)):
        for slot, (left, right) in enumerate(history.endpoints):
            if not (data['release'][env, slot] and data['constraint_valid'][env, slot]
                    and data['valid'][env, left] and data['valid'][env, right]):
                continue
            events[env, slot] = True
            distance = math.dist(points[left], points[right])
            extension = distance - float(history.rest_length[env, slot])
            if extension <= 0:
                continue
            potential = extension**2 / (2 * float(history.compliance[env, slot]))
            ledger[0, env, slot] = ledger[2, env, slot] = potential
            weights = data['inv_mass'][env, [left, right]].astype(float)
            gain = potential * float(data['return_fraction'][env, slot])
            if not gain or not sum(weights):
                continue
            normal = (points[right] - points[left]) / distance
            speeds = [velocity[env, node] @ normal if weight else 0.
                      for node, weight in zip((left, right), weights, strict=True)]
            reduced = 1 / sum(weights)
            before = speeds[1] - speeds[0]
            after = math.sqrt((.5 * reduced * before**2 + gain) * 2 / reduced)
            center = (weights[1] * speeds[0] + weights[0] * speeds[1]) * reduced
            for index, node in enumerate((left, right)):
                if weights[index]:
                    target = center + (2 * index - 1) * reduced * weights[index] * after
                    velocity[env, node] += normal * (target - speeds[index])
            ledger[1:, env, slot] = gain, potential - gain, reduced * (after - before)
    return velocity, ledger, events


def verify(data):
    expected, ledger, events = reference_reference(data)
    old = data['velocity'].copy()
    result = pbd_release_energy(**data)
    assert result.velocity.dtype == old.dtype
    check(result.velocity, expected)
    for field, value in zip(result[1:5], ledger, strict=True):
        assert field.dtype == old.dtype
        check(field, value)
        assert field[value == 0].tobytes() == np.zeros_like(field[value == 0]).tobytes()
    np.testing.assert_array_equal(result.released, events)
    np.testing.assert_array_equal(result.constraint_valid, data['constraint_valid'] & ~events)
    np.testing.assert_array_equal(result.history.valid, data['history'].valid & ~events)
    np.testing.assert_array_equal(result.history.multiplier, np.where(events, 0, data['history'].multiplier))
    assert old.tobytes() == data['velocity'].tobytes()
    fixed = data['inv_mass'] == 0
    assert old[fixed].tobytes() == result.velocity[fixed].tobytes()
    if old.dtype == np.float64:
        weights = data['inv_mass']
        masses = np.divide(1, weights, where=weights > 0, out=np.zeros_like(weights))[:, :, None]
        gain = (.5 * masses * (result.velocity**2 - old**2)).sum(axis=(1, 2))
        check(gain, ledger[1].sum(axis=1))
        free = ~fixed.any(axis=1)
        check((masses * result.velocity).sum(axis=1)[free], (masses * old).sum(axis=1)[free])
    return result


@pytest.mark.parametrize('weights', [(1, 1), (.25, 2), (0, .5), (2, 0), (0, 0)])
@pytest.mark.parametrize('speed,fraction', [(-3, 0), (-2, .375), (0, 1), (4, .75)])
def test_pair(dtype, weights, speed, fraction):
    data = scene(dtype)
    data['inv_mass'][0, :2] = weights
    data['return_fraction'][:] = fraction
    data['velocity'][0, :2] = [[0, 0, -1], [speed, speed, 2]]
    result = verify(data)
    if not fraction or not sum(weights):
        assert result.velocity.tobytes() == data['velocity'].tobytes()
    else:
        left, right = result.velocity[0, :2]
        assert ((right if weights[1] else 0) - (left if weights[0] else 0)) @ [3, 4, 0] > 0


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('reverse', [False, True])
def test_shared(dtype, count, reverse):
    edges = [(0, 1), (1, 2), (3, 1), (2, 0)]
    data = scene(dtype, count, edges[::-1] if reverse else edges)
    rng = np.random.default_rng(89)
    for name in ('velocity', 'inv_mass', 'return_fraction'):
        field = data[name]
        field[:] = rng.uniform(.125, .875, field.shape)
    data['release'][1::3, 1] = False
    data['constraint_valid'][2::5, 0] = False
    data['valid'][3::7, 2] = False
    data['inv_mass'][4::9, 3] = 0
    verify(data)


@pytest.mark.parametrize('length', [0, 1, 2])
def test_no_extension(dtype, length):
    data = scene(dtype)
    data['position'][0, 1] = [length, 0, 0]
    data['velocity'][0, 1] = [-2, -0., 0]
    with np.errstate(all='raise'):
        result = verify(data)
    assert result.velocity.tobytes() == data['velocity'].tobytes()
    assert result.released.all() and not result.history.valid.any()


def test_repeat_and_reset(dtype):
    data = scene(dtype, 7, [(0, 1), (1, 2)])
    data['release'][:, 1] = False
    first = verify(data)
    data.update(velocity=first.velocity, history=first.history, released=first.released)
    second = pbd_release_energy(**data)
    assert second.velocity.tobytes() == first.velocity.tobytes()
    assert not np.any(second[1:5])
    data['reset'] = np.arange(7) == 3
    third = pbd_release_energy(**data)
    np.testing.assert_array_equal(third.stored[:, 0], data['reset'] * 6)
    np.testing.assert_array_equal(third.history.valid[:, 1], ~data['reset'])
    np.testing.assert_array_equal(third.history.multiplier[:, 1], np.where(data['reset'], 0, -.125))
    assert not np.any(third.history.multiplier[:, 0])
    np.testing.assert_array_equal(data['history'].multiplier[:, 1], -.125)
    data['release'][:] = False
    reset_only = pbd_release_energy(**data)
    np.testing.assert_array_equal(reset_only.released[:, 0], ~data['reset'])
    np.testing.assert_array_equal(reset_only.constraint_valid[:, 0], data['reset'])
    assert not np.any(reset_only[1:5])


def test_unsolved_and_masked(dtype):
    data = scene(dtype, 3)
    data['history'].valid[:] = False
    data['history'].multiplier[:] = 0
    data['valid'][1, 0] = False
    data['constraint_valid'][2] = False
    data['history'].compliance[1:] = np.nan
    data['return_fraction'][1:] = np.nan
    data['inv_mass'][0, 1] = 0
    data['velocity'][0, 0] = [3, 4, 1]
    data['velocity'][0, 1] = [7, 8, -0.]
    result = verify(data)
    np.testing.assert_array_equal(result.stored[:, 0], [6, 0, 0])
    assert result.velocity[0, 0] @ [3, 4, 0] < 0


def test_fast_separation(dtype):
    data = scene(dtype)
    data['position'][0, 1] = [5, 0, 0]
    data['velocity'][0, 1, 0] = 1e5
    result = pbd_release_energy(**data)
    magnitude = float(result.impulse[0, 0])
    assert magnitude > 0
    check(np.array(magnitude * (1e5 + magnitude), dtype), 3)
    assert result.velocity[0, 0, 0] == -magnitude


def test_next_substep(dtype):
    data = scene(dtype, edges=[(0, 1), (2, 3)])
    frame = data['history']
    args = (np.zeros_like(data['position']), data['inv_mass'], frame.rest_length, frame.compliance,
            frame.endpoints, data['valid'], data['constraint_valid'], 1, frame.constraint_id)
    first = pbd_variable_history(.25, data['position'], data['velocity'], *args)
    assert first.history.multiplier.all()
    data.update(position=first.position, velocity=first.velocity, history=first.history)
    data['release'][0, 1] = False
    result = verify(data)
    next_step = pbd_variable_history(.125, first.position, result.velocity, *args, history=result.history)
    np.testing.assert_array_equal(next_step.claimed_slot, [[-1, 1]])
    # Half the force-preserving (1/2)² seed (see pbd_frame_history); the claimed row is alone at its nodes.
    np.testing.assert_array_equal(next_step.initial_multiplier, [[0, first.history.multiplier[0, 1] / 8]])
    detached = pbd_variable_history(.125, first.position, result.velocity, *args[:6], result.constraint_valid,
                                    *args[7:], history=result.history)
    np.testing.assert_array_equal(detached.history.valid, [[False, True]])


def test_empty(dtype):
    verify(scene(dtype, edges=[]))


@pytest.mark.parametrize('name,value', [('compliance', 0), ('compliance', -1), ('rest_length', -1),
                                        ('return_fraction', 1.25), ('return_fraction', -.1),
                                        ('return_fraction', np.nan), ('inv_mass', np.inf)])
def test_invalid(name, value):
    data = scene(np.float64)
    field = data[name] if name in data else getattr(data['history'], name)
    field[:] = value
    with pytest.raises(ValueError):
        pbd_release_energy(**data)


def _scene(count=7, edges=((0, 1),)):
    pairs = np.asarray(edges, np.int32).reshape(-1, 2)
    shape = count, len(pairs)
    points = np.float32([[0, 0, 0], [3, 4, 0], [6, 3, 2], [2, 0, 1]])
    position = np.tile(points, (count, 1, 1))
    history = FrameHistory(np.float32(.25), np.tile(np.arange(len(pairs)) + 2**40, (count, 1)), pairs,
                           np.full(shape, 2, np.float32), np.full(shape, .75, np.float32), np.ones(shape, bool),
                           np.full(shape, -.125, np.float32))
    masses = np.tile(np.float32([1, .25, .5, 2]), (count, 1))
    return dict(position=position, velocity=np.zeros_like(position), inv_mass=masses,
                valid=np.ones((count, 4), bool), constraint_valid=np.ones(shape, bool), history=history,
                release=np.ones(shape, bool), return_fraction=np.full(shape, .5, np.float32))


def _bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), strict=True)


def _check(actual, expected, data):
    for name in ('released', 'constraint_valid'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    for got, want in zip(actual.history, expected.history, strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
        if want.dtype == np.float32:
            _bits(got, want)
    unchanged = np.ones_like(data['valid'])
    for slot, pair in enumerate(data['history'].endpoints):
        for node in pair:
            unchanged[:, node] &= (expected.impulse[:, slot] == 0) | (data['inv_mass'][:, node] == 0)
    _bits(actual.velocity[unchanged], expected.velocity[unchanged])
    for name in ('velocity', 'stored', 'returned', 'dissipated', 'impulse'):
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        if name != 'velocity':
            _bits(got[want == 0], want[want == 0])
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        target = want[finite].astype(np.float64)
        error = abs(got[finite] - target)
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * (1 + abs(target))), initial=0.)
        assert ratio <= 1, (name, ratio)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.material.pbd_release_energy.kernel import pbd_release_energy
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    simulate = _conv.Kernel.simulate_batch
    calls = []
    if request.param == 'trn2':
        tools = compiled.namespace()

    def launch(kernel, *args):
        assert kernel.segment == 'pbd_release_energy' and kernel.sbuf_peak <= _conv.CAPACITY
        calls.append(kernel)
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(len(calls))
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = tools['instruction_counts'](folder)
        assert counts
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def check(data):
        expected = kernel_reference(**data)
        before = len(calls)
        actual = pbd_release_energy(**data)
        assert len(calls) - before == (len(data['position']) + 127) // 128
        _check(actual, expected, data)
        return actual

    return check


@pytest.mark.parametrize('speed', [-2., 3., 1e5])
def test_mixed_mass(run, speed):
    data = _scene(1)
    data['velocity'][0, 1] = [speed, speed, -1.]
    result = run(data)
    assert result.impulse.item() > 0
    assert (result.velocity[0, 1] - result.velocity[0, 0]) @ [3, 4, 0] > 0


@pytest.mark.parametrize('reverse', [False, True])
def test_shared_order(run, reverse):
    edges = [(0, 1), (1, 2), (3, 1), (2, 0)]
    data = _scene(129 if reverse else 7, edges[::-1] if reverse else edges)
    rng = np.random.default_rng(189)
    for name in ('velocity', 'inv_mass', 'return_fraction'):
        field = data[name]
        field[:] = rng.uniform(.125, .875, field.shape)
    data['release'][1::3, 1] = False
    data['constraint_valid'][2::5, 0] = False
    data['valid'][3::7, 2] = False
    data['inv_mass'][4::9, 3] = 0
    run(data)


def test_no_response(run):
    data = _scene()
    data['position'][:3, 1] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    data['velocity'][:, 1] = [-2, -0., 1]
    data['inv_mass'][3, :2] = 0
    data['return_fraction'][4] = 0
    data['inv_mass'][5, 0] = 0
    data['inv_mass'][6, 1] = 0
    result = run(data)
    assert result.released.all() and not result.impulse[:5].any()
    assert (result.dissipated[3:5] > 0).all()


def test_repeat_and_local_reset(run):
    data = _scene(edges=[(0, 1), (1, 2)])
    data['release'][:, 1] = False
    first = run(data)
    data.update(velocity=first.velocity, history=first.history, released=first.released)
    second = run(data)
    assert not np.any(second[1:5])
    _bits(second.velocity, first.velocity)
    data.update(velocity=second.velocity, history=second.history, released=second.released, reset=np.arange(7) < 2)
    data['release'][1, 0] = False
    data['release'][2:, 1] = True
    third = run(data)
    assert third.returned[0, 0] > 0 and not third.released[1].any()
    assert not third.history.valid[:2].any()


def test_masks_and_live_material(run):
    data = _scene()
    data['history'].valid[0] = False
    data['valid'][1, 0] = False
    data['constraint_valid'][2] = False
    data['release'][3] = False
    data['history'].compliance[1:4] = np.nan
    data['return_fraction'][1:4] = np.nan
    data['inv_mass'][1, 0] = np.nan
    data['position'][1, 0] = np.nan
    data['history'].rest_length[4:, 0] = [.5, 1., 3.]
    data['history'].compliance[4:, 0] = [.25, 1., 2.]
    data['position'][5, 1] = [0, 0, 4]
    data['return_fraction'][6] = 1
    result = run(data)
    assert result.returned[0, 0] > 0 and not result.released[1:4].any()


def test_empty_slots(run):
    result = run(_scene(edges=[]))
    assert result.stored.shape == (7, 0)
