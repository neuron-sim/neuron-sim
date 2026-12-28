"""Independent force-space replay of variable-duration distance projection, then the kernel against the reference.

The kernel cases are independent three-frame replays against the reference on both execution paths.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory
from neuron_sim.pbd.scheduling.pbd_variable_history.reference import pbd_variable_history
from neuron_sim.pbd.scheduling.pbd_variable_history.reference import pbd_variable_history as reference


def _chain(dtype=np.float64, count=1):
    position = np.tile(np.array([[0, 0, 0], [1.25, .25, 0], [2, .75, .25], [3, .5, .5]], dtype), (count, 1, 1))
    position[:, 2, 1] += np.arange(count, dtype=dtype) / 512
    return dict(position=position, velocity=np.full_like(position, .0625), acceleration=np.full_like(position, -.125),
                inv_mass=np.tile(np.array([0, 1, .5, 2], dtype), (count, 1)), valid=np.ones((count, 4), bool),
                endpoints=np.array([[0, 1], [1, 2], [2, 3]]), constraint_id=np.array([31, 17, 42]),
                rest_length=np.ones((count, 3), dtype), compliance=np.tile(np.array([.25, .125, 0], dtype), (count, 1)),
                constraint_valid=np.ones((count, 3), bool))


def _replay(data, duration, rounds, history, reset):
    original = data['position'].astype(float)
    weights = data['inv_mass'].astype(float)
    moving = data['valid'] & (weights > 0)
    free = original + duration * (data['velocity'].astype(float) + duration * data['acceleration'].astype(float))
    predicted = np.where(moving[..., None], free, np.where(data['valid'][..., None], original, 0))
    points = predicted.copy()
    force = np.zeros_like(data['compliance'], dtype=float)
    initial = np.zeros_like(force)
    slots = np.full(force.shape, -1, np.intp)
    solved = np.zeros(force.shape, bool)
    ids = np.broadcast_to(data['constraint_id'], force.shape)
    for env, nodes in enumerate(points):
        previous = {}
        if history is not None and not reset[env]:
            for old in np.flatnonzero(history.valid[env]):
                key = (history.constraint_id[env, old], frozenset(history.endpoints[old]),
                       history.rest_length[env, old], history.compliance[env, old])
                # Half the force-preserving seed (see pbd_frame_history).
                previous[key] = old, float(history.multiplier[env, old]) / float(history.timestep)**2 / 2
        # Claims at the prediction; each seed then takes one over the largest number of claimed rows at its
        # movable nodes (the seed moves them all at once).
        hits = np.zeros(len(nodes))
        share = np.ones(len(data['endpoints']))
        for edge, (left, right) in enumerate(data['endpoints']):
            key = (ids[env, edge], frozenset((left, right)), float(data['rest_length'][env, edge]),
                   float(data['compliance'][env, edge]))
            if (rounds and key in previous and data['constraint_valid'][env, edge]
                    and data['valid'][env, [left, right]].all() and np.linalg.norm(nodes[right] - nodes[left])
                    and weights[env, left] + weights[env, right]):
                slots[env, edge] = previous[key][0]
                hits[[left, right]] += 1
        hits[~moving[env]] = 0
        for edge, pair in enumerate(data['endpoints']):
            share[edge] = 1 / max(hits[pair].max(), 1)
        for sweep in range(rounds + 1):
            for edge, (left, right) in enumerate(data['endpoints']):
                if not (data['constraint_valid'][env, edge] and data['valid'][env, [left, right]].all()):
                    continue
                vector = nodes[right] - nodes[left]
                distance = np.linalg.norm(vector)
                mass = weights[env, left] + weights[env, right]
                rest = float(data['rest_length'][env, edge])
                softness = float(data['compliance'][env, edge])
                if not distance or not mass:
                    solved[env, edge] = False
                    continue
                if sweep == 0:
                    if slots[env, edge] < 0:
                        continue
                    increment = previous[(ids[env, edge], frozenset((left, right)), rest, softness)][1]
                    increment *= share[edge]
                    initial[env, edge] = duration**2 * increment
                else:
                    solved[env, edge] = True
                    extension = distance - rest + softness * force[env, edge]
                    increment = -extension / (mass * duration**2 + softness)
                force[env, edge] += increment
                shift = vector * (duration**2 * increment / distance)
                nodes[left] -= weights[env, left] * shift
                nodes[right] += weights[env, right] * shift
    speed = np.where(moving[..., None], (points - original) / duration, 0)
    return predicted, points, speed, slots, initial, solved, np.where(solved, force * duration**2, 0)


def _reference_check(data, duration, rounds, history=None, reset=None):
    dtype = data['position'].dtype
    if reset is None:
        reset = np.zeros(len(data['position']), bool)
    result = pbd_variable_history(duration, **data, iterations=rounds, history=history, reset=reset)
    expected = _replay(data, float(dtype.type(duration)), rounds, history, reset)
    snapshot = result.history
    assert snapshot.timestep == dtype.type(duration)
    np.testing.assert_array_equal(snapshot.constraint_id, np.broadcast_to(data['constraint_id'], snapshot.valid.shape))
    for name in ('endpoints', 'rest_length', 'compliance'):
        np.testing.assert_array_equal(getattr(snapshot, name), data[name], strict=True)
    np.testing.assert_array_equal(result.claimed_slot, expected[3], strict=True)
    np.testing.assert_array_equal(snapshot.valid, expected[5], strict=True)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    ratios = []
    for index, actual in enumerate((*result[:5], snapshot.valid, snapshot.multiplier)):
        if index in (3, 5):
            continue
        assert actual.dtype == dtype
        reference = expected[index]
        if index < 3:
            assert actual[fixed].tobytes() == reference[fixed].astype(dtype).tobytes()
        else:
            inactive = result.claimed_slot < 0 if index == 4 else ~snapshot.valid
            assert actual[inactive].tobytes() == np.zeros_like(actual[inactive]).tobytes()
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        ratios.append(np.max(np.abs(actual.astype(float) - reference) / bound, initial=0))
    assert np.all(np.array(ratios) <= 1), ratios
    return result


@pytest.mark.parametrize('dtype,count', [(np.float64, 7), (np.float32, 129)])
@pytest.mark.parametrize('rounds', [1, 2, 4])
@pytest.mark.parametrize('schedule', [(.5, .5, .5), (.5, .25, .5, .25)])
def test_reference_replay(dtype, count, rounds, schedule):
    data = _chain(dtype, count)
    history = None
    for frame, duration in enumerate(schedule):
        reset = np.arange(count) % 5 == frame
        if frame == 1:
            data['compliance'][::3, 0] *= 2
            data['constraint_valid'][1::4, 1] = False
        if frame == 2:
            data['constraint_valid'][:] = True
            data['valid'][::7, 3] = False
        result = _reference_check(data, duration, rounds, history, reset)
        data.update(position=result.position, velocity=result.velocity)
        history = result.history


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_equilibrium_and_local_reset(dtype):
    data = _chain(dtype, 2)
    data['constraint_valid'][:, 1:] = False
    data['position'][:, 1] = [1.25, 0, 0]
    data['velocity'][:] = data['acceleration'][:] = 0
    data['acceleration'][:, 1, 0] = 1
    old = _reference_check(data, .5, 1).history
    np.testing.assert_array_equal(old.multiplier[:, 0], [-.25, -.25])
    result = _reference_check(data, .25, 3, old, np.array([False, True]))
    np.testing.assert_array_equal(result.claimed_slot[:, 0], [0, -1])
    np.testing.assert_array_equal(result.initial_multiplier[:, 0], [-.03125, 0])     # half the held -.0625
    np.testing.assert_array_equal(result.history.multiplier[:, 0], [-.0625, -.0625])
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    resumed = _reference_check(data, .5, 1, result.history)
    np.testing.assert_array_equal(resumed.initial_multiplier[:, 0], [-.125, -.125])


def test_invalid_edge_cannot_match_material_for_live_id():
    data = _chain()
    saved = _reference_check(data, .5, 1).history
    data['valid'][0, 3] = False
    data['constraint_id'][2] = data['constraint_id'][0]
    data['compliance'][0, [0, 2]] = [.125, .25]
    migrated = _reference_check(data, .25, 1, saved)
    np.testing.assert_array_equal(migrated.claimed_slot, [[-1, 1, -1]])


@pytest.mark.parametrize('change', ['soft', 'rigid', 'rest', 'identity', 'rewire', 'disabled', 'fixed', 'coincident'])
def test_reject_stale_history(change):
    data = _chain()
    previous = _reference_check(data, .4, 2).history
    assert previous.multiplier[0, 0] != 0
    if change == 'soft':
        data['compliance'][0, 0] = np.nextafter(.25, 1.)
    elif change == 'rigid':
        data['compliance'][0, 0] = 0
    elif change == 'rest':
        data['rest_length'][0, 0] = .9
    elif change == 'identity':
        data['constraint_id'][0] = 99
    elif change == 'rewire':
        data['endpoints'][0] = [0, 2]
    elif change == 'disabled':
        data['constraint_valid'][0, 0] = False
    elif change == 'fixed':
        data['inv_mass'][:] = 0
    else:
        data['position'][0, 1] = 0
        data['velocity'][:] = data['acceleration'][:] = 0
    result = _reference_check(data, .3, 2, previous)
    assert result.claimed_slot[0, 0] == -1
    if change == 'disabled':
        data['constraint_valid'][:] = True
        assert _reference_check(data, .2, 1, result.history).claimed_slot[0, 0] == -1


def test_restore_reordered_snapshot():
    data = _chain(count=2)
    first = _reference_check(data, .3, 3)
    saved = FrameHistory(*(value.copy() for value in first.history))
    data.update(position=first.position.copy(), velocity=first.velocity.copy())
    for name in ('rest_length', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, ::-1].copy()
    data['endpoints'] = data['endpoints'][::-1, ::-1].copy()
    data['constraint_id'] = np.array([[42, 17, 31], [42, 17, 90]])
    resumed = _reference_check(data, .2, 2, saved)
    np.testing.assert_array_equal(resumed.claimed_slot, [[2, 1, 0], [2, 1, -1]])
    for before, after in zip(first.history, saved, strict=True):
        np.testing.assert_array_equal(before, after)
    direct = _reference_check(data, .2, 2, first.history)
    for before, after in zip((*direct[:-1], *direct.history), (*resumed[:-1], *resumed.history), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize('empty', [False, True])
def test_free_step(empty):
    data = _chain()
    previous = _reference_check(data, .5, 2).history
    if empty:
        for name in ('constraint_id', 'endpoints'):
            data[name] = data[name][:0]
        for name in ('compliance', 'rest_length', 'constraint_valid'):
            data[name] = data[name][:, :0]
    assert not _reference_check(data, .25, 3 if empty else 0, previous).history.valid.any()


@pytest.mark.parametrize('duration', [0, -.25, np.inf, np.nan])
def test_invalid_duration(duration):
    data = _chain()
    previous = _reference_check(data, .5, 1).history
    with pytest.raises(ValueError, match='timestep'):
        pbd_variable_history(duration, **data, iterations=1, history=previous)
    with pytest.raises(ValueError, match='timestep'):
        pbd_variable_history(.25, **data, iterations=1, history=previous._replace(timestep=duration))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from tests.support import compiled

    if request.param == 'trn2':
        tools = compiled.namespace()

    def run(kernel, *args):
        assert kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size
            counts = tools['instruction_counts'](folder)
            assert sum(counts.values()) > 0
        for name, value in zip(kernel.writes, outputs, strict=True):
            if name in ('history_valid', 'invalid_timestep'):
                assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
        return outputs

    return run


def _inputs(count):
    position = np.tile(np.array([[0, 0, 0], [1.25, .25, 0], [2, .75, .25]], np.float32), (count, 1, 1))
    position[:, 2, 1] += np.arange(count, dtype=np.float32) / 512
    return dict(position=position, velocity=np.full_like(position, .0625), acceleration=np.full_like(position, -.125),
                inv_mass=np.tile(np.array([0, 1, .5], np.float32), (count, 1)), valid=np.ones((count, 3), bool),
                endpoints=np.array([[0, 1], [1, 2]]), constraint_id=np.tile([2**25, -9], (count, 1)),
                rest_length=np.ones((count, 2), np.float32), constraint_valid=np.ones((count, 2), bool),
                compliance=np.tile(np.array([.25, .125], np.float32), (count, 1)), reset=np.zeros(count, bool))


def _kernel_check(actual, expected, data):
    np.testing.assert_array_equal(actual.claimed_slot, expected.claimed_slot)
    for left, right in zip(actual.history[:-1], expected.history[:-1], strict=True):
        np.testing.assert_array_equal(left, right)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, left, right, exact in (
        ('prediction', actual.predicted_position, expected.predicted_position, fixed),
        ('position', actual.position, expected.position, fixed),
        ('velocity', actual.velocity, expected.velocity, fixed),
        ('initial', actual.initial_multiplier, expected.initial_multiplier, expected.claimed_slot < 0),
        ('multiplier', actual.history.multiplier, expected.history.multiplier, ~expected.history.valid),
    ):
        assert left.dtype == right.dtype == np.float32 and left.shape == right.shape
        assert left[exact].tobytes() == right[exact].tobytes()
        target = right.astype(np.float64)
        error = np.abs(left - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target) + 1))
        assert ratio.max() <= 1, name


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count', 'iterations'), [
    ('alternating', 1, 2), ('material', 7, 1), ('reset', 7, 2), ('fixed', 1, 1),
    ('permutation', 7, 2), ('tail', 129, 1), ('free', 7, 0), ('shared_pair', 7, 1),
])
def test_kernel_replay(launch, case, count, iterations):
    from neuron_sim.pbd.scheduling.pbd_variable_history.kernel import pbd_variable_history

    data = _inputs(count)
    if case == 'fixed':
        data['inv_mass'].fill(0)
    if case == 'shared_pair':
        data['endpoints'][1] = (1, 0)
        data['compliance'].fill(.25)
        data['constraint_id'][:, 1] = 2**25 + 1
        data['position'][0, 1] = 0
        data['velocity'][0, 1] = data['acceleration'][0, 1] = 0
    if case == 'tail':
        data['valid'][::5, 2] = False
        data['constraint_valid'][::3, 0] = False
        data['compliance'][1::4, 1] = 0
    actual = expected = None
    for frame, step in enumerate((.5, .25, .5)):
        if frame == 1:
            if case == 'shared_pair':
                data['constraint_id'][::2] = data['constraint_id'][::2, ::-1].copy()
            if case == 'material':
                data['compliance'][::2, 0] = .125
                data['rest_length'][1::2, 1] = .875
            if case == 'reset':
                data['reset'][::2] = True
            if case == 'permutation':
                data['endpoints'] = data['endpoints'][::-1, ::-1].copy()
                for name in ('constraint_id', 'rest_length', 'compliance', 'constraint_valid'):
                    data[name] = data[name][:, ::-1].copy()
                data['constraint_id'][::2, 1] += 1
        if frame == 2:
            data['reset'].fill(False)
        shared = dict(data, timestep=step, iterations=iterations)
        device = shared.copy()
        if frame:
            shared.update(position=expected.position, velocity=expected.velocity, history=expected.history)
            device.update(position=actual.position, velocity=actual.velocity, history=actual.history)
        expected = reference(**shared)
        actual = pbd_variable_history(**device, launch=launch)
        _kernel_check(actual, expected, data)
        if frame and iterations and case != 'fixed':
            assert actual.history.valid.any() and np.any(actual.initial_multiplier != 0)


@pytest.mark.simulator
@pytest.mark.parametrize('duration', [0., -.25, np.inf, np.nan])
def test_invalid_old_timestep(launch, duration):
    from neuron_sim.pbd.scheduling.pbd_variable_history.kernel import pbd_variable_history

    data = _inputs(1)
    first = pbd_variable_history(.5, **data, iterations=1, launch=launch)
    history = first.history._replace(timestep=np.float32(duration))
    with pytest.raises(ValueError, match='timestep'):
        reference(.25, **data, iterations=1, history=history)
    with pytest.raises(ValueError, match='invalid current or history timestep'):
        pbd_variable_history(.25, **data, iterations=1, history=history, launch=launch)
