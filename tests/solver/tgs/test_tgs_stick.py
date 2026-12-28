"""World-space reference for substep stick history and Coulomb release.

Check every substep of the same resident program at both simulation levels.
"""

from pathlib import Path

import numpy as np
import pytest

from tests.support import compiled
from neuron_sim.solver.tgs.tgs_stick.reference import StickHistory
from neuron_sim.solver.tgs.tgs_stick.reference import tgs_stick
from neuron_sim.solver.tgs.tgs_stick.reference import tgs_stick as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_inputs(dtype, environments=1, slots=1):
    shape = (environments, slots)
    return dict(
        contact_id=np.tile(np.arange(slots), (environments, 1)),
        valid=np.ones(shape, bool),
        tangent=np.broadcast_to(np.eye(2, 3, dtype=dtype), (*shape, 2, 3)).copy(),
        velocity=np.zeros((*shape, 3), dtype),
        response=np.broadcast_to(np.eye(2, dtype=dtype), (*shape, 2, 2)).copy(),
        old_impulse=np.zeros((*shape, 2), dtype),
        normal_impulse=np.full(shape, 16, dtype),
        friction=np.full(shape, 0.5, dtype),
        timestep=0.25,
    )


@pytest.mark.parametrize('motion', [0, 1, -1])
def test_accumulate(dtype, motion):
    data = _reference_inputs(dtype)
    data['velocity'][0, 0] = [1, -0.5, 6]
    initial = tgs_stick(**data)
    data['velocity'][0, 0] = [motion, -0.5 * motion, -7]
    result = tgs_stick(**data, history=initial.history)
    speed = np.array([[[1, -0.5]]])
    np.testing.assert_array_equal(initial.history.offset, speed / 4)
    np.testing.assert_array_equal(result.history.offset, (1 + motion) * speed / 4)
    np.testing.assert_array_equal(result.target, -(1 + motion) * speed)
    np.testing.assert_array_equal(result.impulse, -(1 + 2 * motion) * speed)
    assert result.history.valid.item() and not result.sliding.item()


def test_rest_and_changed_duration(dtype):
    data = _reference_inputs(dtype)
    rest = tgs_stick(**data)
    assert rest.history.valid.item()
    np.testing.assert_array_equal(rest.target, 0)
    np.testing.assert_array_equal(rest.impulse, 0)
    data['velocity'][0, 0] = [1, -1, 0]
    moved = tgs_stick(**data, history=rest.history)
    data['timestep'] = 0.125
    data['velocity'].fill(0)
    held = tgs_stick(**data, history=moved.history)
    np.testing.assert_array_equal(held.target, [[[-2, 2]]])
    np.testing.assert_array_equal(held.history.offset, [[[0.25, -0.25]]])


def test_single_claim(dtype):
    data = _reference_inputs(dtype, slots=3)
    data['contact_id'].fill(8)
    data['velocity'][0, :, 0] = [1, 2, 3]
    old = tgs_stick(**data).history
    data['response'][0, 0] = 0
    data['velocity'].fill(0)
    result = tgs_stick(**data, history=old)
    np.testing.assert_array_equal(result.source, [[-1, 0, -1]])
    np.testing.assert_array_equal(result.target, [[[0, 0], [-1, 0], [0, 0]]])


def test_swap_and_reframe(dtype):
    data = _reference_inputs(dtype, slots=3)
    data['velocity'][0] = [[1, 2, 0], [-2, 1, 0], [0, -1, 0]]
    old = tgs_stick(**data).history
    data['contact_id'][0] = [1, 0, 7]
    data['velocity'].fill(0)
    data['tangent'][0, 0] = [[0, 1, 0], [-1, 0, 0]]
    data['tangent'][0, 1] = [[0, 0, 1], [1, 0, 0]]
    result = tgs_stick(**data, history=old)
    np.testing.assert_array_equal(result.source, [[1, 0, -1]])
    np.testing.assert_array_equal(result.target, [[[-1, -2], [0, -1], [0, 0]]])
    np.testing.assert_array_equal(result.history.offset, -result.target / 4)
    np.testing.assert_array_equal(old.contact_id, [[0, 1, 2]])


@pytest.mark.parametrize('reason', ['lost', 'replaced', 'singular', 'negative', 'slide', 'unloaded', 'smooth'])
def test_release_then_restick(dtype, reason):
    data = _reference_inputs(dtype)
    data['velocity'][0, 0] = [1, 0, 0]
    old = tgs_stick(**data).history
    data['velocity'][0, 0] = [0, 0, 0]
    data['old_impulse'][0, 0] = [4, 4]
    if reason == 'lost':
        data['valid'][:] = False
        for value in data.values():
            if isinstance(value, np.ndarray) and value.dtype == dtype:
                value.fill(np.nan)
    elif reason == 'replaced':
        data['contact_id'][:] = 12
    elif reason in ('singular', 'negative'):
        data['response'][:] = 1 if reason == 'singular' else -np.eye(2)
    elif reason == 'slide':
        data['normal_impulse'][:] = 9
    elif reason == 'unloaded':
        data['normal_impulse'][:] = 0
    else:
        data['friction'][:] = 0
    result = tgs_stick(**data, history=old)
    assert result.sliding.item() == (reason in ('slide', 'unloaded', 'smooth'))
    assert result.history.valid.item() == (reason == 'replaced')
    np.testing.assert_array_equal(result.history.offset, 0)
    if reason == 'slide':
        _reference_check(result.impulse, np.array([[[2.7, 3.6]]]))
        _reference_check(result.delta, np.array([[[-1.3, -0.4]]]))
    elif reason in ('unloaded', 'smooth'):
        np.testing.assert_array_equal(result.impulse, 0)
        np.testing.assert_array_equal(result.delta, -4)
    elif reason != 'replaced':
        np.testing.assert_array_equal(result.impulse, 0 if reason == 'lost' else 4)
        np.testing.assert_array_equal(result.delta, 0)
        np.testing.assert_array_equal(result.target, 0)
    fresh = _reference_inputs(dtype)
    fresh['velocity'][0, 0] = [-1, 1, 0]
    again = tgs_stick(**fresh, history=result.history)
    assert again.source.item() == -1 and again.history.valid.item()
    np.testing.assert_array_equal(again.history.offset, [[[-0.25, 0.25]]])


def test_empty_frame(dtype):
    data = _reference_inputs(dtype, 7)
    data['velocity'].fill(1)
    old = tgs_stick(**data).history
    empty = tgs_stick(**_reference_inputs(dtype, 7, 0), history=old)
    assert empty.history.offset.shape == (7, 0, 2)
    np.testing.assert_array_equal(tgs_stick(**data, history=empty.history).source, -1)


def _reference_check(actual, expected):
    limit = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.abs(actual.astype(np.float64) - expected) / limit
    assert ratio.max() <= 1, ratio.max()


def _reference(data, previous):
    shape = data['valid'].shape
    source = np.full(shape, -1)
    sticking = np.zeros(shape, bool)
    sliding = np.zeros(shape, bool)
    target, impulse, delta, offset = np.zeros((4, *shape, 2))
    cache = {}
    duration = data['timestep']
    for env, slot in np.ndindex(shape):
        index = (env, slot)
        if not data['valid'][index]:
            continue
        response = data['response'][index].astype(float)
        old = data['old_impulse'][index].astype(float)
        if np.linalg.eigvalsh(response).min() <= 0:
            impulse[index] = old
            continue
        key = (env, data['contact_id'][index])
        source[index], world = previous.get(key, (-1, np.zeros(3)))
        basis = data['tangent'][index].astype(float)
        velocity = data['velocity'][index].astype(float)
        displacement = world + duration * velocity
        target[index] = basis @ (-displacement / duration)
        trial = old + np.linalg.solve(response, target[index] - basis @ velocity)
        radius = float(data['friction'][index]) * float(data['normal_impulse'][index])
        length = np.linalg.norm(trial)
        assert abs(length - radius) > 16 * np.finfo(np.float32).eps * (1 + radius)
        if length > radius:
            sliding[index] = True
            impulse[index] = radius * trial / length
        else:
            sticking[index] = True
            impulse[index] = trial
            offset[index] = basis @ displacement
            cache[key] = (slot, (basis.T @ basis) @ displacement)
        delta[index] = impulse[index] - old
    return cache, source, sticking, sliding, target, impulse, delta, offset


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_world_integration(dtype, environments):
    rng = np.random.default_rng(36102)
    previous, history = {}, None
    for step, slots in enumerate([5, 4, 6, 5]):
        data = _reference_inputs(dtype, environments, slots)
        shape = data['valid'].shape
        data['contact_id'][:] = rng.permuted(data['contact_id'], axis=1)
        rotation, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
        data['tangent'][:] = rotation[..., :2, :]
        data['response'][:] = [[1.5, -0.375], [-0.375, 1.25]]
        data['velocity'][:] = rng.uniform(-0.75, 0.75, (*shape, 3))
        data['old_impulse'][:] = rng.uniform(-0.5, 0.5, (*shape, 2))
        data['normal_impulse'][:] = rng.uniform(0.5, 4, shape)
        if step:
            data['valid'][::3, -1] = False
            data['response'][1::3, 0] = 0
        previous, source, sticking, sliding, *expected = _reference(data, previous)
        result = tgs_stick(**data, history=history)
        history = result.history
        np.testing.assert_array_equal(result.source, source)
        np.testing.assert_array_equal(result.sliding, sliding)
        np.testing.assert_array_equal(history.valid, sticking)
        np.testing.assert_array_equal(history.contact_id, np.where(sticking, data['contact_id'], 0))
        np.testing.assert_array_equal(history.tangent, np.where(sticking[..., None, None], data['tangent'], 0))
        outputs = result.target, result.impulse, result.delta, history.offset
        for actual, want in zip(outputs, expected, strict=True):
            assert actual.dtype == dtype
            _reference_check(actual, want)
            inactive = ~(sliding | sticking)
            np.testing.assert_array_equal(actual[inactive], want[inactive])
        np.testing.assert_array_equal(history.offset[~sticking], 0)


CASES = (
    "rest", "swap", "reverse", "claim", "release", "invalid", "absent", "boundary", "initial", "tail",
    "duplicate_history", "reappear", "restick", "tilt", "variable_dt", "coupled",
)


def _kernel_inputs(case, nenv):
    from neuron_sim.solver.tgs.tgs_stick import kernel as tgs_stick

    shape = (nenv, 3, 3)
    ids = np.broadcast_to(np.array([16777216, 16777217, -7], np.int32), shape).copy()
    valid = np.ones(shape, bool)
    frame = np.broadcast_to(np.eye(2, 3, dtype=np.float32), (*shape, 2, 3)).copy()
    velocity = np.zeros((*shape, 3), np.float32)
    velocity[:, 0] = [[1, 2, 0], [-2, 1, 0], [0, -1, 0]]
    response = np.broadcast_to(np.eye(2, dtype=np.float32), (*shape, 2, 2)).copy()
    previous = np.zeros((*shape, 2), np.float32)
    normal = np.full(shape, 32, np.float32)
    friction = np.full(shape, .5, np.float32)
    duration = np.array([.25, .25, .125], np.float32)
    history = None
    if case == "rest":
        velocity.fill(0)
    elif case == "swap":
        ids[:, 1] = [16777217, 16777216, 8]
        frame[:, 1, 0] = [[0, 1, 0], [-1, 0, 0]]
        frame[:, 1, 1] = [[0, 0, 1], [1, 0, 0]]
    elif case == "reverse":
        velocity[:, 1] = velocity[:, 0]
        velocity[:, 2] = -4 * velocity[:, 0]
    elif case == "claim":
        ids.fill(0)
        response[:, 1, 0] = 0
        previous[:, 1, 0] = [2, -1]
    elif case == "release":
        velocity[:, 1, 0] = [3, 4, 0]
        normal[:, 1, :2] = [2, 0]
        friction[:, 1, 2] = 0
        previous[:, 1] = [.75, -.25]
    elif case == "invalid":
        valid[:, 1, 0] = False
        for array in (frame, velocity, response, previous, normal, friction):
            array[~valid] = np.nan
        response[:, 1, 1] = [[1, 1], [1, 1]]
        response[:, 1, 2] = -np.eye(2)
        previous[:, 1, 1:] = [-1, 2]
    elif case == "absent":
        valid.fill(False)
        previous.fill(2)
        history = StickHistory(ids[:, 0].copy(), np.ones_like(valid[:, 0]), frame[:, 0].copy(), previous[:, 0])
    elif case == "boundary":
        velocity.fill(0)
        previous[:, 0] = [3, 4]
        normal[:, 0] = [10, 9, 11]
    elif case == "initial":
        history = StickHistory(ids[:, 0, :2].copy(), valid[:, 0, :2].copy(), frame[:, 0, :2].copy(),
                               np.full((nenv, 2, 2), .125, np.float32))
        ids[:, 0] = [16777217, -7, 16777216]
    elif case == "duplicate_history":
        ids.fill(-7)
        old_valid = valid[:, 0].copy()
        old_valid[:, 0] = False
        offsets = np.broadcast_to(np.array([[np.nan, np.nan], [.25, -.5], [-1, 1]], np.float32), (nenv, 3, 2))
        history = StickHistory(ids[:, 0].copy(), old_valid, frame[:, 0].copy(), offsets)
        valid[:, 0, 0] = False
    elif case == "reappear":
        ids[:, 1, 0] = 42
        valid[:, 1, 1] = False
        ids[:, 2] = ids[:, 0, ::-1]
    elif case == "restick":
        normal[:, 0, 0] = 1
        velocity[:, 1, 0] = [-1, .5, 0]
        velocity[:, 2, 0] = [2, -1, 0]
    elif case == "tilt":
        frame[:, 1] = [[0, 0, 1], [0, -1, 0]]
        velocity[:, 1] = [8, 0, 1]
    elif case == "variable_dt":
        duration[:] = [.125, .25, .5]
        velocity[:] = [1, -.5, 3]
    elif case == "coupled":
        response[:] = [[2, 1], [1, 1]]
        previous[:] = [.5, -.25]
        normal[:, :, 1] = 4
    elif case == "tail":
        rng = np.random.default_rng(136)
        velocity[:] = rng.uniform(-1, 1, velocity.shape)
        previous[:] = rng.uniform(-.5, .5, previous.shape)
        response[:] = [[1.7, -.3], [-.3, 1.2]]
        rotation, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
        frame[:] = rotation[..., :2, :]
        ids[::2, 1] = ids[::2, 0, ::-1]
        valid[1::3, 1, 0] = False
        normal[:, 1, 1] = .25
        duration[:] = [.17, .23, .19]
    return tgs_stick.bind(ids, valid, frame, velocity, response, previous, normal, friction, duration, history)


def _expected(data):
    from neuron_sim.solver.tgs.tgs_stick import kernel as tgs_stick

    history = StickHistory(data.initial_id, data.initial_valid, data.initial_tangent, data.initial_offset)
    results = []
    for step in range(data.valid.shape[1]):
        inputs = [getattr(data, name)[:, step] for name in tgs_stick.BINDING.reads[:8]]
        result = reference(*inputs, data.timestep[0, step, 0], history)
        history = result.history
        results.append((*result[:5], *history))
    return [np.stack(parts, axis=1) for parts in zip(*results, strict=True)]


def _compile(kernel, args, folder):
    compiler = compiled.fresh()
    folder.mkdir()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


def _kernel_check(level, case, folder, nenv):
    from neuron_sim.solver.tgs.tgs_stick import kernel as tgs_stick
    from tests.support import kernel_contract_checks as _testing

    data = _kernel_inputs(case, nenv)
    expected = _expected(data)
    kernel = tgs_stick.build(nslot=3, steps=3, nold=data.initial_valid.shape[1])
    batches = list(kernel.batches(data))
    assert len(batches) == (nenv + 127) // 128
    worst = (0., "", 0)
    for batch, args in enumerate(batches):
        if level == "nki":
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compile(kernel, args, folder / str(batch))
        env = 128 * batch + np.arange(128)
        env[env >= nenv] = 0
        inactive = ~(expected[4][env] | expected[6][env])
        for name, raw, full in zip(kernel.writes, outputs, expected, strict=True):
            wanted = full[env]
            actual = raw.reshape(wanted.shape)
            if wanted.dtype != np.float32:
                np.testing.assert_array_equal(actual, wanted.astype(np.int32), strict=True, err_msg=name)
                continue
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual[inactive], wanted[inactive], err_msg=name)
            if name == "history_tangent":
                np.testing.assert_array_equal(actual, wanted)
            error = np.abs(actual.astype(np.float64) - wanted) / (1 + np.abs(wanted.astype(np.float64)))
            index = np.unravel_index(error.argmax(), error.shape)
            worst = max(worst, (float(error[index]), name, int(env[index[0]])))
            assert np.all(error <= 16 * np.finfo(np.float32).eps), (name, index, actual[index], wanted[index])
            if name in ("history_offset", "history_tangent"):
                np.testing.assert_array_equal(actual[~expected[6][env]], 0)
        if case == "swap":
            np.testing.assert_array_equal(outputs[0][0, 0, 3:6, 0], [1, 0, -1])
        if case == "release":
            np.testing.assert_array_equal(outputs[0][0, 0, 6:, 0], -1)
        if case == "boundary":
            np.testing.assert_array_equal(outputs[6][0, 0, :3, 0], [1, 0, 1])
        if case == "duplicate_history":
            np.testing.assert_array_equal(outputs[0][0, 0, :3, 0], [-1, 1, -1])
        if case == "reappear":
            np.testing.assert_array_equal(outputs[0][0, 0, 6:, 0], [2, -1, -1])
        if case == "restick":
            np.testing.assert_array_equal(outputs[0][0, 0, ::3, 0], [-1, -1, 0])
            np.testing.assert_array_equal(outputs[8][0, 0, 6], [0, 0])
        if case == "tilt":
            np.testing.assert_array_equal(outputs[8][0, 0, 6], [0, .5])
        if case == "variable_dt":
            np.testing.assert_array_equal(outputs[8][0, 0, 6], [.875, -.4375])
        if case == "coupled":
            np.testing.assert_array_equal(outputs[4][0, 0, :3, 0], [0, 1, 0])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("level", (pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)))
def test_resident_history(level, case, tmp_path):
    _kernel_check(level, case, tmp_path, {"rest": 1, "tail": 129}.get(case, 7))


@pytest.mark.simulator
@pytest.mark.parametrize("case", ("tail", "initial", "absent"))
def test_ops_run_on_simulator(case, monkeypatch):
    """``ops.run("tgs_stick", <bind arguments>, device="simulator")``, the ``prepared`` adapter: ``bind``, ``build``
    from the declared build arguments, ``Kernel.simulate``. It returns every output port as ``[env, step, slot,
    ...]`` in its host dtype, equal to the NumPy reference within the kernel tests' bound."""
    from neuron_sim import ops
    from neuron_sim.solver.tgs.tgs_stick import kernel as tgs_stick

    calls = []
    bind = tgs_stick.bind
    monkeypatch.setattr(tgs_stick, "bind", lambda *args: calls.append(args) or bind(*args))
    data = _kernel_inputs(case, 129 if case == "tail" else 7)
    monkeypatch.setattr(tgs_stick, "bind", bind)
    outputs = ops.run("tgs_stick", *calls[0], device="simulator")
    assert list(outputs) == list(tgs_stick.BINDING.writes)
    for name, wanted in zip(tgs_stick.BINDING.writes, _expected(data), strict=True):
        actual = outputs[name]
        assert actual.shape == wanted.shape, (name, actual.shape, wanted.shape)
        if wanted.dtype != np.float32:
            np.testing.assert_array_equal(actual, wanted.astype(actual.dtype), err_msg=name)
            continue
        assert actual.dtype == np.float32, name
        error = np.abs(actual.astype(np.float64) - wanted) / (1 + np.abs(wanted.astype(np.float64)))
        assert np.all(error <= 16 * np.finfo(np.float32).eps), (name, float(error.max()))
