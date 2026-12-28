"""Closed-form two-body checks and a scalar center-of-mass sweep.

Parity with the reference on real NKI simulator and trn2 compiler-side launches.
"""

from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_phase_exchange.reference import mpm_phase_exchange
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check_response(actual, expected):
    peak = 0.0
    for value, answer in zip(actual, expected, strict=True):
        bound = 16 * np.finfo(value.dtype).eps * (np.abs(answer) + 1)
        ratio = np.abs(value.astype(float) - answer) / bound
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max())


def single_node(mass, velocity, gradient, friction):
    material = np.arange(mass.shape[-1])[None]
    nodes = np.zeros((*material.shape, 1), dtype=int)
    return mpm_phase_exchange(
        mass, mass[..., None] * velocity, gradient, friction, material, nodes,
        np.ones_like(nodes, dtype=mass.dtype), material >= 0, nodes == 0,
    )


@pytest.mark.parametrize(('closing', 'friction', 'removed'), [
    (4, 0, 0), (4, 0.5, 2), (4, 1.25, 5), (4, 2, 5), (-4, 2, 0), (0, 2, 0),
], ids=['free', 'slide', 'limit', 'stick', 'separate', 'graze'])
def test_two_masses(dtype, closing, friction, removed):
    mass = np.array([[[1, 3]]], dtype=dtype)
    velocity = np.array([[[[closing, 3, 4], [0, 0, 0]]]], dtype=dtype) + dtype(1)
    gradient = np.array([[[[-2, 1, 0], [6, 3, 0]]]], dtype=dtype)
    outgoing, impulse, grid, pic = single_node(mass, velocity, gradient, friction)
    transfer = 0.75 * np.array([max(0, closing), 3 * removed / 5, 4 * removed / 5])
    expected = np.array([[-transfer, transfer]])[None]
    incoming = mass[..., None] * velocity
    target = velocity + expected / mass[..., None]
    actual = outgoing, impulse, grid, pic
    answers = incoming + expected, expected, target, target[:, 0]
    for value in actual:
        assert value.dtype == dtype
    check_response(actual, answers)
    if removed in (0, 5):
        for value, answer in zip(actual, answers, strict=True):
            np.testing.assert_array_equal(value, answer.astype(dtype), strict=True)
    np.testing.assert_array_equal(outgoing.sum(axis=2), incoming.sum(axis=2))
    assert grid[0, 0, 0, 0] <= grid[0, 0, 1, 0]


@pytest.mark.parametrize('reverse', [False, True])
def test_oblique_normal(dtype, reverse):
    order = [1, 0] if reverse else [0, 1]
    mass = np.array([[[2, 2]]], dtype=dtype)
    velocity = np.array([[[[3, 4, 5], [0, 0, 0]]]], dtype=dtype)
    gradient = np.array([[[[-6, 0, 0], [0, 8, 0]]]], dtype=dtype)
    _, impulse, grid, _ = single_node(mass, velocity[:, :, order], gradient[:, :, order], 0.5)
    np.testing.assert_array_equal(impulse[0, 0, order], [[-3, -4, -2.5], [3, 4, 2.5]])
    np.testing.assert_array_equal(grid[0, 0, order], [[1.5, 2, 3.75], [1.5, 2, 1.25]])


@pytest.mark.parametrize('empty', [False, True])
def test_degenerate_and_empty(dtype, empty):
    mass = np.array([[[1, 2, 0]]], dtype=dtype)
    if empty:
        mass.fill(0)
    momentum = np.array([[[[5, 1, 0], [2, 0, 0], [99, 99, 99]]]], dtype=dtype)
    gradient = np.array([[[[1, 2, 3], [2, 4, 6], [8, 0, 0]]]], dtype=dtype)
    material = np.arange(3)[None]
    nodes = np.zeros((1, 3, 1), dtype=int)
    with np.errstate(all='raise'):
        outgoing, impulse, grid, pic = mpm_phase_exchange(
            mass, momentum, gradient, 1, material, nodes, np.ones_like(nodes, dtype=dtype), material >= 0, nodes == 0
        )
    expected = np.zeros_like(momentum)
    if not empty:
        expected[0, 0, :2] = [[5, 1, 0], [1, 0, 0]]
    np.testing.assert_array_equal(outgoing, momentum)
    np.testing.assert_array_equal(impulse, 0)
    np.testing.assert_array_equal(grid, expected)
    np.testing.assert_array_equal(pic, expected[:, 0])


def test_tiny_direction_does_not_use_fallback_axis(dtype):
    mass = np.ones((1, 1, 2), dtype=dtype)
    velocity = np.array([[[[3, 0, 0], [-1, 0, 0]]]], dtype=dtype)
    gradient = np.zeros_like(velocity)
    gradient[0, 0, 1, 0] = 1e-16
    _, impulse, grid, _ = single_node(mass, velocity, gradient, 1)
    np.testing.assert_array_equal(impulse, 0)
    np.testing.assert_array_equal(grid, velocity)


@pytest.mark.parametrize(('phase', 'node'), [(-1, 0), (1, 0), (0, -1), (0, 1)])
def test_invalid_active_index(phase, node):
    mass = np.ones((1, 1, 1))
    momentum = np.zeros((1, 1, 1, 3))
    with pytest.raises(IndexError, match='active'):
        mpm_phase_exchange(
            mass, momentum, momentum, 0, np.array([[phase]]), np.array([[[node]]]), mass, mass[..., 0] > 0, mass > 0
        )


def reference(mass, momentum, gradient, friction, material, nodes, weight, valid, enabled):
    mass, momentum, gradient = (array.astype(float) for array in (mass, momentum, gradient))
    grid = np.zeros_like(momentum)
    pic = np.zeros((*material.shape, 3))
    for env, node in np.ndindex(mass.shape[:2]):
        masses = mass[env, node]
        speeds = grid[env, node]
        slopes = gradient[env, node]
        present = np.flatnonzero(masses)
        for phase in present:
            speeds[phase] = momentum[env, node, phase] / masses[phase]
        for first, second in combinations(present, 2):
            left, right = masses[first], masses[second]
            axis = left * slopes[second] - right * slopes[first]
            difference = speeds[second] - speeds[first]
            if difference @ axis >= 0:
                continue
            normal = axis / np.linalg.norm(axis)
            rate = difference @ normal
            slip = difference - rate * normal
            length = np.linalg.norm(slip)
            if length:
                slip *= max(0, 1 + rate * friction[env, node] / length)
            center = (left * speeds[first] + right * speeds[second]) / (left + right)
            speeds[first] = center - right * slip / (left + right)
            speeds[second] = center + left * slip / (left + right)
    for env, particle, slot in np.ndindex(nodes.shape):
        key = env, particle, slot
        if valid[env, particle] and enabled[key] and weight[key] > 0:
            pic[env, particle] += weight[key] * grid[env, nodes[key], material[env, particle]]
    outgoing = grid * mass[..., None]
    return outgoing, outgoing - momentum, grid, pic


def test_skew_three_phase(dtype):
    mass = np.array([[[2, 3, 5]]], dtype=dtype)
    gradient = np.array([[[[-4, 1, 0], [1, -3, 2], [6, 4, -1]]]], dtype=dtype)
    momentum = np.array([[[[7, 2, -1], [1, 6, 0], [-4, -2, 3]]]], dtype=dtype)
    friction = np.array([[0.3]], dtype=dtype)
    material = np.arange(3)[None]
    nodes = np.zeros((1, 3, 1), dtype=int)
    weight = np.ones_like(nodes, dtype=dtype)
    args = mass, momentum, gradient, friction, material, nodes, weight, material >= 0, nodes == 0
    expected = reference(*args)
    actual = mpm_phase_exchange(*args)
    check_response(actual, expected)
    residual = actual[0].astype(float).sum(axis=2) - momentum.sum(axis=2)
    scale = np.abs(expected[0]).sum(axis=2) + np.abs(momentum).sum(axis=2)
    ratio = np.abs(residual) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_ordered_sweep_and_pic(dtype, count):
    def batch(values, kind=dtype):
        return np.repeat(np.array(values, dtype=kind)[None], count, axis=0)

    mass = batch([[1, 1, 1, 1], [2, 0, 2, 2]])
    mass[1::3, 0, 1] = 0
    velocity = batch([[[8, 0, 3], [4, 0, 1], [2, 0, -2], [-2, 0, 0]],
                      [[1, 0, 0], [0, 0, 0], [5, 0, 2], [6, 0, 1]]])
    velocity[..., 1] = np.arange(count)[:, None, None] / 8
    momentum = mass[..., None] * velocity
    gradient = np.zeros_like(momentum)
    gradient[..., 0] = [[-2, -1, 1, 3], [3, 0, -1, -2]]
    friction = batch([0.25, 1])
    friction[::2, 1] = 0
    nodes = batch([[0, 1, 0], [1, 0, -1], [0, 1, 99], [1, 1, 0], [-1, -1, -1]], int)
    weight = batch([[0.25, 0.5, 0.25], [0.5, 0.5, 0], [0.25, 0.25, 1], [0.5, 0.25, 0.25], [1, 1, 1]])
    material = batch([3, 1, 2, 0, -1], int)
    args = mass, momentum, gradient, friction, material, nodes, weight, material >= 0, nodes != 99
    expected = reference(*args)
    before = momentum.copy()
    with np.errstate(all='raise'):
        actual = mpm_phase_exchange(*args)
    np.testing.assert_array_equal(momentum, before)
    for value, answer in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, answer.astype(dtype), strict=True)
    np.testing.assert_array_equal(actual[0].sum(axis=2), before.sum(axis=2))
    np.testing.assert_array_equal(actual[1].sum(axis=2), 0)


LIMIT = 16 * np.finfo(np.float32).eps


def _inputs(nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype=dtype)[None], nenv, axis=0)

    mass = batch([[2, 3, 5], [1, 3, 0], [1, 3, 0], [1, 3, 0], [1, 3, 0], [0, 0, 0], [2, 2, 2], [1, 1, 1]])
    mass[1::2, 0, 1] = 4
    momentum = np.zeros((*mass.shape, 3), np.float32)
    gradient = np.zeros_like(momentum)
    momentum[:, 0] = [[7, 2, -1], [1, 6, 0], [-4, -2, 3]]
    gradient[:, 0] = [[-4, 1, 0], [1, -3, 2], [6, 4, -1]]
    gradient[2::3, 0] *= -1
    momentum[:, 1:5, 0] = [4, 3, 4]
    momentum[:, 1:6, 2] = [99, -7, 5]
    gradient[:, 1:5, 0, 0] = -1
    gradient[:, 3] *= -1
    gradient[:, 4, 0, 0] = -1e-16
    momentum[:, 6:, :, 0] = [8, 4, -2]
    gradient[:, 6] = [1, 2, 3]
    gradient[:, 7, :, 0] = [-1, 0, 1]
    momentum[:, 7, :, 1] = np.arange(nenv)[:, None] / 8
    friction = batch([.3, .5, 2, 1, 1, 0, 1, 0])
    friction[1::2, 0] = .125
    material = batch([0, 1, 2, 0, -1, 2, 1], np.int32)
    material[1::2, 3] = 1
    index = batch([[0, 7, 0], [1, 2, 3], [0, 7, 1], [7, 99, -1], [-1, 42, 0], [5, 1, 2], [0, 3, 7]], np.int32)
    weight = batch([[.25, .5, .25], [.5, .25, .5], [.25, .25, 1], [.5, 2, -1], [1, 1, 1], [1, 1, 1], [0, .5, 1]])
    valid = material >= 0
    valid[2::3, 1] = False
    enabled = index != 99
    enabled[1::2, 0, 1] = False
    return mass, momentum, gradient, friction, material, index, weight, valid, enabled


def _launch(kernel, inputs, level, folder):
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.domain.mpm_phase_exchange.kernel import BINDING

    data = SimpleNamespace(nenv=len(inputs[0]), **dict(zip(BINDING.reads, inputs, strict=True)))
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for number, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            with simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            artifacts = folder / str(number)
            artifacts.mkdir()
            neff, result = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                 simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            counts = tools['instruction_counts'](artifacts)
            assert counts['GATHER'] > 0 and counts['RECIPROCAL'] > 0
        assert len(result) == 4
        batches.append(result)
    assert len(batches) == (data.nenv + 127) // 128
    expected = mpm_phase_exchange(*inputs)
    outputs = []
    for parts, reference in zip(zip(*batches, strict=True), expected, strict=True):
        physical = np.concatenate(parts)
        assert physical.dtype == np.float32 and physical.shape[:2] == (128 * len(batches), 1)
        full = physical.reshape(-1, *reference.shape[1:])
        tail = full[data.nenv:]
        np.testing.assert_array_equal(tail, np.broadcast_to(full[0], tail.shape), strict=True)
        outputs.append(full[:data.nenv])
    return inputs, outputs, expected


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=[1, 7, 129])
def frame(request, level, tmp_path_factory):
    from neuron_sim.mpm.domain.mpm_phase_exchange.kernel import build

    inputs = _inputs(request.param)
    kernel = build(nnode=8, nphase=3, nparticle=7, nneighbor=3)
    return _launch(kernel, inputs, level, tmp_path_factory.mktemp('phase'))


def _check(actual, reference):
    target = reference.astype(np.float64)
    ratio = np.abs(actual - target) / (LIMIT * (np.abs(target) + 1))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (worst, actual[worst], reference[worst], ratio.max())


@pytest.mark.parametrize('field', range(4), ids=('outgoing', 'impulse', 'velocity', 'particle_velocity'))
def test_fields(frame, field):
    _, outputs, expected = frame
    _check(outputs[field], expected[field])


def test_no_response(frame):
    inputs, (outgoing, impulse, velocity, _), expected = frame
    empty = inputs[0] == 0
    np.testing.assert_array_equal(outgoing[empty], inputs[1][empty])
    np.testing.assert_array_equal(velocity[empty], 0)
    np.testing.assert_array_equal(impulse[empty], 0)
    for actual, reference in zip((outgoing, impulse, velocity), expected[:3], strict=True):
        np.testing.assert_array_equal(actual[:, 3:7], reference[:, 3:7], strict=True)
    np.testing.assert_array_equal(impulse[2::3, 0], 0)


def test_slide_stick_and_order(frame):
    _, (_, impulse, velocity, _), _ = frame
    _check(impulse[:, 1, 1], np.broadcast_to([3., .9, 1.2], impulse[:, 1, 1].shape))
    np.testing.assert_array_equal(impulse[:, 2, 1], np.broadcast_to([3, 2.25, 3], impulse[:, 2, 1].shape))
    np.testing.assert_array_equal(velocity[:, 7, :, 0], np.broadcast_to([2, 4, 4], velocity[:, 7, :, 0].shape))


def test_validity(frame):
    inputs, (_, _, velocity, pic), _ = frame
    np.testing.assert_array_equal(pic[~inputs[7]], 0)
    np.testing.assert_array_equal(pic[:, 5], 0)
    for env, phase in enumerate(inputs[4][:, 3]):
        np.testing.assert_array_equal(pic[env, 3], .5 * velocity[env, 7, phase])


def test_conservation(frame):
    inputs, (outgoing, impulse, _, _), expected = frame
    incoming = inputs[1].astype(float)
    for value, reference, target, scale in ((outgoing, expected[0], incoming.sum(axis=2), np.abs(incoming).sum(axis=2)),
                                            (impulse, expected[1], 0, 0)):
        total = scale + np.abs(reference.astype(float)).sum(axis=2)
        ratio = np.abs(value.astype(float).sum(axis=2) - target) / (LIMIT * (total + 1))
        assert ratio.max() <= 1


def test_four_phases(level, tmp_path):
    from neuron_sim.mpm.domain.mpm_phase_exchange.kernel import build

    rng = np.random.default_rng(123)
    mass = rng.choice(np.array([.5, 1, 2], np.float32), (7, 3, 4))
    momentum = rng.uniform(-1, 1, (*mass.shape, 3)).astype(np.float32)
    gradient = rng.uniform(-1, 1, momentum.shape).astype(np.float32)
    material = rng.integers(4, size=(7, 8))
    nodes = rng.integers(3, size=(7, 8, 4))
    weight = rng.uniform(0, .5, nodes.shape).astype(np.float32)
    inputs = mass, momentum, gradient, .25, material, nodes, weight, material >= 0, nodes >= 0
    kernel = build(nnode=3, nphase=4, nparticle=8, nneighbor=4)
    _, actual, expected = _launch(kernel, inputs, level, tmp_path)
    for output, reference in zip(actual, expected, strict=True):
        _check(output, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('name, value', [('material', -1), ('material', 3), ('node_index', -1), ('node_index', 8)])
def test_nki_reject_active_index(name, value):
    from neuron_sim.mpm.domain.mpm_phase_exchange.kernel import BINDING, build

    data = SimpleNamespace(nenv=1, **dict(zip(BINDING.reads, _inputs(1), strict=True)))
    getattr(data, name).flat[0] = value
    kernel = build(nnode=8, nphase=3, nparticle=7, nneighbor=3)
    with pytest.raises(IndexError, match='active'):
        next(kernel.batches(data))


def _subnormal_inputs():
    """Subnormal phase masses: phase 1 of node 0 (moving, closing on phase 0: an exchange if it counted), phase 2
    of node 6 (at rest) and phase 0 of node 7 (the smallest subnormal), in every environment; one node 6 phase 0
    at exactly the smallest normal mass."""
    inputs = list(_inputs(4))
    mass, momentum = inputs[0], inputs[1]
    mass[:, 0, 1] = 1e-40
    momentum[:, 0, 1] = [-3e-40, 1e-40, 0]
    mass[:, 6, 2] = 3e-39
    momentum[:, 6, 2] = 0
    mass[:, 7, 0] = 2.**-149
    mass[3, 6, 0] = np.finfo(np.float32).tiny
    return tuple(inputs)


def test_reference_subnormal_phase_mass():
    """A phase mass at or below the smallest normal number is absent (``mpm_grid_update.static.held``): velocity 0,
    no exchange, momentum kept."""
    inputs = _subnormal_inputs()
    outgoing, impulse, velocity, _ = mpm_phase_exchange(*inputs)
    absent = (inputs[0] > 0) & (inputs[0] <= np.finfo(np.float32).tiny)
    assert absent.sum() == 13
    np.testing.assert_array_equal(velocity[absent], 0)
    np.testing.assert_array_equal(impulse[absent], 0)
    np.testing.assert_array_equal(outgoing[absent], inputs[1][absent])


def test_subnormal_phase_mass(level, tmp_path):
    """The kernel leaves the same phases absent. Before the rule it multiplied their momenta and mass gradients by
    a reciprocal that overflows: inf and NaN velocities, impulses and particle velocities (2026-12-28)."""
    from neuron_sim.mpm.domain.mpm_phase_exchange.kernel import build

    kernel = build(nnode=8, nphase=3, nparticle=7, nneighbor=3)
    inputs, outputs, expected = _launch(kernel, _subnormal_inputs(), level, tmp_path)
    absent = (inputs[0] > 0) & (inputs[0] <= np.finfo(np.float32).tiny)
    for output, reference in zip(outputs, expected, strict=True):
        assert np.isfinite(output).all()
        _check(output, reference)
    np.testing.assert_array_equal(outputs[2][absent], 0)
