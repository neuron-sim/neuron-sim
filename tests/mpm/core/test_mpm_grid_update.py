"""Exact node and impulse checks for the isolated MPM grid update.

The kernel cases are exact float32 grid checks against the reference and independent momentum balances.
The compiled cases check compiled grid updates against the reference and the nodal impulse balance.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.mark.parametrize(
    'mass, momentum, force, gravity, dt, velocity, impulse',
    [
        (2, [0, 0, 0], [0, 0, 0], [0, 0, 0], 0.5, [0, 0, 0], [0, 0, 0]),
        (4, [2, -8, 12], [0, 0, 0], [0, 0, 0], 0.25, [0.5, -2, 3], [0, 0, 0]),
        (2, [2, 0, -4], [-4, 8, 2], [0, 0, 0], 0.25, [0.5, 1, -1.75], [-1, 2, 0.5]),
        (4, [0, 0, 0], [0, 0, 0], [1, -2, -8], 0.5, [0.5, -1, -4], [2, -4, -16]),
        (0.5, [1, 2, 3], [2, 4, -8], [2, 1, 8], 0, [2, 4, 6], [0, 0, 0]),
    ],
    ids=['rest', 'uniform', 'force', 'gravity', 'zero_step'],
)
def test_reference_hand_nodes(dtype, mass, momentum, force, gravity, dt, velocity, impulse):
    mass = np.array([[mass]], dtype=dtype)
    momentum = np.array([[momentum]], dtype=dtype)
    force = np.array([[force]], dtype=dtype)
    actual = mpm_grid_update(mass, momentum, force, np.array(gravity, dtype=dtype), dtype(dt))
    np.testing.assert_array_equal(actual, np.array([[velocity]], dtype=dtype), strict=True)
    np.testing.assert_array_equal(mass[..., None] * actual - momentum, np.array([[impulse]], dtype=dtype), strict=True)


def test_reference_gravity_and_one_loaded_node(dtype):
    mass = np.array([[0.5, 2, 0, 4]], dtype=dtype)
    momentum = np.zeros((1, 4, 3), dtype=dtype)
    force = np.zeros_like(momentum)
    force[0, 1] = [4, -8, 16]
    actual = mpm_grid_update(mass, momentum, force, np.array([0, 0, -8], dtype=dtype), dtype(0.25))
    expected = np.array([[[0, 0, -2], [0.5, -1, 0], [0, 0, 0], [0, 0, -2]]], dtype=dtype)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_reference_empty_nodes_never_divide(dtype):
    mass = np.zeros((2, 3), dtype=dtype)
    momentum = np.ones((2, 3, 3), dtype=dtype)
    momentum[:, 0] = 0
    with np.errstate(divide='raise', invalid='raise'):
        actual = mpm_grid_update(mass, momentum, momentum.copy(), np.ones(3, dtype=dtype), dtype(0.5))
    np.testing.assert_array_equal(actual, np.zeros_like(momentum), strict=True)


def test_reference_nodes_at_or_below_the_mass_floor_take_no_force(dtype):
    # the floor is a mass (kg): nodes at or below it keep their momentum and gravity but take no force, heavier ones
    # the usual update; a node of zero mass stays empty
    mass = np.array([[0, 1e-9, 0.25, 0.5, 2]], dtype=dtype)
    momentum = np.ones((1, 5, 3), dtype=dtype)
    momentum[0, 1] *= dtype(1e-9)                                            # a mean particle velocity of 1 m/s
    force = np.full_like(momentum, 1e6)
    gravity = np.array([0, 0, -8], dtype=dtype)
    with np.errstate(divide='raise', invalid='raise'):
        actual = mpm_grid_update(mass, momentum, force, gravity, dtype(0.25), 0.25)
        free = mpm_grid_update(mass, momentum, force, gravity, dtype(0.25))
        coasting = mpm_grid_update(mass, momentum, np.zeros_like(force), gravity, dtype(0.25))
    np.testing.assert_array_equal(actual[0, 0], np.zeros(3, dtype=dtype), strict=True)
    np.testing.assert_array_equal(actual[0, 1:3], coasting[0, 1:3], strict=True)
    np.testing.assert_allclose(actual[0, 1], [1, 1, -1], rtol=1e-6)        # 1 m/s plus dt g, whatever the force
    np.testing.assert_array_equal(actual[0, 3:], free[0, 3:], strict=True)
    assert np.abs(free[0, 1]).max() > 1e14                                   # what the floor keeps out


def test_static_floor_is_four_times_the_one_particle_stability_bound():
    from neuron_sim.mpm.core.mpm_grid_update import static

    # one particle: V = 1e-6 m^3, lambda = 2e5, mu = 1e5 Pa (M = 4e5), dt = 1e-4 s, h = 0.02 m
    bound = (1e-4) ** 2 * 1e-6 * 4e5 / (4 * 0.02 ** 2)
    assert static.floor([1e-6], [2e5], [1e5], [0.0], 1e-4, 0.02) == pytest.approx(static.MARGIN * bound, rel=1e-12)
    # a liquid (lambda = mu = 0) takes its bulk modulus; the largest V M of the particles sets the floor
    assert static.floor([1e-6, 2e-6], [0, 0], [0, 0], [4e5, 1e5], 1e-4, 0.02) == pytest.approx(
        static.MARGIN * bound, rel=1e-12)
    assert static.floor([], [], [], [], 1e-4, 0.02) == 0.0


def test_static_mass_floor_reads_the_model_setting():
    from neuron_sim.errors import SettingError
    from neuron_sim.mpm.core.mpm_grid_update import static

    assert static.mass_floor(SimpleNamespace(stat={})) == 0.0
    assert static.mass_floor(SimpleNamespace(stat={static.MASS_FLOOR: 2.5e-4})) == 2.5e-4
    for bad in (-1.0, float('nan'), True, 'x', (1.0, 2.0)):
        with pytest.raises(SettingError, match=static.MASS_FLOOR):
            static.mass_floor(SimpleNamespace(stat={static.MASS_FLOOR: bad}))


def test_static_mass_floor_reads_the_model_numeric():
    import mujoco
    from neuron_sim.mpm.core.mpm_grid_update import static

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><custom><numeric name="mpm_mass_floor" data="0.000125"/></custom><worldbody/></mujoco>')
    assert static.mass_floor(model) == 0.000125
    assert static.mass_floor(mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')) == 0.0


def check_impulse(mass, momentum, force, gravity, dt):
    expected = np.zeros_like(momentum)
    impulse = np.zeros_like(momentum)
    initial = np.zeros_like(momentum)
    for env, node in np.ndindex(mass.shape):
        node_mass = mass[env, node]
        if node_mass > 0:
            initial[env, node] = momentum[env, node]
            impulse[env, node] = dt * (force[env, node] + node_mass * gravity)
            expected[env, node] = (initial[env, node] + impulse[env, node]) / node_mass

    with np.errstate(divide='raise', invalid='raise'):
        actual = mpm_grid_update(mass, momentum, force, gravity, dt)
    np.testing.assert_array_equal(actual, expected, strict=True)
    change = mass[..., None] * actual - initial
    np.testing.assert_array_equal(change, impulse, strict=True)
    net_force = np.where(mass[..., None] > 0, force, 0).sum(axis=1)
    total_impulse = dt * (net_force + mass.sum(axis=1, keepdims=True) * gravity)
    np.testing.assert_array_equal(change.sum(axis=1), total_impulse, strict=True)
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_batch_impulse_permutation_and_locality(dtype, nenv):
    rng = np.random.default_rng(42)
    mass = rng.choice(np.array([0, 0.5, 1, 2, 4], dtype=dtype), size=(nenv, 9))
    mass[:, 0] = 0
    mass[:, 1] = 2
    momentum = rng.integers(-32, 33, (nenv, 9, 3)).astype(dtype) / dtype(4)
    force = rng.integers(-32, 33, momentum.shape).astype(dtype) / dtype(2)
    gravity = np.array([1.5, -2, -9.75], dtype=dtype)
    dt = dtype(0.125)
    baseline = check_impulse(mass, momentum, force, gravity, dt)
    order = rng.permutation(nenv)
    shuffled = check_impulse(mass[order], momentum[order], force[order], gravity, dt)
    np.testing.assert_array_equal(shuffled, baseline[order], strict=True)

    force[-1, 1, 2] += dtype(8)
    changed = check_impulse(mass, momentum, force, gravity, dt)
    delta = np.zeros_like(baseline)
    delta[-1, 1, 2] = dtype(0.5)
    np.testing.assert_array_equal(changed - baseline, delta, strict=True)


def check(kernel, mass, momentum, force, gravity, dt):
    from neuron_sim.runtime.conv import CAPACITY

    nenv = len(mass)
    inputs = SimpleNamespace(nenv=nenv, mass=mass, momentum=momentum, force=force,
                             gravity=np.broadcast_to(gravity, (nenv, 3)), dt=np.broadcast_to(dt, (nenv,)))
    with np.errstate(divide="raise", invalid="raise"):
        batches = [kernel.simulate_batch(*args) for args in kernel.batches(inputs)]
        expected = mpm_grid_update(mass, momentum, force, gravity, dt)
    batch_size = 128 * kernel.G
    assert len(batches) == (nenv + batch_size - 1) // batch_size
    assert kernel.instructions["DMA"] == 6
    assert kernel.instructions["Vector"] > 0
    assert 0 < kernel.sbuf_peak <= CAPACITY
    actual = np.concatenate(batches).reshape(-1, *momentum.shape[1:])
    np.testing.assert_array_equal(actual[:nenv], expected, strict=True)
    np.testing.assert_array_equal(actual[nenv:], np.broadcast_to(expected[0], actual[nenv:].shape), strict=True)
    np.testing.assert_array_equal(actual[:nenv][mass == 0], np.zeros_like(momentum[mass == 0]), strict=True)
    return actual[:nenv]


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "mass, momentum, force, gravity, dt, velocity, impulse",
    [
        (2, [0, 0, 0], [0, 0, 0], [0, 0, 0], .5, [0, 0, 0], [0, 0, 0]),
        (4, [2, -8, 12], [0, 0, 0], [0, 0, 0], .25, [.5, -2, 3], [0, 0, 0]),
        (2, [2, 0, -4], [-4, 8, 2], [0, 0, 0], .25, [.5, 1, -1.75], [-1, 2, .5]),
        (4, [0, 0, 0], [0, 0, 0], [1, -2, -8], .5, [.5, -1, -4], [2, -4, -16]),
        (.5, [1, 2, 3], [2, 4, -8], [2, 1, 8], 0, [2, 4, 6], [0, 0, 0]),
    ],
    ids=["rest", "uniform", "force", "gravity", "zero_step"],
)
def test_kernel_hand_nodes(mass, momentum, force, gravity, dt, velocity, impulse):
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    mass = np.array([[mass]], dtype=np.float32)
    momentum = np.array([[momentum]], dtype=np.float32)
    force = np.array([[force]], dtype=np.float32)
    actual = check(build(nnode=1), mass, momentum, force, np.array(gravity, dtype=np.float32), np.float32(dt))
    np.testing.assert_array_equal(actual, np.array([[velocity]], dtype=np.float32), strict=True)
    change = mass[..., None] * actual - momentum
    np.testing.assert_array_equal(change, np.array([[impulse]], dtype=np.float32), strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_gravity_and_one_loaded_node():
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    mass = np.array([[.5, 2, 0, 4]], dtype=np.float32)
    momentum = np.zeros((1, 4, 3), dtype=np.float32)
    force = np.zeros_like(momentum)
    force[0, 1] = [4, -8, 16]
    actual = check(build(nnode=4), mass, momentum, force, np.array([0, 0, -8], dtype=np.float32), np.float32(.25))
    expected = np.array([[[0, 0, -2], [.5, -1, 0], [0, 0, 0], [0, 0, -2]]], dtype=np.float32)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_empty_nodes_never_divide():
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    mass = np.zeros((2, 3), dtype=np.float32)
    momentum = np.ones((2, 3, 3), dtype=np.float32)
    momentum[:, 0] = 0
    actual = check(build(nnode=3), mass, momentum, momentum.copy(), np.ones(3, dtype=np.float32), np.float32(.5))
    np.testing.assert_array_equal(actual, np.zeros_like(momentum), strict=True)


def _subnormal_nodes(dtype):
    """Masses 2**-149 (the smallest subnormal float32), 1e-39 and the smallest normal float32 itself, empty under
    the rule of ``static.held``, then 2**-125 and 1, held; momenta of the same size or larger, a force on every
    node."""
    tiny = float(np.finfo(np.float32).tiny)
    mass = np.array([[2.**-149, 1e-39, tiny, 2 * tiny, 1.]], dtype=dtype)
    momentum = np.array([[[-2.**-149, 2.**-149, 0], [1e-40, 0, 0], [tiny, 0, 0], [tiny, -tiny, 0], [1, 2, 3]]],
                        dtype=dtype)
    force = np.full_like(momentum, 2.**-130)
    return mass, momentum, force, np.array([0, 0, -8], dtype=dtype), dtype(.25)


def test_reference_subnormal_nodes_are_empty(dtype):
    """A node at or below the smallest normal number of the dtype has velocity 0 (in float32 the first three; in
    float64 none of them, all are normal there); every other node's velocity is the quotient as before."""
    mass, momentum, force, gravity, dt = _subnormal_nodes(dtype)
    tiny = np.finfo(dtype).tiny
    actual = mpm_grid_update(mass, momentum, force, gravity, dt)
    empty = mass <= tiny
    np.testing.assert_array_equal(actual[empty], 0, strict=False)
    held = ~empty
    expected = (momentum[held] + dt * force[held]) / mass[held][:, None] + dt * gravity
    np.testing.assert_array_equal(actual[held], expected.astype(dtype), strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_subnormal_nodes_are_empty():
    """The kernel empties the same nodes. Before the rule it treated every nonzero mass as held and multiplied by
    a reciprocal that overflows: -inf, inf and nan at the masses 2**-149 and 1e-39 where the reference had
    -0.2 and 0.1 (2026-12-28)."""
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    mass, momentum, force, gravity, dt = _subnormal_nodes(np.float32)
    actual = check(build(nnode=5), mass, momentum, force, gravity, dt)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[0, :3], 0, strict=False)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_mass_floor_matches_the_reference():
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    floor = 1e-3 / 3                                                         # rounded to float32 by both
    mass = np.array([[0, 1e-9, np.float32(floor), 2e-3, 0.5, 2]], dtype=np.float32)
    momentum = np.ones((1, 6, 3), dtype=np.float32)
    momentum[0, 1] = 1e-9
    force = np.full_like(momentum, 1e3)
    gravity = np.array([0, 0, -8], dtype=np.float32)
    kernel = build(nnode=6, mass_floor=floor)
    inputs = SimpleNamespace(nenv=1, mass=mass, momentum=momentum, force=force,
                             gravity=np.broadcast_to(gravity, (1, 3)), dt=np.broadcast_to(np.float32(.25), (1,)))
    actual = np.concatenate([kernel.simulate_batch(*args) for args in kernel.batches(inputs)]).reshape(-1, 6, 3)[:1]
    expected = mpm_grid_update(mass, momentum, force, gravity, np.float32(.25), floor)
    coasting = mpm_grid_update(mass, momentum, np.zeros_like(force), gravity, np.float32(.25))
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(actual[0, 0], np.zeros(3, dtype=np.float32), strict=True)
    np.testing.assert_array_equal(actual[0, 1:3], coasting[0, 1:3], strict=True)   # no force at the light nodes
    assert np.abs(actual[0, 3:] - coasting[0, 3:]).min() > 1                  # the force at the heavier ones
    # the floor costs instructions, not SBUF: the slots and peak are those of the build without one
    plain = build(nnode=6)
    assert (kernel.sbuf_estimate, kernel.live_peak) == (plain.sbuf_estimate, plain.live_peak)
    with pytest.raises(ValueError, match="mass_floor"):
        build(nnode=6, mass_floor=-1.0)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("group", [1, 2])
def test_runtime_inputs(group):
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    kernel = build(G=group, nnode=3)
    momentum = np.array([[[3, -6, 12], [5, 10, -5], [-7, 7, 14]]], dtype=np.float32)
    force = momentum * 4
    for scale, step in [(1, .25), (2, .75)]:
        mass = np.array([[3, 5, 7]], dtype=np.float32) * scale
        gravity = np.array([1, -3, -8], dtype=np.float32) * scale
        check(kernel, mass, momentum, force, gravity, np.float32(step))
    check(kernel, mass, np.ones_like(momentum), force, gravity, np.float32(0))


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv, group", [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_kernel_batch_impulse_permutation_and_locality(nenv, group):
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    kernel = build(G=group, nnode=9)
    rng = np.random.default_rng(42)
    mass = rng.choice(np.array([0, .5, 1, 2, 4], dtype=np.float32), size=(nenv, 9))
    mass[:, :2] = [0, 2]
    momentum = rng.integers(-32, 33, (nenv, 9, 3)).astype(np.float32) / 4
    force = rng.integers(-32, 33, momentum.shape).astype(np.float32) / 2
    gravity = np.array([1.5, -2, -9.75], dtype=np.float32)
    dt = np.float32(.125)
    baseline = check(kernel, mass, momentum, force, gravity, dt)
    active = mass[..., None] > 0
    change = mass[..., None] * baseline - np.where(active, momentum, 0)
    loads = np.where(active, force, 0)
    np.testing.assert_array_equal(change, dt * (loads + mass[..., None] * gravity), strict=True)
    total = dt * (loads.sum(axis=1) + mass.sum(axis=1, keepdims=True) * gravity)
    np.testing.assert_array_equal(change.sum(axis=1), total, strict=True)

    order = rng.permutation(nenv)
    shuffled = check(kernel, mass[order], momentum[order], force[order], gravity, dt)
    np.testing.assert_array_equal(shuffled, baseline[order], strict=True)
    force[-1, 1, 2] += 8
    changed = check(kernel, mass, momentum, force, gravity, dt)
    delta = np.zeros_like(baseline)
    delta[-1, 1, 2] = .5
    np.testing.assert_array_equal(changed - baseline, delta, strict=True)


def grid(nenv):
    index = np.arange(nenv * 6).reshape(nenv, 6)
    mass = np.array([0, 2, .5, 0, 4, 1], dtype=np.float32)[index % 6]
    value = index.astype(np.float32) + 1
    momentum = np.stack((value, -value, value + 2), axis=-1)
    force = np.stack((value + 3, value + 1, -value), axis=-1)
    return SimpleNamespace(nenv=nenv, mass=mass, momentum=momentum, force=force,
                           gravity=np.array([1.5, -2, -9.75], dtype=np.float32), dt=np.float32(.125))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2
    from neuron_sim.mpm.core.mpm_grid_update.kernel import build

    kernel = build(G=1, nnode=6)

    def check(data, frame):
        inputs = SimpleNamespace(**vars(data))
        inputs.gravity = np.broadcast_to(data.gravity, (data.nenv, 3))
        inputs.dt = np.broadcast_to(data.dt, (data.nenv,))
        batches = []
        for batch, args in enumerate(kernel.batches(inputs)):
            folder = tmp_path / f'{frame}-{batch}'
            folder.mkdir()
            neff, velocity = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert velocity.shape == (128, 1, 6, 3)
            assert np.isfinite(velocity).all()
            batches.append(velocity[:, 0])
        assert len(batches) == (data.nenv + 127) // 128
        physical = np.concatenate(batches)
        actual = physical[:data.nenv]
        expected = mpm_grid_update(data.mass, data.momentum, data.force, data.gravity, data.dt)
        active = data.mass > 0
        np.testing.assert_array_equal(actual[~active], np.zeros_like(data.momentum[~active]), strict=True)
        mass = data.mass[active, None]
        actual_impulse = mass * actual[active] - data.momentum[active]
        expected_impulse = data.dt * (data.force[active] + mass * data.gravity)
        np.testing.assert_array_equal(actual_impulse, expected_impulse, strict=True)
        np.testing.assert_array_equal(actual, expected, strict=True)
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(expected[0], padding.shape), strict=True)
        return actual

    return check


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mask_transition(run, nenv):
    data = grid(nenv)
    run(data, 'before')
    data.mass[:, [0, 1]] = data.mass[:, [1, 0]]
    run(data, 'after')


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize('field, nenv', [('dt', 1), ('force', 7), ('mass', 129)])
def test_runtime_binding(run, field, nenv):
    data = grid(nenv)
    before = run(data, 'before')
    changed = np.zeros_like(data.mass, dtype=bool)
    if field == 'dt':
        data.dt = np.float32(.25)
        changed = data.mass > 0
    elif field == 'force':
        data.force[3, 2] += [4, -8, 2]
        changed[3, 2] = True
    else:
        data.mass[128, 4] = .5
        changed[128, 4] = True
    after = run(data, 'after')
    np.testing.assert_array_equal(np.any(after != before, axis=-1), changed, strict=True)
