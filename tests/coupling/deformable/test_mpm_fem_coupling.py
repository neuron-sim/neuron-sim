"""Closed-form checks of grid, material and PIC impulse exchange.

Run identical MPM/FEM coupling comparisons on NKI and the lowered trn2 program.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_fem_coupling.reference import mpm_fem_coupling


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, nenv=1, grids=1):
    def batch(values):
        return np.broadcast_to(np.asarray(values, dtype=dtype), (nenv, *np.shape(values))).copy()

    return dict(
        grid_position=batch([[0.25, 0.25, 0]] * grids), grid_mass=batch([2] * grids),
        grid_velocity=batch([[4, 0, -3]] * grids), faces=np.array([[2, 0, 1]]), face_index=0,
        barycentric=[0.5, 0.25, 0.25], fem_position=batch([[1, 0, 0], [0, 1, 0], [0, 0, 0]]),
        fem_velocity=batch([[0, 0, 0], [0, 0, 0], [2, 0, 2]]), inv_mass=[2, 2, 1], fixed=False,
        friction=0.5, distance=0, particle_position=batch([[1, 2, 3]]), node_index=np.zeros((nenv, 1, 1), int),
        weight=batch([[1]]), particle_valid=np.ones((nenv, 1), bool), neighbor_valid=np.ones((nenv, 1, 1), bool),
        dt=0.25,
    )


def check(actual, expected):
    expected = np.broadcast_to(expected, actual.shape)
    limit = 16 * np.finfo(actual.dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / limit
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('friction, impulse', [
    (0, [0, 0, 4]), (0.5, [-2, 0, 4]), (2, [-3, 0, 4]),
])
def test_moving_face(dtype, friction, impulse):
    data = reference_scene(dtype)
    data['friction'] = friction
    result = mpm_fem_coupling(**data)
    assert all(field.dtype == dtype for field in result)
    np.testing.assert_array_equal(result.boundary_position, [[[0.25, 0.25, 0]]])
    np.testing.assert_array_equal(result.normal, [[[0, 0, 1]]])
    np.testing.assert_array_equal(result.boundary_velocity, [[[1, 0, 1]]])
    np.testing.assert_array_equal(result.boundary_inv_mass, [[0.5]])
    np.testing.assert_array_equal(result.effective_mass, [[1]])
    np.testing.assert_array_equal(result.grid_impulse, [[impulse]])
    expected_grid = np.array([[[4, 0, -3]]]) + np.array(impulse) / 2
    expected_load = -np.array([0.25, 0.25, 0.5])[None, :, None] * impulse
    expected_fem = np.array([[[0, 0, 0], [0, 0, 0], [2, 0, 2]]]) - np.array(impulse) / 2
    np.testing.assert_array_equal(result.fem_impulse, expected_load)
    np.testing.assert_array_equal(result.fem_velocity, expected_fem)
    np.testing.assert_array_equal(result.fem_position, data['fem_position'] + expected_fem / 4)
    np.testing.assert_array_equal(result.grid_velocity, expected_grid)
    np.testing.assert_array_equal(result.particle_velocity, expected_grid)
    np.testing.assert_array_equal(result.particle_position, [[[1, 2, 3]]] + expected_grid / 4)


@pytest.mark.parametrize('case', ['together', 'separate', 'grazing', 'outside', 'unbound', 'collapsed', 'empty'])
def test_no_exchange(dtype, case):
    data = reference_scene(dtype)
    if case == 'together':
        data['grid_velocity'][:] = [1, 0, 1]
    elif case == 'separate':
        data['grid_velocity'][:] = [5, -1, 2]
    elif case == 'grazing':
        data['grid_velocity'][:] = [5, -1, 1]
    elif case == 'outside':
        data['grid_position'][..., 2] = 0.5
        data['distance'] = 0.25
    elif case == 'unbound':
        data.update(faces=np.empty((0, 3), int), face_index=-1, barycentric=np.nan)
    elif case == 'collapsed':
        data['fem_position'][:, 1] = [2, 0, 0]
    else:
        data['grid_mass'][:] = 0
        data['grid_velocity'][:] = np.nan
    result = mpm_fem_coupling(**data)
    np.testing.assert_array_equal(result.grid_impulse, 0)
    np.testing.assert_array_equal(result.fem_impulse, 0)
    np.testing.assert_array_equal(result.fem_velocity, data['fem_velocity'])
    np.testing.assert_array_equal(result.fem_position, data['fem_position'] + data['fem_velocity'] / 4)
    expected = 0 if case == 'empty' else data['grid_velocity']
    np.testing.assert_array_equal(result.grid_velocity, expected)
    np.testing.assert_array_equal(result.particle_velocity, expected)
    np.testing.assert_array_equal(result.particle_position, data['particle_position'] + expected / 4)
    if case in ('unbound', 'collapsed', 'empty'):
        np.testing.assert_array_equal(result.effective_mass, 0)


@pytest.mark.parametrize('all_fixed', [False, True])
def test_support(dtype, all_fixed):
    data = reference_scene(dtype)
    data['grid_mass'][:] = 4
    data['grid_position'][..., 2] = 0.25
    data.update(fixed=[all_fixed, all_fixed, True], distance=0.25)
    result = mpm_fem_coupling(**data)
    reduced_mass = 4 if all_fixed else 2
    impulse = np.array([-2, 0, 4]) * reduced_mass
    np.testing.assert_array_equal(result.effective_mass, reduced_mass)
    np.testing.assert_array_equal(result.grid_impulse, [[impulse]])
    np.testing.assert_array_equal(result.fem_impulse, -np.array([0.25, 0.25, 0.5])[None, :, None] * impulse)
    np.testing.assert_array_equal(result.grid_velocity, data['grid_velocity'] + impulse / 4)
    expected = data['fem_velocity'].copy()
    if not all_fixed:
        expected[:, :2] -= impulse / 2
    np.testing.assert_array_equal(result.fem_velocity, expected)
    np.testing.assert_array_equal(result.fem_position, data['fem_position'] + (expected - data['fem_velocity']) / 4)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_face(dtype, nenv):
    data = reference_scene(dtype, nenv, 3)
    scale = np.arange(1, nenv + 1, dtype=dtype)[:, None, None] / 64
    data['grid_mass'][:] = [4, 4, 0]
    data['grid_velocity'] = scale * np.array([[4, 0, -4], [0, -1, -2], [7, 8, -9]], dtype=dtype)
    data['fem_velocity'][:] = 0
    data.update(inv_mass=2, barycentric=[[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [1, 0, 0]],
                node_index=np.tile([[1, 0, 2], [0, -1, -1], [-1, -1, -1]], (nenv, 1, 1)),
                weight=np.tile(np.array([[0.5, 0.25, 0.25], [1, 0, 1], [1, 1, 1]], dtype=dtype), (nenv, 1, 1)),
                neighbor_valid=np.tile([[True] * 3, [True, True, False], [True] * 3], (nenv, 1, 1)),
                particle_valid=np.tile([True, True, False], (nenv, 1)),
                particle_position=np.tile(data['particle_position'], (1, 3, 1)))
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = mpm_fem_coupling(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    grid = scale * [[3.5, 0, -3], [0, -0.75, -1.5], [0, 0, 0]]
    loads = scale * [[0.5, -0.5, -2], [0.5, -0.25, -1.5], [1, -0.25, -2.5]]
    pic = scale * [[0.875, -0.375, -1.5], [3.5, 0, -3], [0, 0, 0]]
    np.testing.assert_array_equal(result.grid_impulse, scale * [[-2, 0, 4], [0, 1, 2], [0, 0, 0]])
    np.testing.assert_array_equal(result.grid_velocity, grid)
    np.testing.assert_array_equal(result.fem_impulse, loads)
    np.testing.assert_array_equal(result.fem_velocity, 2 * loads)
    np.testing.assert_array_equal(result.fem_position, data['fem_position'] + loads / 2)
    np.testing.assert_array_equal(result.particle_velocity, pic)
    np.testing.assert_array_equal(result.particle_position, data['particle_position'] + pic / 4)
    delta = data['grid_mass'][..., None] * (result.grid_velocity - data['grid_velocity'])
    np.testing.assert_array_equal(delta.sum(axis=1) + result.fem_velocity.sum(axis=1) / 2, 0)


def test_face_selection_and_vector_friction(dtype):
    data = reference_scene(dtype, 2)
    data.update(faces=np.array([[2, 0, 1], [2, 1, 0]]), face_index=np.array([[1], [0]]),
                barycentric=[0.25, 0.5, 0.25], fixed=True, dt=[0.5, 0.125])
    data['fem_position'][..., 2] = 1
    data['grid_position'][:, 0] = [[0.25, 0.5, 1.25], [0.5, 0.25, 0.75]]
    data['grid_velocity'][:, 0] = [[3.5, 4, 4.5], [3.5, 4, -3.5]]
    result = mpm_fem_coupling(**data)
    np.testing.assert_array_equal(result.normal[:, 0], [[0, 0, -1], [0, 0, 1]])
    np.testing.assert_array_equal(result.boundary_position[:, 0], [[0.25, 0.5, 1], [0.5, 0.25, 1]])
    check(result.grid_impulse, [[[-2.4, -3.2, -8]], [[-2.4, -3.2, 8]]])
    check(result.fem_impulse, [[[0.6, 0.8, 2], [1.2, 1.6, 4], [0.6, 0.8, 2]],
                               [[1.2, 1.6, -4], [0.6, 0.8, -2], [0.6, 0.8, -2]]])
    check(result.grid_velocity, [2.3, 2.4, 0.5])
    check(result.particle_velocity, [2.3, 2.4, 0.5])
    check(result.particle_position, [[[2.15, 3.2, 3.25]], [[1.2875, 2.3, 3.0625]]])


def test_two_frames(dtype):
    data = reference_scene(dtype)
    data.update(inv_mass=1, barycentric=[0.5, 0, 0.5], friction=0)
    data['grid_position'][:] = [0, 0.5, 0]
    data['grid_velocity'][:] = [0, 0, -6]
    data['fem_velocity'][:] = 0
    first = mpm_fem_coupling(**data)
    np.testing.assert_array_equal(first.fem_position, [[[1, 0, 0], [0, 1, -0.75], [0, 0, -0.75]]])
    np.testing.assert_array_equal(first.particle_position, [[[1, 2, 2.25]]])
    data.update(fem_position=first.fem_position, fem_velocity=first.fem_velocity,
                grid_velocity=first.grid_velocity + np.array([3, 0, -4], dtype=dtype),
                particle_position=first.particle_position, distance=0.75)
    second = mpm_fem_coupling(**data)
    np.testing.assert_array_equal(second.boundary_position, [[[0, 0.5, -0.75]]])
    np.testing.assert_array_equal(second.boundary_velocity, [[[0, 0, -3]]])
    check(second.normal, [-0.6, 0, 0.8])
    check(second.grid_impulse, [-3, 0, 4])
    check(second.grid_velocity, [1.5, 0, -5])
    check(second.fem_impulse, [[0, 0, 0], [1.5, 0, -2], [1.5, 0, -2]])
    check(second.fem_velocity, [[0, 0, 0], [1.5, 0, -5], [1.5, 0, -5]])
    check(second.fem_position, [[1, 0, 0], [0.375, 1, -2], [0.375, 0, -2]])
    check(second.particle_velocity, [1.5, 0, -5])
    check(second.particle_position, [1.375, 2, 1])


def test_reference_subnormal_node_mass():
    """A node of mass at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``): velocity 0,
    no effective mass, no impulse. The reference had kept its velocity with an effective mass that underflows to 0;
    the kernel had multiplied a zero impulse by its reciprocal mass, which overflows (NaN grid and particle
    velocities). test_exchange's case 'subnormal' checks the device (2026-12-28)."""
    data = reference_scene(np.float32)
    data['grid_mass'][:] = 2.**-130
    result = mpm_fem_coupling(**data)
    for name in ('effective_mass', 'grid_impulse', 'grid_velocity', 'fem_impulse', 'particle_velocity'):
        np.testing.assert_array_equal(getattr(result, name), 0)
    np.testing.assert_array_equal(result.fem_velocity, data['fem_velocity'])


def kernel_scene(case, count):
    def batch(values, dtype=np.float32):
        return np.broadcast_to(np.asarray(values, dtype), (count, *np.shape(values))).copy()

    data = dict(
        faces=np.array([[0, 1, 2], [1, 3, 2]], np.int32), face_index=batch([0, 0, 1, -1], np.int32),
        grid_position=batch([[.25, .25, 0], [.5, .25, 0], [.75, .75, 0], [1, 1, 0]]),
        grid_mass=batch([2, 4, 1, 2]), grid_velocity=batch([[4, 0, -3], [0, -1, -2], [1, 2, -1], [1, 1, -2]]),
        barycentric=batch([[.5, .25, .25], [.25, .5, .25], [.25, .5, .25], [np.nan] * 3]),
        fem_position=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]),
        fem_velocity=batch([[2, 0, 2], [0, 0, 0], [0, 0, 0], [0, .25, 0]]),
        inv_mass=batch([1, 2, 2, 1]), fixed=batch([False] * 4, bool),
        friction=batch([.5, 2, .25, 0]), distance=batch([.125] * 4), dt=batch(.03125),
        particle_position=batch([[1, 2, 3], [0, 0, 0], [4, 5, 6]]),
        node_index=batch([[0, -1, -1], [1, 0, 2], [-1, -1, -1]], np.int32),
        weight=batch([[1, 0, np.nan], [.25, .25, .5], [1, 1, 1]]),
        particle_valid=batch([True, True, False], bool),
        neighbor_valid=batch([[True, True, False], [True] * 3, [True] * 3], bool),
    )
    if case == "sliding":
        data["faces"] = data["faces"][:1]
        for name in ("face_index", "grid_position", "grid_mass", "grid_velocity", "barycentric", "friction",
                     "distance", "particle_position", "particle_valid"):
            data[name] = data[name][:, :1]
        for name in ("fem_position", "fem_velocity", "inv_mass", "fixed"):
            data[name] = data[name][:, :3]
        for name in ("node_index", "weight", "neighbor_valid"):
            data[name] = data[name][:, :1, :1]
    elif case == "support":
        data["fixed"][:, [0, 2]] = True
        data["fixed"][::2] = True
        data["inv_mass"][data["fixed"]] = np.nan
    elif case == "inactive":
        data["grid_mass"][:, 0] = 0
        data["grid_velocity"][:, 0] = np.nan
        data["grid_velocity"][:, 1, 2] = 3
        data["grid_position"][:, 2, 2] = .25
    elif case == "collapsed":
        data["fem_position"][:, 2] = [2, 0, 0]
    elif case == "subnormal":
        # node 1 holds 2**-130 kg against face 0, in the stencil of particle 1: empty (mpm_grid_update.static.held)
        data["grid_mass"][:, 1] = 2.**-130
    elif case == "normal":
        data["grid_velocity"][:, 0] = [1, 0, -3]
        data["grid_position"][:, 0, 2] = .125
        data["friction"][:, 1:] = 0
    elif case == "tail":
        env = np.arange(count)
        data["grid_velocity"][:, 0, 0] += env / 1024
        data["face_index"][:, 1] = env % 2
        data["fem_position"][:, 3, 2] = (env % 5) / 32
        data["fixed"][:, 1] = env % 3 == 1
        data["grid_mass"][::4, 2] = 0
        data["dt"][:] = (env % 7 + 1) / 128
        data["node_index"][:, 1, 0] = env % 4
    return data


def launch(kernel, data, level, folder):
    from tests.support.kernel_contract_checks import simulator_only

    count = len(data["grid_mass"])
    batches = []
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        if level == "level1":
            with simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2, instruction_counts

            artifacts = folder / str(batch)
            artifacts.mkdir(parents=True)
            neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            counts = instruction_counts(artifacts)
            assert counts["GATHER"] == 3
        assert len(result) == len(kernel.writes)
        batches.append(result)
    assert len(batches) == (count + 127) // 128
    outputs = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        array = np.concatenate(parts)[:, 0]
        np.testing.assert_array_equal(array[count:], np.broadcast_to(array[0], array[count:].shape))
        outputs[name] = array[:count, :, 0] if array.shape[-1] == 1 else array[:count]
    return outputs


def compare(actual, expected, data):
    assert tuple(actual) == expected._fields
    for name, reference in expected._asdict().items():
        value = actual[name]
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        assert np.isfinite(value).all()
        error = np.abs(value.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(reference) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], reference[worst])
    inactive = ~np.any(expected.grid_impulse, axis=-1)
    unloaded = ~np.any(expected.fem_impulse, axis=-1)
    unchanged = data["fixed"] | unloaded
    for name, mask in (("grid_impulse", inactive), ("grid_velocity", inactive), ("fem_impulse", unloaded),
                       ("fem_position", unchanged), ("fem_velocity", unchanged),
                       ("particle_position", ~data["particle_valid"]),
                       ("particle_velocity", ~data["particle_valid"])):
        np.testing.assert_array_equal(actual[name][mask].view(np.uint32), getattr(expected, name)[mask].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize("level", ["level1", pytest.param("level2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case,count", [("sliding", 1), ("support", 7), ("inactive", 7), ("collapsed", 1),
                                        ("normal", 1), ("feedback", 7), ("tail", 129), ("subnormal", 7)])
def test_exchange(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.mpm_fem_coupling.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    data = kernel_scene(case, count)
    _, particles, neighbors = data["weight"].shape
    kernel = build(data["faces"], ngrid=data["grid_mass"].shape[1], nnode=data["fixed"].shape[1],
                   nparticle=particles, nneighbor=neighbors)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    reference = data.copy()
    for frame in range(2 if case == "feedback" else 1):
        expected = mpm_fem_coupling(**reference)
        actual = launch(kernel, data, level, tmp_path / str(frame))
        compare(actual, expected, reference)
        if case == "sliding":
            np.testing.assert_array_equal(actual["grid_impulse"][0, 0], [-2, 0, 4])
            np.testing.assert_array_equal(actual["particle_velocity"][0, 0], [3, 0, -1])
            np.testing.assert_array_equal(actual["particle_position"][0, 0], [1.09375, 2, 2.96875])
        if case == "subnormal":
            np.testing.assert_array_equal(actual["grid_velocity"][:, 1], 0)
            np.testing.assert_array_equal(actual["effective_mass"][:, 1], 0)
            assert np.all(np.any(actual["grid_impulse"][:, 0], axis=-1))
        if case == "feedback" and frame:
            assert np.any(actual["normal"][..., :2] != 0)
            assert np.any(actual["grid_impulse"] != 0)
        for name in ("fem_position", "fem_velocity", "particle_position"):
            data[name] = actual[name]
            reference[name] = getattr(expected, name)
