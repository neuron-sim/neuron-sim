"""Closed-form drag, energy accounting and particle transfer checks.

Two execution levels for the interface sweep and particle feedback.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_interface_dissipation.reference import mpm_interface_dissipation


def reference_inputs(masses, speeds, capacities, limit, dtype=np.float64):
    mass = np.asarray(masses, dtype=dtype).reshape(1, 1, -1)
    velocity = np.zeros((1, mass.size, 3), dtype=dtype)
    velocity[..., 0] = speeds
    return dict(
        mass=mass, momentum=mass[..., None] * velocity[:, None],
        capacity=np.asarray(capacities, dtype=dtype).reshape(mass.shape), impulse_limit=limit,
        velocity=velocity, temperature=np.arange(mass.size, dtype=dtype)[None] + 10,
        material=np.arange(mass.size)[None], node_index=np.zeros((1, mass.size, 1), int),
        weight=np.ones((1, mass.size, 1), dtype), particle_valid=np.ones((1, mass.size), bool),
        neighbor_valid=np.ones((1, mass.size, 1), bool),
    )


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('masses', 'speeds', 'limit', 'transfer', 'heat'), [
    ([1, 3], [2, 2], 5, 0, 0),
    ([1, 3], [3, -1], 0, 0, 0),
    ([1, 3], [3, -1], 20, 3, 6),
    ([2, 2], [-3, 1], 1, -1, 3.5),
    ([1, 2**20], [1, -1], 0.5, 0.5, 0.875 - 2**-23),
    ([0, 3], [5, -1], 5, 0, 0),
])
def test_pair(dtype, masses, speeds, limit, transfer, heat):
    data = reference_inputs(masses, speeds, [1, 3], limit, dtype)
    saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = mpm_interface_dissipation(**data)
    for key, original in saved.items():
        assert_array_equal(data[key], original, strict=True)
    impulse = np.array([[[[-transfer, 0, 0], [transfer, 0, 0]]]], dtype)
    assert_array_equal(result.impulse, impulse, strict=True)
    assert_array_equal(result.momentum, data['momentum'] + impulse)
    assert_array_equal(result.pair_heat, [[[heat]]])
    assert_array_equal(result.phase_heat, np.array([[[heat / 4, 3 * heat / 4]]], dtype))
    assert_array_equal(result.temperature, data['temperature'] + dtype(heat / 4))
    if not transfer:
        assert_array_equal(result.velocity, data['velocity'])
        assert_array_equal(result.temperature_delta, 0)
    if not masses[0]:
        assert_array_equal(result.grid_velocity[..., 0, :], 0)


@pytest.mark.parametrize(('capacities', 'shares', 'temperature'), [
    ([0, 0], [0, 0], [10, 11]), ([0, 2], [0, 4], [10, 13]), ([4, 0], [4, 0], [11, 11]),
])
def test_zero_capacity(capacities, shares, temperature):
    data = reference_inputs([1, 1], [2, -2], capacities, 2)
    with np.errstate(all='raise'):
        result = mpm_interface_dissipation(**data)
    assert_array_equal(result.phase_heat, [[shares]])
    assert_array_equal(result.temperature, [temperature])
    assert_array_equal(result.velocity, 0 if any(capacities) else data['velocity'])
    assert_array_equal(result.pair_heat, [[[sum(shares)]]])


def test_three_phase_sweep():
    data = reference_inputs([1, 1, 1], [4, 0, -4], [1, 1, 1], 10)
    result = mpm_interface_dissipation(**data)
    assert_array_equal(result.pair_heat, [[[4, 9, 2.25]]])
    assert_array_equal(result.phase_heat, [[[6.5, 3.125, 5.625]]])
    assert_array_equal(result.velocity[..., 0], [[-1, 0.5, 0.5]])
    assert_array_equal(result.impulse.sum(axis=2), 0)
    assert 0.5 * np.sum(result.momentum**2) + result.phase_heat.sum() == 16


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_nodes_repeated_slots(dtype):
    data = reference_inputs([1, 1], [4, 0], [1, 3], [1, 6], dtype)
    for key in ('mass', 'momentum', 'capacity'):
        data[key] = np.concatenate([data[key], 3 * data[key]], axis=1)
    data['node_index'] = np.array([[[1, 0, 1, -1], [0, 1, 1, 99]]])
    data['weight'] = np.array([[[0.5, 0.25, 0.25, 1], [0.25, 0.125, 0.625, 0]]], dtype)
    data['neighbor_valid'] = np.array([[[True, True, True, False], [True] * 4]])
    result = mpm_interface_dissipation(**data)
    assert_array_equal(result.pair_heat, [[[3], [12]]])
    assert_array_equal(result.impulse[..., 0], [[[-1, 1], [-6, 6]]])
    assert_array_equal(result.velocity[..., 0], [[2.25, 1.75]])
    assert_array_equal(result.temperature, [[10.9375, 11.9375]])
    assert_array_equal((result.velocity - data['velocity']).sum(axis=1) * 4, 0)
    internal = np.sum((result.temperature - data['temperature']) * [4, 12])
    before = np.sum(data['momentum']**2 / (2 * data['mass'][..., None]))
    after = np.sum(result.momentum**2 / (2 * data['mass'][..., None]))
    assert before - after == internal == 15


@pytest.mark.parametrize('field', ['material', 'node_index'])
def test_invalid_particle_and_index(field):
    data = reference_inputs([1, 1], [3, 1], [1, 1], 1)
    data[field][0, 0] = -1
    with pytest.raises(IndexError):
        mpm_interface_dissipation(**data)
    data['particle_valid'][0, 0] = False
    result = mpm_interface_dissipation(**data)
    assert_array_equal(result.velocity[0, 0], [3, 0, 0])
    assert result.temperature[0, 0] == 10


def test_same_phase_preserves_particle_offsets():
    data = reference_inputs([2, 2, 0], [3, -1, 0], [2, 6, 0], 2)
    data['material'][0] = [0, 1, 0]
    data['velocity'][0, :, 0] = [1, -1, 5]
    result = mpm_interface_dissipation(**data)
    assert_array_equal(result.velocity[..., 0], [[0, 0, 4]])
    assert_array_equal(result.temperature, [[10.75, 11.75, 12.75]])
    assert_array_equal(result.pair_heat, [[[6, 0, 0]]])
    assert_array_equal(result.phase_heat, [[[1.5, 4.5, 0]]])


def test_batch_129():
    rng = np.random.default_rng(37)
    mass = rng.uniform(0.5, 3, (129, 1, 2)).astype(np.float32)
    capacity = rng.uniform(1, 4, mass.shape).astype(np.float32)
    momentum = rng.uniform(-2, 2, (*mass.shape, 3)).astype(np.float32)
    limit = rng.uniform(0.1, 2, (129, 1)).astype(np.float32)
    velocity = momentum[:, 0] / mass[:, 0, :, None]
    temperature = rng.uniform(5, 20, (129, 2)).astype(np.float32)
    result = mpm_interface_dissipation(
        mass, momentum, capacity, limit, velocity, temperature, np.tile([0, 1], (129, 1)),
        np.zeros((129, 2, 1), int), np.ones((129, 2, 1), np.float32),
        np.ones((129, 2), bool), np.ones((129, 2, 1), bool),
    )
    masses = mass.astype(float)[..., None]
    initial = momentum.astype(float)
    speeds = initial / masses
    center = initial.sum(axis=2, keepdims=True) / masses.sum(axis=2, keepdims=True)
    stopping = np.linalg.norm((speeds - center)[:, :, 0] * masses[:, :, 0], axis=-1)
    remaining = np.maximum(0, 1 - limit / stopping)
    final = center + remaining[..., None, None] * (speeds - center)
    expected = masses * final
    kinetic = (initial**2 / (2 * masses)).sum(axis=(2, 3))
    heat = kinetic - (masses * final**2 / 2).sum(axis=(2, 3))
    rise = heat[..., None] / capacity.astype(float).sum(axis=2, keepdims=True)
    references = (expected, expected - initial, final, heat[..., None], capacity * rise,
                  np.broadcast_to(rise, mass.shape), velocity + (final - speeds)[:, 0], temperature + rise[:, 0])
    ratios = []
    for actual, reference in zip(result, references, strict=True):
        assert actual.dtype == np.float32 and actual.shape == reference.shape
        ratios.append(np.max(abs(actual - reference) / (abs(reference) + 1)))
    balance = result.momentum.astype(float).sum(axis=2) - initial.sum(axis=2)
    ratios.append(np.max(abs(balance) / (1 + (abs(initial) + abs(expected)).sum(axis=2))))
    after = (result.momentum.astype(float)**2 / (2 * masses)).sum(axis=(2, 3))
    thermal = result.phase_heat.astype(float).sum(axis=2)
    ratios.append(np.max(abs(kinetic - after - thermal) / (1 + 2 * kinetic)))
    bound = 16 * np.finfo(np.float32).eps
    assert np.all(np.array(ratios) <= bound)


def kernel_inputs(case):
    nenv = {"mixed": 7, "tail": 129, "capacity": 4, "subnormal": 4}.get(case, 1)
    nodes = 3 if case in ("mixed", "tail") else 1
    phases = 3 if case in ("sweep", "tail") else 2
    count = phases + 2
    mass = np.ones((nenv, nodes, phases), np.float32)
    capacity = mass.copy()
    momentum = np.zeros((*mass.shape, 3), np.float32)
    momentum[..., 0] = [4, 0, -4] if phases == 3 else [-3, 1]
    limit = np.full((nenv, nodes), 10, np.float32)
    if case == "reverse":
        mass.fill(2)
        momentum *= 2
        limit.fill(1)
        capacity[:] = [1, 3]
    elif case == "equal":
        mass[:] = [1, 3]
        momentum[:] = mass[..., None] * [2, -1, 4]
    elif case == "disparate":
        mass[:] = [1, 2**20]
        momentum[..., 0] = [1, -(2**20)]
        limit.fill(.5)
    elif case == "empty":
        mass[..., 0] = 0
        momentum[..., 0, :] = [np.nan, -0., -3]
    elif case == "capacity":
        capacity[:, 0] = [[0, 0], [0, 2], [4, 0], [1, 1]]
        limit[-1] = 0
        momentum[-1, 0, 1, 1] = -0.
    elif case == "subnormal":
        # phase 0 subnormal (moving, at rest, the smallest subnormal) or exactly the smallest normal mass: empty;
        # environment 3 has normal masses and a subnormal total heat capacity: no exchange, no temperature change
        tiny = np.finfo(np.float32).tiny
        mass[:, 0] = [[1e-40, 1], [2.**-149, 3], [tiny, 2], [1, 1]]
        capacity[:, 0] = [[1e-40, 1], [1, 1], [tiny, 1], [1e-40, 1e-40]]
        momentum[:, 0, 0] = [[1e-40, 0, -2e-40], [0, 0, 0], [3 * tiny, tiny, 0], [2, 0, 0]]
        momentum[:, 0, 1] = [[-1, 0, 0], [3, 1, 0], [4, 0, 2], [-1, 0, 0]]
    material = np.tile(np.arange(count, dtype=np.int32) % phases, (nenv, 1))
    index = np.zeros((nenv, count, 3), np.int32)
    weight = np.zeros_like(index, dtype=np.float32)
    weight[..., 0] = 1
    particles = np.ones_like(material, bool)
    neighbors = np.ones_like(index, bool)
    if nodes > 1:
        env = np.arange(nenv)
        mass[:] = 1 + (env[:, None, None] + np.arange(phases)) % 4
        mass[::2, 1, 0] = 0
        capacity[:] = (env[:, None, None] + np.arange(nodes)[:, None] + np.arange(phases)) % 5
        momentum[:] = np.random.default_rng(137).uniform(-2, 2, momentum.shape)
        limit[:] = [.375, 4, 0]
        index[:] = [1, 0, 1]
        index[:, 1, 0] = env % nodes
        material[:, 0] = env % phases
        weight[:] = [.25, .5, .25]
        neighbors[::2, 1, 1] = False
        index[::2, 1, 1] = -44
        weight[::2, 1, 1] = np.nan
        particles[:, -1] = False
        material[:, -1] = 99
        index[:, -1] = -1
        weight[:, -2] = [0, -.5, -0.]
        index[:, -2] = 999
    velocity = np.zeros((nenv, count, 3), np.float32)
    velocity[:, -1] = [-0., 2, -1]
    return dict(mass=mass, momentum=momentum, capacity=capacity, impulse_limit=limit, velocity=velocity,
                temperature=np.full((nenv, count), 10, np.float32), material=material, node_index=index,
                weight=weight, particle_valid=particles, neighbor_valid=neighbors)


def compare(name, actual, expected):
    assert actual.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    error = np.abs(actual[finite].astype(np.float64) - expected[finite])
    ratio = error / ((np.abs(expected[finite].astype(np.float64)) + 1) * (16 * np.finfo(np.float32).eps))
    worst = np.unravel_index(np.flatnonzero(finite)[ratio.argmax()], expected.shape)
    assert ratio.max() <= 1, (name, worst, ratio.max())


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", ["reverse", "equal", "disparate", "empty", "capacity", "sweep", "mixed", "tail",
                                  "subnormal"])
def test_interface(level, case, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.domain.mpm_interface_dissipation.kernel import build

    data = kernel_inputs(case)
    expected = mpm_interface_dissipation(**data)
    nenv, nodes, phases = data["mass"].shape
    kernel = build(nnode=nodes, nphase=phases, nparticle=data["material"].shape[1], nneighbor=3)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.writes == expected._fields
    batches = []
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **data))):
        if level == "nki":
            with simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2, instruction_counts

            folder = tmp_path / str(batch)
            folder.mkdir()
            neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            counts = instruction_counts(folder)
            assert counts["GATHER"] == 4
        batches.append(result)
    assert len(batches) == (nenv + 127) // 128
    outputs = {}
    for name, reference, chunks in zip(kernel.writes, expected, zip(*batches, strict=True), strict=True):
        physical = np.concatenate(chunks).reshape(-1, *reference.shape[1:])
        assert len(physical) == 128 * len(batches)
        actual = outputs[name] = physical[:nenv]
        compare(name, actual, reference)
        padding = physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(actual[0], padding.shape), strict=True)
        if name in ("velocity", "temperature", "momentum"):
            unchanged = reference.view(np.uint32) == data[name].view(np.uint32)
            np.testing.assert_array_equal(actual.view(np.uint32)[unchanged], reference.view(np.uint32)[unchanged])
    if case == "reverse":
        np.testing.assert_array_equal(outputs["phase_heat"][0, 0], [.875, 2.625])
        np.testing.assert_array_equal(outputs["temperature"], 10.875)
    elif case == "sweep":
        np.testing.assert_array_equal(outputs["pair_heat"][0, 0], [4, 9, 2.25])
        assert outputs["phase_heat"].sum() == 15.25
    elif case == "disparate":
        assert outputs["pair_heat"].item() == .875 - 2**-23
    elif case == "subnormal":  # before the rule the kernel's reciprocals overflowed here (2026-12-28)
        for name, value in outputs.items():
            assert np.isfinite(value).all(), name
        np.testing.assert_array_equal(outputs["grid_velocity"][:3, 0, 0], 0)
        np.testing.assert_array_equal(outputs["pair_heat"], 0)
        np.testing.assert_array_equal(outputs["temperature_delta"], 0)
    elif case in ("empty", "equal"):
        for name in ("impulse", "pair_heat", "phase_heat", "temperature_delta"):
            np.testing.assert_array_equal(outputs[name], 0)


def test_subnormal_mass_and_capacity_count_as_absent():
    """A node mass or total heat capacity at or below the smallest normal number (``mpm_grid_update.static.held``)
    counts as absent: velocity 0, no exchange, no heat."""
    data = kernel_inputs("subnormal")
    result = mpm_interface_dissipation(**data)
    assert_array_equal(result.grid_velocity[:3, 0, 0], 0)
    assert_array_equal(result.grid_velocity[:, 0, 1], data["momentum"][:, 0, 1] / data["mass"][:, 0, 1, None])
    assert_array_equal(result.impulse, 0)
    assert_array_equal(result.pair_heat, 0)
    assert_array_equal(result.temperature_delta, 0)
    assert_array_equal(result.velocity, data["velocity"])
