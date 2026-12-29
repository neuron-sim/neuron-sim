"""Analytic shear, numerical derivatives and independent scalar XPBD replay, then the kernel against the reference.

The kernel cases compare both NKI execution levels to the float32 tetrahedral shear NumPy reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_tet_shear.reference import _reference_inverse, _tet_shear_gradients, pbd_tet_shear
from tests.support import compiled

PRECISIONS = (np.float32, np.float64)
CASES = ('directions', 'shared', 'disabled', 'fixed', 'singular', 'tail', 'prediction', 'scaled')


def _case(dtype, count=1, iterations=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=dtype)
    position = np.tile(reference, (count, 1, 1))
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones((count, 5), dtype=dtype),
                reference=reference, compliance=np.zeros((count, 2, 3), dtype=dtype),
                tets=np.array([[0, 1, 2, 3], [0, 1, 2, 4]]), axis_pairs=np.array([[2, 0], [0, 1], [1, 2]]),
                valid=np.ones((count, 5), bool), constraint_valid=np.ones((count, 2), bool), iterations=iterations)


def _scalar_step(data):
    dt = data['timestep']
    original = data['position'].astype(np.float64)
    predicted = np.zeros_like(original)
    projected = np.zeros_like(original)
    recovered = np.zeros_like(original)
    multipliers = np.zeros(data['compliance'].shape)
    affine = np.column_stack((data['reference'], np.ones(len(data['reference']))))
    for env, masses in enumerate(data['inv_mass'].astype(np.float64)):
        for node, mass in enumerate(masses):
            if data['valid'][env, node]:
                predicted[env, node] = original[env, node]
                if mass > 0:
                    speed = data['velocity'][env, node].astype(float)
                    speed += dt * data['acceleration'][env, node].astype(float)
                    predicted[env, node] += dt * speed
        current = projected[env]
        current[:] = predicted[env]
        for _ in range(data['iterations']):
            change = np.zeros_like(current)
            counts = np.zeros(len(current))
            rows = []
            for element, nodes in enumerate(data['tets']):
                if not data['constraint_valid'][env, element] or not data['valid'][env, nodes].all():
                    continue
                basis = np.linalg.solve(affine[nodes], np.eye(4))
                mapping = np.linalg.solve(affine[nodes], current[nodes])
                for slot, (left, right) in enumerate(data['axis_pairs']):
                    strain = mapping[left] @ mapping[right] / 2
                    gradients = [(basis[left, local] * mapping[right] + basis[right, local] * mapping[left]) / 2
                                 for local in range(4)]
                    response = sum(masses[node] * (grad @ grad) for node, grad in zip(nodes, gradients, strict=True))
                    if response == 0:
                        continue
                    counts[nodes] += 1
                    rows.append(((env, element, slot), nodes, strain, gradients, response))
            # One row per (element, pair). A row's change is scaled by the reciprocal of the largest row count among
            # its nodes, for the multiplier and the motion alike: the plain sum over-shoots a node with several rows,
            # which diverges on a mesh, and scaling the motion alone would soften a compliant row.
            for index, nodes, strain, gradients, response in rows:
                alpha = float(data['compliance'][index]) / dt**2
                increment = (-strain - alpha * multipliers[index]) / (response + alpha) / counts[nodes].max()
                multipliers[index] += increment
                for node, grad in zip(nodes, gradients, strict=True):
                    change[node] += masses[node] * increment * grad
            current += change
        for node, mass in enumerate(masses):
            if mass > 0 and data['valid'][env, node]:
                recovered[env, node] = (current[node] - original[env, node]) / dt
    return predicted, projected, recovered, multipliers


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / ((1 + np.abs(expected)) * (16 * np.finfo(dtype).eps))
    maximum = ratio.max(initial=0)
    assert maximum <= 1


@pytest.mark.parametrize('dtype', PRECISIONS)
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_shared_step(dtype, count, iterations):
    data = _case(dtype, count, iterations)
    rng = np.random.default_rng(3807)
    data['reference'][2, 0] = 0.25
    data['reference'][3, :2] = [-0.125, 0.5]
    data['position'][:] = data['reference'] + rng.uniform(-0.15, 0.15, data['position'].shape)
    for field in ('velocity', 'acceleration'):
        data[field][:] = rng.uniform(-0.125, 0.125, data[field].shape)
    data['inv_mass'][:] = [0, 0.5, 1.25, 2, 0.75]
    data['compliance'][:] = rng.uniform(0.01, 0.4, data['compliance'].shape)
    data['compliance'][:, 0, 1] = 0
    data['valid'][1::5, 3] = False
    data['constraint_valid'][2::4, 1] = False
    data['compliance'][~data['constraint_valid']] = np.nan
    snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = pbd_tet_shear(**data)
    for key, value in snapshot.items():
        assert value.tobytes() == data[key].tobytes()
    for actual, expected in zip(result, _scalar_step(data), strict=True):
        _reference_check(actual, expected, dtype)
    static = (data['inv_mass'] == 0) | ~data['valid']
    fixed = np.where(data['valid'][..., None], data['position'], 0)[static]
    for positions in (result.predicted_position, result.position):
        assert positions[static].tobytes() == fixed.tobytes()
    assert result.velocity[static].tobytes() == np.zeros_like(fixed).tobytes()
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['tets']].all(axis=-1)
    assert result.multiplier[inactive].tobytes() == np.zeros_like(data['compliance'][inactive]).tobytes()


def test_four_vertex_differences():
    """The strain is quadratic, so a unit-width centered difference is exact in real arithmetic."""
    reference = np.array([[1., 2., 3.], [2., 2.25, 3.], [1.5, 3., 3.25], [1., 2.5, 1.]])
    points = np.array([[0.5, -0.25, 0.], [1., 0.25, 0.5], [0., 2., 1.], [-1., 1., 3.]])
    pairs = np.array([[1, 2], [2, 0], [0, 1]])
    inverse = _reference_inverse(reference, np.arange(4)[None])
    strain, gradients = _tet_shear_gradients(points[None, None], inverse, pairs)

    def measure(vertices):
        transform = np.linalg.solve(reference[1:] - reference[0], vertices[1:] - vertices[0])
        metric = transform @ transform.T
        return metric[1, 2] / 2, metric[2, 0] / 2, metric[0, 1] / 2

    _reference_check(strain[0, 0], np.array(measure(points)), np.float64)
    for vertex, coord in np.ndindex(points.shape):
        offset = np.zeros_like(points)
        offset[vertex, coord] = 0.5
        difference = np.subtract(measure(points + offset), measure(points - offset))
        _reference_check(gradients[0, 0, :, vertex, coord], difference, np.float64)


@pytest.mark.parametrize('dtype', PRECISIONS)
@pytest.mark.parametrize(('left', 'right', 'slot'), [(0, 2, 0), (0, 1, 1), (1, 2, 2)])
def test_material_order(dtype, left, right, slot):
    data = _case(dtype)
    data['constraint_valid'][0, 1] = False
    data['inv_mass'][:] = 0
    data['inv_mass'][0, right + 1] = 1
    data['position'][0, right + 1, left] = 0.5
    data['compliance'][:] = [0, 0.0625, 0.1875]
    expected = data['position'].copy()
    multiplier = np.zeros_like(data['compliance'])
    # The moving node also has a response in the one other pair that uses axis `right` (its strain is zero), so every
    # node of the element counts two rows and the bound row's change, (-1, -0.5, -0.25)[slot] unscaled, is halved
    # for the multiplier and the move alike: the plain sum over-shoots a node with several rows, which diverges on a
    # mesh, and halving the move alone would soften a compliant row.
    multiplier[0, 0, slot] = (-0.5, -0.25, -0.125)[slot]
    expected[0, right + 1, left] += multiplier[0, 0, slot] / 2
    result = pbd_tet_shear(**data)
    np.testing.assert_array_equal(result.multiplier, multiplier, strict=True)
    np.testing.assert_array_equal(result.position, expected, strict=True)
    np.testing.assert_array_equal(result.velocity, 2 * (expected - data['position']), strict=True)


@pytest.mark.parametrize('dtype', PRECISIONS)
def test_single_pair_singular_neighbor(dtype):
    data = _case(dtype, iterations=3)
    data['reference'][4] = [1, 1, 0]
    data['position'][0, 2, 0] = -0.5
    data['axis_pairs'] = np.array([[1, 0]])
    data['compliance'] = np.full((1, 2, 1), 0.125, dtype=dtype)
    with np.errstate(all='raise'):
        result = pbd_tet_shear(**data)
    assert result.multiplier[0, 0, 0] > 0
    assert result.multiplier[0, 1, 0] == 0
    data['constraint_valid'][0, 1] = False
    for actual, expected in zip(result, _scalar_step(data), strict=True):
        _reference_check(actual, expected, dtype)


@pytest.mark.parametrize('dtype', PRECISIONS)
@pytest.mark.parametrize('mode', ['rotation', 'stretch', 'collapsed', 'singular', 'fixed', 'empty', 'no_pairs'])
def test_no_response(dtype, mode):
    data = _case(dtype, iterations=3)
    points = data['position']
    if mode == 'rotation':
        points[:] = points @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) + [2, 3, -1]
    elif mode == 'stretch':
        points *= [2, 0.5, 3]
    elif mode == 'collapsed':
        points[:] = 1
    else:
        points[0, 1, 2] = 0.75
        if mode == 'singular':
            data['reference'][:, 2] = 0
        elif mode == 'fixed':
            data['inv_mass'][:] = 0
            data['compliance'][:] = 0.25
        elif mode == 'empty':
            data['tets'] = data['tets'][:0]
            data['constraint_valid'] = data['constraint_valid'][:, :0]
            data['compliance'] = data['compliance'][:, :0]
        else:
            data['axis_pairs'] = data['axis_pairs'][:0]
            data['compliance'] = data['compliance'][:, :, :0]
    with np.errstate(all='raise'):
        result = pbd_tet_shear(**data)
    assert result.position.tobytes() == points.tobytes()
    assert result.velocity.tobytes() == np.zeros_like(points).tobytes()
    assert result.multiplier.tobytes() == np.zeros_like(data['compliance']).tobytes()


@pytest.mark.parametrize(('key', 'value'), [
    ('axis_pairs', np.array([[1, 1], [2, 0], [0, 1]])), ('axis_pairs', np.array([[1, 3], [2, 0], [0, 1]])),
    ('tets', np.array([[0, 1, 2, -1], [0, 1, 2, 4]])), ('compliance', -np.ones((1, 2, 3))),
    ('compliance', np.zeros((1, 2))), ('iterations', -1), ('timestep', 0), ('reference', np.ones((5, 3), np.float32)),
])
def test_invalid_inputs(key, value):
    data = _case(np.float64)
    data[key] = value
    with pytest.raises(TypeError if key == 'reference' else ValueError):
        pbd_tet_shear(**data)


def _scene(case):
    count = {'directions': 1, 'tail': 129}.get(case, 7)
    reference = np.array([[0, 0, 0], [1, 0, 0], [.25, 1, 0], [0, .5, 1], [.5, 0, -1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
    pairs = np.array([[2, 0], [1, 2], [0, 1]])
    iterations = 3
    if case == 'directions':
        tets = tets[:1]
        iterations = 1
    elif case == 'singular':
        reference[4] = reference[0]
        pairs = pairs[1:2]
    elif case == 'prediction':
        iterations = 0
    elif case == 'scaled':
        reference[:, 1] *= 1.75
        reference[:, 2] *= 1.25
        pairs = np.array([[2, 1], [1, 0]])
        iterations = 2
    rng = np.random.default_rng(138)
    position = np.tile(reference, (count, 1, 1))
    position[:, 1:, :] += rng.uniform(-.2, .2, position[:, 1:].shape).astype(np.float32)
    velocity = rng.uniform(-.1, .1, position.shape).astype(np.float32)
    acceleration = rng.uniform(-.25, .25, position.shape).astype(np.float32)
    mass = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    compliance = rng.uniform(.01, .25, (count, len(tets), len(pairs))).astype(np.float32)
    compliance[:, 0, 0] = 0
    valid = np.ones_like(mass, bool)
    enabled = np.ones(compliance.shape[:2], bool)
    if case == 'disabled':
        enabled[::2, 0] = False
        enabled[1::2, 1] = False
        enabled[0] = False
        valid[2, 1] = False
        valid[3, 3] = False
        position[~valid] = np.nan
        mass[~valid] = np.nan
        compliance[~enabled] = np.nan
    elif case == 'fixed':
        mass[np.arange(count), np.arange(count) % 5] = 0
        mass[0] = 0
        mass[1, :4] = 0
        position[2] = .25
        velocity[2] = 0
        acceleration[2] = 0
    elif case == 'tail':
        enabled[::3, 1] = False
        mass[::4, 0] = 0
        position[-1, 4] += [.5, -.25, .125]
    model = SimpleNamespace(reference=reference, tets=tets, axis_pairs=pairs, iterations=iterations)
    timestep = .375 if case == 'scaled' else .5
    data = SimpleNamespace(nenv=count, timestep=np.full((count, 3), timestep, np.float32), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=mass, compliance=compliance,
                           valid=valid, constraint_valid=enabled)
    return model, data


def _kernel_check(case, model, data, kernel, batches):
    inputs = {name: getattr(data, name) for name in kernel.reads if name != 'timestep'}
    expected = pbd_tet_shear(data.timestep[0, 0], **inputs, **vars(model))
    assert kernel.writes == expected._fields
    if case in ('directions', 'shared', 'scaled'):
        assert np.all(expected.multiplier != 0)
    if case == 'fixed':
        assert not expected.multiplier[[0, 2]].any()
    assert len(batches) == (data.nenv + 127) // 128
    for name, target, parts in zip(kernel.writes, expected, zip(*batches, strict=True), strict=True):
        for tile in parts:
            assert tile.dtype == target.dtype == np.float32
            tail = (np.prod(target.shape[1:]), 1) if name == 'multiplier' else target.shape[1:]
            assert tile.shape == (128, 1, *tail)
        actual = np.concatenate(parts)[:data.nenv].reshape(target.shape)
        exact = target == 0 if name == 'multiplier' else ~data.valid | (data.inv_mass == 0)
        np.testing.assert_array_equal(actual[exact].view(np.uint32), target[exact].view(np.uint32), err_msg=name)
        if name == 'position':
            inactive = np.ones(data.valid.shape, bool)
            for element, nodes in enumerate(model.tets):
                inactive[:, nodes] &= np.all(expected.multiplier[:, element] == 0, axis=1)[:, None]
            np.testing.assert_array_equal(actual[inactive].view(np.uint32), target[inactive].view(np.uint32))
        assert np.isfinite(target).all() and np.isfinite(actual).all()
        reference = target.astype(np.float64)
        error = np.abs(actual - reference)
        fraction = error / ((1 + np.abs(reference)) * (16 * np.finfo(np.float32).eps))
        worst = tuple(map(int, np.unravel_index(fraction.argmax(), fraction.shape)))
        assert fraction.max() <= 1, (case, name, worst)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.pbd.material.pbd_tet_shear import kernel as shear
    model, data = _scene(case)
    kernel = shear.build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    _kernel_check(case, model, data, kernel, batches)
    if case == 'tail':
        inputs = {name: getattr(data, name) for name in kernel.reads if name != 'timestep'}
        results = shear.pbd_tet_shear(data.timestep[0, 0], **inputs, **vars(model))
        assert results._fields == kernel.writes
        for result, parts in zip(results, zip(*batches, strict=True), strict=True):
            np.testing.assert_array_equal(result, np.concatenate(parts)[:data.nenv].reshape(result.shape), strict=True)


@pytest.mark.simulator
def test_device_entry_builds_once_per_model(monkeypatch):
    """Repeated calls of one model launch one kernel function (a new one is a new trainium compile every step);
    a changed reference, which the kernel holds as a constant, builds another, equal to a fresh build."""
    from neuron_sim.pbd.material.pbd_tet_shear import kernel as shear
    from neuron_sim.runtime import conv
    model, data = _scene('directions')
    inputs = {name: getattr(data, name) for name in shear.BINDING.reads if name != 'timestep'}
    launched = []
    simulate = conv.Kernel.simulate_batch
    monkeypatch.setattr(conv.Kernel, 'simulate_batch',
                        lambda kernel, *args: launched.append(kernel.function) or simulate(kernel, *args))
    first, again = (shear.pbd_tet_shear(data.timestep[0, 0], **inputs, **vars(model)) for _ in range(2))
    for left, right in zip(first, again, strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
    assert len(launched) == 2 and launched[0] is launched[1]
    model.reference = model.reference * np.float32(1.5)
    moved = shear.pbd_tet_shear(data.timestep[0, 0], **inputs, **vars(model))
    assert len(launched) == 3 and launched[2] is not launched[0]
    fresh = shear.build(model)
    parts = [fresh.simulate_batch(*args) for args in fresh.batches(data)]
    for result, part in zip(moved, zip(*parts, strict=True), strict=True):
        np.testing.assert_array_equal(result, np.concatenate(part)[:data.nenv].reshape(result.shape), strict=True)
    assert any((left != right).any() for left, right in zip(first, moved, strict=True))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path, monkeypatch):
    from neuron_sim.pbd.material.pbd_tet_shear import kernel as shear
    from neuron_sim.runtime.conv import CAPACITY
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled.namespace()
    model, data = _scene(case)
    kernel = shear.build(model)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
        total = sum(int(cells[2]) for line in stats.splitlines()
                    if len(cells := line.split('│')) >= 3 and cells[2].strip().isdigit())
        assert total > 0
        batches.append(outputs)
    _kernel_check(case, model, data, kernel, batches)
