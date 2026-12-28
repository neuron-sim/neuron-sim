"""Analytic checks for the membrane step and its persistent face state, then the kernel against the reference.

The kernel cases run multiple membrane states on one resident program at each verification level.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_shear.reference import _material_inverse
from neuron_sim.pbd.material.pbd_membrane_plasticity.reference import _membrane_modes
from neuron_sim.pbd.material.pbd_membrane_plasticity.reference import pbd_membrane_plasticity
from neuron_sim.pbd.material.pbd_membrane_plasticity.reference import pbd_membrane_plasticity as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = np.max(abs(actual.astype(np.float64) - reference) / bound)
    assert ratio <= 1


def exact(actual, expected):
    assert actual.tobytes() == np.broadcast_to(np.asarray(expected, dtype=actual.dtype), actual.shape).tobytes()


def scene(dtype, count=1, shared=False):
    triangles = np.array([[0, 1, 2], [3, 1, 4]] if shared else [[0, 1, 2]])
    nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    if shared:
        nodes.extend([[0, 0, 0], [0, 0, 1]])
    position = np.tile(np.array(nodes, dtype), (count, 1, 1))
    shape = (count, len(triangles))

    def field(values):
        return np.broadcast_to(np.array(values, dtype), (*shape, 3)).copy()

    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                material=np.tile(np.eye(3, 2, -1, dtype=dtype), (*shape, 1, 1)),
                rest=field([1, 1, 0]), yield_limit=field([0.125, 0.25, 0.125]),
                flow_rate=field([1, 2, 0.5]), compliance=field([0.25, 0.5, 0.125]),
                dissipation=np.zeros(shape, dtype), failed=np.zeros(shape, bool), triangles=triangles,
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones(shape, bool), iterations=1)


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('length', [0.5, 1.0625, 1.5])
def test_uniaxial(dtype, axis, length):
    data = scene(dtype)
    data['inv_mass'][0, 0] = 0
    data['velocity'][0, 0] = 5
    data['position'][0, axis + 1, axis] = length
    data['iterations'] = 5
    result = pbd_membrane_plasticity(**data)
    excess = max(abs(length - 1) - [0.125, 0.25][axis], 0)
    permanent = 1 + np.sign(length - 1) * excess * [0.5, 1][axis]
    alpha = [1, 2][axis]
    # The face has three responsive mode rows (separate scalar solves) at every node, so each mode's change is
    # scaled by a third, for the multiplier and the motion alike: the plain sum over-shoots on a mesh.
    impulse = move = 0
    for _ in range(data['iterations']):
        step = (permanent - length - move - alpha * impulse) / (1 + alpha) / 3
        impulse += step
        move += step
    expected = data['position'].astype(float)
    expected[0, axis + 1, axis] += move
    check(result.rest, [permanent, 1, 0] if axis == 0 else [1, permanent, 0])
    check(result.multiplier, np.eye(3)[axis] * impulse)
    check(result.position, expected)
    check(result.velocity, (expected - data['position']) * 2)
    exact(result.position[:, 0], 0)
    exact(result.velocity[:, 0], 0)
    check(result.dissipation, ((length - 1)**2 - (length - permanent)**2) / [0.5, 1][axis])


@pytest.mark.parametrize('sign', [-1, 1])
def test_pure_shear(dtype, sign):
    data = scene(dtype)
    data['position'][0, 2] = [sign * 0.6, 0.8, 0]
    data['inv_mass'][0] = [0, 2, 1]
    result = pbd_membrane_plasticity(**data)
    shear = sign * 0.475 / 4
    # The face has three responsive mode rows (separate scalar solves) at every node, so each mode's change is
    # scaled by a third, for the multiplier and the motion alike: the plain sum over-shoots on a mesh.
    impulse = (shear - sign * 0.6) / (3 * 0.64 + 0.5) / 3
    change = np.array([[0, 0, 0], [0, 1.6 * impulse, 0], [0.64 * impulse, -sign * 0.48 * impulse, 0]])
    expected = data['position'] + change
    check(result.position, expected)
    check(result.velocity, (expected - data['position']) * 2)
    check(result.multiplier, [0, 0, impulse])
    check(result.rest_metric, [[1, shear], [shear, 1]])
    check(result.dissipation, 4 * (0.36 - (0.6 - abs(shear))**2))


def test_rigid_rotation(dtype):
    data = scene(dtype)
    data['material'][0, 0] = [[1, 1], [3, 2], [1, 3]]
    data['position'][0] = [[4, 2, 3], [4, 1, 5], [4, 0, 3]]
    result = pbd_membrane_plasticity(**data)
    exact(result.position, data['position'])
    exact(result.rest, data['rest'])
    exact(result.velocity, 0)
    exact(result.dissipation, 0)


def test_swapped_axes(dtype):
    data = scene(dtype)
    data['position'][0, 1, 0] = 1.5
    normal = pbd_membrane_plasticity(**data)
    data['material'] = data['material'][..., ::-1]
    swapped = pbd_membrane_plasticity(**data)
    check(normal.rest, [1.1875, 1, 0])
    check(swapped.rest, [1, 1.25, 0])
    # Each mode's change is scaled by a third (three responsive mode rows at every node of the face), for the
    # multiplier and the motion alike.
    check(normal.position[0, 1, 0], 1.5 - 0.3125 / 9)
    check(swapped.position[0, 1, 0], 1.5 - 0.0625 / 3)
    check(swapped.multiplier, [0, -0.0625 / 3, 0])


def test_unload_reload_reverse(dtype):
    data = scene(dtype)
    data['inv_mass'][0, 0] = 0
    data['flow_rate'].fill(4)
    energy = 0.0
    previous = 1.0
    for length, target in [(1.5, 1.375), (1.375, 1.375), (1.4375, 1.375), (1.75, 1.625), (1, 1.125)]:
        data['position'][0, 1, 0] = length
        result = pbd_membrane_plasticity(**data)
        energy += 2 * ((length - previous)**2 - (length - target)**2)
        check(result.rest, [target, 1, 0])
        # The node moves by the mean of its face's three responsive mode rows: a third of the half step.
        check(result.position[0, 1, 0], length + (target - length) / 6)
        check(result.dissipation, energy)
        previous = target
        data.update(rest=result.rest, dissipation=result.dissipation, failed=result.failed)


@pytest.mark.parametrize('rounds', [0, 1, 4])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_faces(dtype, count, rounds):
    data = scene(dtype, count, True)
    data['iterations'] = rounds
    data['inv_mass'][:] = [0, 0.5, 0, 0, 0]
    data['velocity'][:, 1, 0] = np.arange(count) / 256
    data['acceleration'][:, 1, 0] = 1.5
    data['compliance'][:, 1, 0] = 0.5
    data['flow_rate'][:, 1, 0] = 2
    data['constraint_valid'][1::3, 1] = False
    snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = pbd_membrane_plasticity(**data)
    predicted = 1.375 + np.arange(count) / 512
    current = predicted.copy()
    enabled = np.arange(count) % 3 != 1
    first = (predicted + 0.875) / 2
    second = np.where(enabled, predicted - 0.125, 1)
    left = np.zeros(count)
    right = np.zeros(count)
    # Node 1 has the most responsive mode rows of each face: warp and cosine of each enabled face (the weft rows
    # touch only fixed nodes), so each face's changes are scaled by the reciprocal of that count, for the
    # multipliers and the motion alike; the plain sum over-shoots a node with several rows, which diverges on a mesh.
    rows = np.where(enabled, 4, 2)
    for _ in range(rounds):
        step_left = (first - current - left) / 1.5 / rows
        step_right = np.where(enabled, (second - current - 2 * right) / 2.5, 0) / rows
        current = current + 0.5 * (step_left + step_right)
        left, right = left + step_left, right + step_right
    check(result.predicted_position[:, 1, 0], predicted)
    check(result.position[:, 1, 0], current)
    check(result.velocity[:, 1, 0], 2 * (current - 1))
    check(result.multiplier[..., 0], np.column_stack((left, right)))
    check(result.rest[..., 0], np.column_stack((first, second)))
    exact(result.position[:, [0, 2, 3, 4]], data['position'][:, [0, 2, 3, 4]])
    for key, value in snapshot.items():
        exact(data[key], value)
    for field in result:
        assert field.dtype == (np.bool_ if field is result.failed else dtype)


def test_affine_energy_and_metric(dtype):
    data = scene(dtype)
    data['iterations'] = 0
    data['material'][0, 0] = [[1, 2], [3, 3], [0, 4]]
    data['position'][0] = [[1, 2, 3], [4, 1, 4], [0, 3, 5]]
    data['rest'][0, 0] = [0.875, 1.5, -0.25]
    data['dissipation'].fill(0.5)
    result = pbd_membrane_plasticity(**data)
    affine = np.column_stack((data['material'][0, 0], np.ones(3)))
    tangents = np.linalg.solve(affine, data['position'][0])[:2]
    gram = tangents @ tangents.T
    lengths = np.sqrt(gram.diagonal())
    modes = np.r_[lengths, gram[0, 1] / lengths.prod()]
    old = np.array([0.875, 1.5, -0.25])
    limit = np.array([0.125, 0.25, 0.125])
    target = np.clip(old, modes - limit, modes + limit)
    new = old + (target - old) * [0.5, 1, 0.25]
    stiffness = np.diag([4, 2, 8])

    def energy(state):
        strain = modes - state
        return strain @ stiffness @ strain / 2

    check(result.dissipation, 0.5 + energy(old) - energy(new))
    check(result.rest, new)
    basis = np.array([[new[0], 0], [new[1] * new[2], new[1] * np.sqrt(1 - new[2]**2)]])
    check(result.rest_metric, basis @ basis.T)
    exact(result.position, data['position'])


def test_reference_near_parallel_metric(dtype):
    data = scene(dtype)
    data['position'][0, 2] = [1, np.finfo(dtype).eps, 0]
    data['flow_rate'].fill(2)
    data['yield_limit'].fill(0)
    result = pbd_membrane_plasticity(**data)
    assert 0.99 < result.rest[0, 0, 2] < 1
    assert np.linalg.eigvalsh(result.rest_metric).min() > 0


def test_oblique_projection(dtype):
    data = scene(dtype)
    data['material'][0, 0] = [[1, 1], [3, 2], [1, 3]]
    data['position'][0] = [[1, 2, 0], [4, 2.75, 1], [1, 3.5, 2]]
    data['inv_mass'][0] = [0.5, 1, 2]
    data['rest'][0, 0, 2] = -0.25
    data['flow_rate'].fill(0)
    result = pbd_membrane_plasticity(**data)
    warp = np.array([-0.25, 0.5, -0.25])
    weft = np.array([-0.5, 0, 0.5])
    first = np.array([1, 0, 0])
    second = np.array([0, 0.6, 0.8])
    gradients = [np.outer(warp, first), np.outer(weft, second),
                 np.outer(warp, second) / 1.5 + np.outer(weft, first) / 1.25]
    expected = data['position'][0].astype(float)
    weights = np.diag([0.5, 1, 2])
    for index, gradient in enumerate(gradients):
        response = np.trace(gradient.T @ weights @ gradient)
        # Each mode's change is scaled by a third (three responsive mode rows at every node of the face), for the
        # multiplier and the motion alike.
        impulse = -[0.5, 0.25, 0.25][index] / (response + [1, 2, 0.5][index]) / 3
        check(result.multiplier[0, 0, index], impulse)
        expected += impulse * weights @ gradient
    check(result.position, expected)
    check(result.velocity, 2 * (expected - data['position'][0]))
    exact(result.dissipation, 0)


def test_reverse_shear(dtype):
    data = scene(dtype)
    data['flow_rate'].fill(2)
    data['iterations'] = 0
    for sign, energy in [(1, 4 * (0.6**2 - 0.125**2)), (-1, 4 * (0.6**2 + 1.075**2 - 2 * 0.125**2))]:
        data['position'][0, 2] = [sign * 0.6, 0.8, 0]
        result = pbd_membrane_plasticity(**data)
        check(result.rest, [1, 1, sign * 0.475])
        check(result.dissipation, energy)
        data.update(rest=result.rest, dissipation=result.dissipation)


def test_empty_faces(dtype):
    data = scene(dtype)
    for key in ('material', 'rest', 'yield_limit', 'flow_rate', 'compliance', 'dissipation', 'failed',
                'constraint_valid'):
        data[key] = data[key][:, :0]
    data['triangles'] = data['triangles'][:0]
    data['velocity'].fill(0.25)
    result = pbd_membrane_plasticity(**data)
    exact(result.position, data['position'] + 0.125)
    exact(result.velocity, 0.25)
    assert result.rest_metric.shape == (1, 0, 2, 2)


def test_local_failure(dtype):
    data = scene(dtype, 2, True)
    data['position'][:, 1, 0] = 1.5
    data['failure_limit'] = np.ones_like(data['rest'])
    data['failure_limit'][0, 0, 0] = 0.375
    data['dissipation'].fill(2)
    result = pbd_membrane_plasticity(**data)
    exact(result.failed, [[True, False], [False, False]])
    exact(result.rest[0, 0], [1, 1, 0])
    exact(result.dissipation[0, 0], 2)
    # Node 1 moves by the mean of the mode rows of its unbroken faces (3 rows, then 6): a ninth of one warp step each.
    check(result.position[:, 1, 0], [1.5 - 0.3125 / 9, 1.5 - 0.625 / 18])
    data.update(failed=result.failed, rest=result.rest, dissipation=result.dissipation)
    data['position'][:, 1, 0] = 1.25
    again = pbd_membrane_plasticity(**data)
    exact(again.failed, result.failed)
    exact(again.multiplier[0, 0], 0)
    exact(again.rest[0, 0], [1, 1, 0])


@pytest.mark.parametrize('case', ['singular', 'collapsed', 'parallel', 'disabled', 'padding', 'fixed'])
def test_no_response(dtype, case):
    data = scene(dtype)
    data['position'][0, 1, 0] = 1.5
    expected = data['position'].copy()
    if case == 'singular':
        data['material'].fill(0)
    elif case == 'collapsed':
        data['position'][0, 2] = expected[0, 2] = [2, 0, 0]
    elif case == 'parallel':
        data['position'][0, 1:] = expected[0, 1:] = [[1, 2, 3], [3, 6, 9]]
    elif case == 'disabled':
        data['constraint_valid'].fill(False)
        data['material'].fill(np.nan)
    elif case == 'padding':
        data['valid'][0, 2] = False
        expected[0, 2] = 0
    else:
        data['inv_mass'].fill(0)
    result = pbd_membrane_plasticity(**data)
    exact(result.position, expected)
    exact(result.velocity, 0)
    exact(result.multiplier, 0)
    if case != 'fixed':
        exact(result.rest, data['rest'])
        exact(result.dissipation, 0)


@pytest.mark.parametrize('field', ['rest', 'yield_limit', 'flow_rate', 'compliance', 'dissipation', 'triangles'])
def test_invalid_field(dtype, field):
    data = scene(dtype)
    data[field].fill(-1)
    with pytest.raises(ValueError):
        pbd_membrane_plasticity(**data)


def _square(envs, iterations=2):
    data = scene(np.float32, envs, True)
    data['triangles'] = np.array([[0, 1, 2], [3, 2, 1]])
    data['iterations'] = iterations
    data['position'][:, 3] = [1, 1, 0]
    for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid'):
        data[name] = data[name][:, :4].copy()
    data['inv_mass'][:] = [0, .5, 1, 1.25]
    data['position'][:, 0, 2] = -0.
    data['velocity'][:, 0, 0] = 7
    data['acceleration'][:, 0, 1] = 4
    data['dissipation'][:, 1] = .125
    return data


def _compile(program, initial, folder):
    from nki import _config
    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler = Path(find_spec('neuronxcc').origin).parent
    driver = compiler / 'starfish/bin/walrus_driver'
    tables = compiler / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*args):
        for name, value in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True, timeout=60)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(*initial), first, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.pbd.material.pbd_membrane_plasticity import kernel
    programs = {}

    def execute(data):
        model, packed = kernel.prepare(**data)
        key = (model.particles, model.triangles.tobytes(), model.iterations)
        if key not in programs:
            program = kernel.build(model)
            assert 0 < program.sbuf_peak <= 212984
            launch = program.simulate_batch
            if request.param == 'trn2':
                launch = _compile(program, next(program.batches(packed)), tmp_path_factory.mktemp('membrane'))
            programs[key] = program, launch
        program, launch = programs[key]
        batches = [launch(*args) for args in program.batches(packed)]
        assert len(batches) == (packed.nenv + 127) // 128
        for batch in batches:
            assert len(batch) == 8
            assert all(value.dtype == np.float32 for value in batch[:-1])
            assert batch[-1].dtype == np.int32 and np.isin(batch[-1], [0, 1]).all()
        return kernel.unpack(batches, packed.nenv, model.particles, len(data['triangles']))

    return execute


def _check(actual, expected, data):
    np.testing.assert_array_equal(actual.failed, expected.failed, strict=True)
    for name, result, target in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        ratio = np.zeros(target.shape, float)
        ref = target[finite].astype(float)
        ratio[finite] = abs(result[finite] - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref)))
        assert ratio.max() <= 1, name
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    for result, target in zip(actual[:3], expected[:3], strict=True):
        assert result[stationary].tobytes() == target[stationary].tobytes()
    frozen = ~data['constraint_valid'] | expected.failed | ~data['valid'][:, data['triangles']].all(axis=-1)
    for result, target in zip(actual[3:7], expected[3:7], strict=True):
        assert result[frozen].tobytes() == target[frozen].tobytes()
    if 'failure_limit' in data:
        enabled = data['constraint_valid'] & ~data['failed'] & data['valid'][:, data['triangles']].all(axis=-1)
        points = expected.predicted_position[:, data['triangles']][enabled]
        modes, _, usable = _membrane_modes(points, _material_inverse(data['material'][enabled]))
        limit = data['failure_limit'][enabled][usable]
        gap = abs(abs(modes[usable] - data['rest'][enabled][usable]) - limit)
        near = np.count_nonzero(gap < 16 * np.finfo(np.float32).eps * (1 + limit))
        assert near <= .01 * limit.size


def _step(run, data):
    expected = reference(**data)
    actual = run(data)
    _check(actual, expected, data)
    return actual


def test_elastic_fixed(run):
    data = _square(1)
    data['position'][:, 1, 0] += .0625
    result = _step(run, data)
    np.testing.assert_array_equal(result.rest, data['rest'])
    np.testing.assert_array_equal(result.dissipation, data['dissipation'])
    assert result.position[0, 1, 0] < result.predicted_position[0, 1, 0]


def test_biaxial_shared_edge(run):
    data = _square(129)
    data['velocity'][:, [1, 3], 0] = .75 + np.arange(129)[:, None] / 512
    data['acceleration'][:, [2, 3], 1] = -1.5
    data['constraint_valid'][1::3, 1] = False
    data['valid'][2::5, 3] = False
    data['inv_mass'][3::7, 2] = 0
    result = _step(run, data)
    assert (result.rest[:, 0, 0] > 1).all()
    np.testing.assert_array_equal(result.rest[:, 0, 1] < 1, data['inv_mass'][:, 2] > 0)
    assert result.position[-1, 1, 0] != result.position[0, 1, 0]


def test_rotated_material_and_load(run):
    data = _square(7)
    data['acceleration'][:, [1, 3], 0] = 2
    first = _step(run, data)
    data['material'][:] = data['material'] @ np.array([[0, 1], [-1, 0]], np.float32)
    second = _step(run, data)
    assert first.rest[0, 0, 0] > 1 == second.rest[0, 0, 0]
    assert second.rest[0, 0, 1] > 1 == first.rest[0, 0, 1]
    data['acceleration'][:, [1, 3], 0] = -1.5
    data['flow_rate'][:, :, 1] = .75
    data['yield_limit'][:, :, 1] = .0625
    data['compliance'][:, 1] *= 2
    assert (_step(run, data).rest[:, 0, 1] < 1).all()


def test_oblique_shear(run):
    data = _square(7)
    data['material'][:, 0] = [[1, 1], [2, 1.25], [.75, 2]]
    data['position'][:, 2] = [.5, 1, .25]
    data['position'][:, 3, 2] = np.arange(7) / 16
    data['rest'][:, 1, 2] = -.2
    data['inv_mass'][:, 0] = .75
    data['velocity'][:, 0] = 0
    data['acceleration'][:, 0] = 0
    result = _step(run, data)
    assert np.any(result.rest_metric[:, 0, 0, 1] != 0)
    assert np.any(result.multiplier[..., 2] != 0)


def test_failure_and_degeneracy(run):
    data = _square(7)
    data['position'][:, 1, 0] = 1.625
    data['failure_limit'] = np.full_like(data['rest'], 2.)
    data['failure_limit'][0, 0, 0] = .5
    data['failed'][1, 1] = True
    data['material'][2, 0] = 0
    data['position'][3, 2] = [.5, 0, 0]
    data['constraint_valid'][4, 1] = False
    data['material'][4, 1] = np.nan
    data['compliance'][4, 1] = np.nan
    data['valid'][5, 3] = False
    data['inv_mass'][6] = 0
    result = _step(run, data)
    assert result.failed.sum() == 2 and result.failed[0, 0]
    for field in ('multiplier', 'rest', 'dissipation'):
        baseline = np.zeros_like(result.multiplier) if field == 'multiplier' else data[field]
        assert getattr(result, field)[2:4, 0].tobytes() == baseline[2:4, 0].tobytes()
    assert not result.multiplier[6].any()
    data.update(failed=result.failed, rest=result.rest, dissipation=result.dissipation)
    data['position'][:, 1, 0] = 1
    np.testing.assert_array_equal(_step(run, data).failed, result.failed)


def test_load_unload_reverse(run):
    data = _square(7)
    expected_data = data.copy()
    history = []
    for load in (2., 0., -2., 1., -2., 0.):
        data['acceleration'][:, [1, 3], 0] = load
        expected = reference(**expected_data)
        actual = run(data)
        _check(actual, expected, data)
        history.append(actual.rest[0, 0, 0])
        for state, result in ((data, actual), (expected_data, expected)):
            state.update(position=result.position, velocity=result.velocity, rest=result.rest,
                         dissipation=result.dissipation, failed=result.failed)
    assert history[0] > 1 and history[-1] < max(history)


def test_zero_round_history(run):
    data = _square(1, 0)
    data['position'][:, 1, 0] = 1.5
    result = _step(run, data)
    assert result.rest[0, 0, 0] == 1.1875 and result.dissipation[0, 0] > 0
    assert result.position.tobytes() == result.predicted_position.tobytes()
    assert not result.multiplier.any()


def test_kernel_near_parallel_metric(run):
    data = _square(1, 0)
    data['position'][0, 2] = [1, np.finfo(np.float32).eps, 0]
    data['flow_rate'].fill(2)
    data['yield_limit'].fill(0)
    result = _step(run, data)
    assert .99 < result.rest[0, 0, 2] < 1
    assert np.linalg.eigvalsh(result.rest_metric[0, 0]).min() > 0


@pytest.mark.simulator
def test_nki_empty_faces():
    from neuron_sim.pbd.material.pbd_membrane_plasticity import kernel
    data = _square(7)
    data['triangles'] = data['triangles'][:0]
    for name in ('material', 'rest', 'yield_limit', 'flow_rate', 'compliance', 'dissipation', 'failed',
                 'constraint_valid'):
        data[name] = data[name][:, :0]
    data['velocity'][:, 1] = .25
    actual = kernel.pbd_membrane_plasticity(**data)
    for result, target in zip(actual, reference(**data), strict=True):
        np.testing.assert_array_equal(result, target, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['compliance', 'yield_limit', 'rest', 'flow_rate', 'dissipation', 'triangles'])
def test_nki_invalid_input(name):
    from neuron_sim.pbd.material.pbd_membrane_plasticity import kernel
    data = _square(1)
    data[name].fill(-1)
    with pytest.raises(ValueError):
        kernel.prepare(**data)


@pytest.mark.simulator
def test_nki_detect_missing_flow():
    from neuron_sim.pbd.material.pbd_membrane_plasticity import kernel
    data = _square(1)
    data['position'][:, 1, 0] = 1.5
    original = kernel._flow

    def faulty(context, active, modes, dt):
        zero = context.binary('fill', dt, 0.)
        compliance = original(context, active, modes, zero)
        context.release(zero)
        return compliance

    with patch.object(kernel, '_flow', faulty):
        corrupted = kernel.pbd_membrane_plasticity(**data)
    with pytest.raises(AssertionError, match='position'):
        _check(corrupted, reference(**data), data)
