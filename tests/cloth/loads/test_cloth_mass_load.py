"""Check nodal assembly and moments against individual triangle resultants.

Exercise the resident cloth reduction in both CPU simulation modes.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_mass_load.reference import cloth_mass_load
from neuron_sim.cloth.loads.cloth_mass_load.reference import cloth_mass_load as numpy_ref
from tests.support import compiled

FACES = np.array([[0, 1, 2], [2, 1, 3]])
REFERENCE = np.array([[0, 0, 0], [6, 0, 0], [0, 3, 0], [6, 6, 0], [7, -3, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _area(points):
    origin, first, second = points
    edge = first - origin
    side = second - origin
    return np.sqrt((edge @ edge) * (side @ side) - (edge @ side)**2) / 2


def _check_faces(result, reference, current, faces, density, fixed, acceleration, traction):
    dtype = current.dtype
    for field in result:
        assert field.dtype == dtype
    for env, points in enumerate(current.astype(np.float64)):
        mass = np.zeros(len(points))
        body = np.zeros_like(points)
        surface = np.zeros_like(points)
        total_mass = 0.0
        force = np.zeros(3)
        moment = np.zeros(3)
        fixed_force = np.zeros(3)
        fixed_moment = np.zeros(3)
        for index, nodes in enumerate(faces):
            face_mass = _area(reference[nodes].astype(np.float64)) * density[index]
            weight = face_mass * acceleration[env].astype(np.float64)
            load = _area(points[nodes]) * traction[env, index].astype(np.float64)
            total_mass += face_mass
            force += weight + load
            moment += np.cross(points[nodes].mean(axis=0), weight + load)
            for node in nodes:
                mass[node] += face_mass / 3
                body[node] += weight / 3
                surface[node] += load / 3
                if fixed[env, node]:
                    fixed_force += (weight + load) / 3
                    fixed_moment += np.cross(points[node], (weight + load) / 3)

        inverse = np.zeros_like(mass)
        mobile = (mass > 0) & ~fixed[env]
        inverse[mobile] = 1 / mass[mobile]
        np.testing.assert_array_equal(result.mass[env], mass)
        np.testing.assert_array_equal(result.inv_mass[env], inverse.astype(dtype))
        np.testing.assert_array_equal(result.body_force[env], body)
        np.testing.assert_array_equal(result.face_force[env], surface)
        np.testing.assert_array_equal(result.fixed_load[env], np.where(fixed[env, :, None], body + surface, 0))
        assert result.mass[env].sum() == total_mass
        applied = result.body_force[env] + result.face_force[env]
        for nodal, resultant, torque in (
            (applied, force, moment),
            (result.fixed_load[env], fixed_force, fixed_moment),
            (applied - result.fixed_load[env], force - fixed_force, moment - fixed_moment),
        ):
            np.testing.assert_array_equal(nodal.sum(axis=0), resultant)
            np.testing.assert_array_equal(np.cross(points, nodal).sum(axis=0), torque)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('pins', [[], [1, 2], [0, 2, 4], [0, 1, 2, 3, 4]], ids=['free', 'edge', 'mixed', 'all'])
def test_patch(dtype, nenv, pins):
    reference = REFERENCE.astype(dtype)
    rows = np.arange(nenv)
    current = np.broadcast_to(reference, (nenv, *reference.shape)).copy()
    current[:, :, 0] *= (2 + rows % 3)[:, None]
    current[:, :, 1:] = reference[:, 1:2] * [3, 4]
    current[:, 3, 0] += (rows % 4) * 6
    current += np.column_stack((rows, -rows, rows % 5 + 2))[:, None, :]
    acceleration = np.column_stack((rows % 3, rows % 5 - 2, -9 + rows % 4)).astype(dtype)
    traction = np.tile(np.array([[2, -3, 1], [-1, 4, 2]], dtype=dtype), (nenv, 1, 1))
    traction[:, 1, 2] += rows % 7
    fixed = np.zeros((nenv, len(reference)), dtype=bool)
    fixed[:, pins] = True
    fixed[1::2, 1] ^= True
    density = np.array([0.5, 2], dtype=dtype)
    result = cloth_mass_load(reference, current, FACES, density, fixed, acceleration, traction)
    _check_faces(result, reference, current, FACES, density, fixed, acceleration, traction)


@pytest.mark.parametrize('vertices, share', [
    ([[0, 0, 0], [6, 0, 0], [0, 3, 0]], 3),
    ([[0, 0, 0], [0, 3, 0], [6, 0, 0]], 3),
    ([[1, 2, 3], [1, 2, 9], [1, 8, 3]], 6),
    ([[0, 0, 0], [6, 0, 0], [3, 0, 0]], 0),
    ([[1, 1, 1]] * 3, 0),
], ids=['rest', 'flipped', 'stretched', 'line', 'point'])
def test_current_area_only_changes_traction(dtype, vertices, share):
    reference = REFERENCE[:3].astype(dtype)
    current = np.array([vertices], dtype=dtype)
    result = cloth_mass_load(reference, current, FACES[:1], 2, [True, True, False], [1, 2, -3], [3, -1, 2])
    np.testing.assert_array_equal(result.mass, [[6, 6, 6]])
    np.testing.assert_array_equal(result.inv_mass, np.array([[0, 0, 1 / 6]], dtype=dtype))
    np.testing.assert_array_equal(result.body_force, [[[6, 12, -18]] * 3])
    load = np.array([3, -1, 2]) * share
    np.testing.assert_array_equal(result.face_force, [[load] * 3])
    np.testing.assert_array_equal(result.fixed_load, [[load + [6, 12, -18]] * 2 + [[0, 0, 0]]])


def test_invalid_reference_between_valid_faces(dtype):
    current = np.tile(REFERENCE.astype(dtype), (2, 1, 1))
    reference = current.copy()
    reference[0, 4] = [3, 0, 0]
    reference[1, 4] = reference[1, 0]
    faces = np.array([[0, 1, 2], [0, 1, 4], [2, 1, 3], [2, 2, 3]])
    with np.errstate(all='raise'):
        result = cloth_mass_load(reference, current, faces, [1, 9, 2, 7], False, [0, 0, 0], [1, 0, 0])
    np.testing.assert_array_equal(result.mass, [[3, 15, 15, 12, 0]] * 2)
    np.testing.assert_array_equal(result.face_force[..., 0], [[3, 9, 9, 6, 0]] * 2)
    np.testing.assert_array_equal(result.inv_mass[:, 4], 0)
    np.testing.assert_array_equal(result.body_force, 0)
    np.testing.assert_array_equal(result.fixed_load, 0)


def test_zero_density_keeps_traction(dtype):
    reference = REFERENCE.astype(dtype)
    with np.errstate(all='raise'):
        result = cloth_mass_load(reference, reference[None], FACES, [0, 1], [False, True, True, True, False],
                                 [0, 0, -2], [1, 0, 0])
    np.testing.assert_array_equal(result.mass, [[0, 6, 6, 6, 0]])
    np.testing.assert_array_equal(result.inv_mass, 0)
    np.testing.assert_array_equal(result.face_force[0, 0], [3, 0, 0])
    np.testing.assert_array_equal(result.fixed_load, [[[0, 0, 0], [9, 0, -12], [9, 0, -12], [6, 0, -12], [0, 0, 0]]])


def test_reference_and_density_per_environment(dtype):
    current = np.tile(REFERENCE[:3].astype(dtype), (3, 1, 1))
    reference = current.copy()
    reference[1, 2] = [3, 0, 0]
    reference[2, 2] = [0, 0, 6]
    result = cloth_mass_load(reference, current, FACES[:1], [[1], [2], [3]], False, [0, -1, 0], [0, 0, -1])
    np.testing.assert_array_equal(result.mass, [[3] * 3, [0] * 3, [18] * 3])
    np.testing.assert_array_equal(result.face_force[..., 2], [[-3] * 3, [0] * 3, [-3] * 3])
    np.testing.assert_array_equal(result.body_force[..., 1], [[-3] * 3, [0] * 3, [-18] * 3])


def test_no_faces(dtype):
    reference = REFERENCE.astype(dtype)
    result = cloth_mass_load(reference, reference[None], FACES[:0], 1, False, [0, -1, 0], [1, 2, 3])
    for field in result:
        np.testing.assert_array_equal(field, 0)


KERNEL_FACES = np.array([[0, 1, 2], [2, 1, 3], [0, 2, 4]], np.int32)
KERNEL_REFERENCE = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [3, 2, 1], [-1, 1, 2], [9, 8, 7]], np.float32)
CASES = ('shared', 'oblique', 'massless', 'collapse', 'invalid', 'threshold', 'reindex', 'switch', 'nonfinite')


def _inputs(case, nenv):
    env = np.arange(nenv)
    reference = np.broadcast_to(KERNEL_REFERENCE, (nenv, *KERNEL_REFERENCE.shape)).copy()
    current = reference.copy()
    current[:, 3, 2] += (env % 11) / 8
    current[:, 1, 1] = -0.5
    density = np.broadcast_to(np.array([2, 0.5, 3], np.float32), (nenv, 3)).copy()
    density[:, 1] += (env % 7) / 4
    fixed = (env[:, None] + np.arange(6)) % 3 == 1
    acceleration = np.broadcast_to(np.array([0.25, -2, 1], np.float32), (nenv, 3)).copy()
    traction = np.broadcast_to(np.array([[2, -1, 0], [-1, 4, 2], [0.5, 2, -3]], np.float32), (nenv, 3, 3)).copy()
    faces = KERNEL_FACES
    if case == 'oblique':
        rng = np.random.default_rng(106)
        reference += rng.uniform(-0.25, 0.25, reference.shape).astype(np.float32)
        current += rng.uniform(-0.5, 0.5, current.shape).astype(np.float32)
        traction += rng.uniform(-1, 1, traction.shape).astype(np.float32)
    elif case == 'massless':
        density[:, :2] = 0
        density[::2] = 0
    elif case == 'collapse':
        current[:, 3] = current[:, 2]
        current[::3] = 0
    elif case == 'invalid':
        reference[:, 3] = reference[:, 1]
        reference[::2, 4] = 2 * reference[::2, 2]
    elif case == 'threshold':
        reference[:, 4] = reference[:, 2]
        reference[:, 4, 0] = np.array([2, 1, 4], np.float32)[env % 3] * np.finfo(np.float32).eps
    elif case == 'reindex':
        faces = KERNEL_FACES[::-1, ::-1]
    elif case == 'nonfinite':
        acceleration[-1] = [np.nan, np.inf, -np.inf]
        traction[-1, 1, 0] = np.nan
    return reference, current, faces, density, fixed, acceleration, traction


def _compiled(program, inputs, folder):
    from neuron_sim.cloth.loads.cloth_mass_load import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    reference, current, _, density, fixed, acceleration, traction = inputs
    data = SimpleNamespace(nenv=len(current), reference=reference, current=current, density=density, fixed=fixed,
                           acceleration=acceleration, traction=traction)
    batches = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, tiles = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(tiles)
    shapes = (current.shape[:2],) * 2 + (current.shape,) * 3
    fields = (np.concatenate(parts)[:data.nenv].reshape(shape)
              for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True))
    return kernel.ClothMassLoad(*fields)


def _check(actual, inputs):
    with np.errstate(invalid='ignore'):
        expected = numpy_ref(*inputs)
    fixed = inputs[4]
    np.testing.assert_array_equal(actual.mass > 0, expected.mass > 0)
    np.testing.assert_array_equal(actual.inv_mass > 0, expected.inv_mass > 0)
    np.testing.assert_array_equal(actual.inv_mass[fixed | (expected.mass == 0)], 0)
    np.testing.assert_array_equal(actual.fixed_load[~fixed], 0)
    np.testing.assert_array_equal(actual.fixed_load[fixed], actual.body_force[fixed] + actual.face_force[fixed])
    worst = (0., 'mass', (0, 0))
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        for classify in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classify(got), classify(want), err_msg=name)
        inactive = want == 0
        if name == 'fixed_load':
            inactive &= (expected.body_force == 0) & (expected.face_force == 0)
        np.testing.assert_array_equal(got[inactive], 0, err_msg=name)
        finite = np.isfinite(want)
        target = want[finite].astype(np.float64)
        ratio = np.zeros(want.shape, np.float64)
        ratio[finite] = abs(got[finite] - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[index]), name, index))
    assert worst[0] <= 1, worst


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['level1', 'level2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_cloth(level, nenv, case, tmp_path):
    from neuron_sim.cloth.loads.cloth_mass_load import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _inputs(case, nenv)
    program = kernel.build(faces=inputs[2], nvertex=inputs[1].shape[1])
    for frame in range(2 if case == 'switch' else 1):
        if frame:
            inputs[4][:] = ~inputs[4]
        if level == 'level1':
            with simulator_only(), np.errstate(invalid='ignore'):
                result = kernel.cloth_mass_load(*inputs)
        else:
            result = _compiled(program, inputs, tmp_path / str(frame))
        _check(result, inputs)


@pytest.mark.simulator
def test_level1_closed_form():
    from neuron_sim.cloth.loads.cloth_mass_load import kernel
    from tests.support.kernel_contract_checks import simulator_only

    current = np.broadcast_to(KERNEL_REFERENCE * 2, (129, *KERNEL_REFERENCE.shape))
    with simulator_only():
        result = kernel.cloth_mass_load(KERNEL_REFERENCE, current, KERNEL_FACES[:1], 2, [True] + [False] * 5,
                                        [0, -2, 0], [1, 0, 3], G=2)
    np.testing.assert_array_equal(result.mass, np.tile([2, 2, 2, 0, 0, 0], (129, 1)))
    np.testing.assert_array_equal(result.fixed_load[:, 0], np.tile([4, -4, 12], (129, 1)))
    np.testing.assert_array_equal(result.fixed_load[:, 1:], 0)


@pytest.mark.simulator
def test_level1_no_faces():
    from neuron_sim.cloth.loads.cloth_mass_load import kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        result = kernel.cloth_mass_load(KERNEL_REFERENCE, KERNEL_REFERENCE[None], np.empty((0, 3), np.int32), 1, True,
                                        2, 3)
    for field in result:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('block', [2, 3])
def test_blocks_give_the_same_bits(block):
    """The kernel of a mesh too large for one partition evaluates its faces in blocks (``_build_blocks``): blocks
    of 2 and 3 faces (the last moved back) give the bits of the whole-mesh kernel, on random positions, densities,
    pins, loads and tractions over a mesh whose faces share vertices out of order."""
    import nki

    from neuron_sim.cloth.loads.cloth_mass_load import kernel

    faces = np.array([[0, 1, 2], [2, 1, 3], [0, 2, 4], [4, 2, 5], [5, 3, 2], [1, 0, 6], [6, 3, 1]], np.int32)
    nodes = 7
    rng = np.random.default_rng(2)
    args = (rng.normal(size=(128, 1, nodes, 3)).astype(np.float32),
            rng.normal(size=(128, 1, nodes, 3)).astype(np.float32),
            rng.uniform(0, 1, (128, 1, len(faces), 1)).astype(np.float32),
            (rng.uniform(size=(128, 1, nodes, 1)) < .3).astype(np.int32),
            rng.normal(size=(128, 1, 1, 3)).astype(np.float32),
            rng.normal(size=(128, 1, len(faces), 3)).astype(np.float32))
    whole = kernel._build_whole(1, faces, nodes)
    blocked = kernel._build_blocks(1, faces, nodes, block)
    for name, expected, actual in zip(kernel.BINDING.writes, nki.simulate(whole.function)(*args),
                                      nki.simulate(blocked.function)(*args), strict=True):
        expected, actual = (np.asarray(value).reshape(128, nodes, -1) for value in (expected, actual))
        np.testing.assert_array_equal(actual.view(np.int32), expected.view(np.int32), err_msg=name)


@pytest.mark.simulator
def test_weight_term_compiles_once_on_trainium():
    """The weight term launches ``cloth_mass_load`` from the host every step and for every environment. Its kernel
    is built once per mesh (``kernel._built``), so the device compiles it once: a kernel built anew per call is a new
    kernel function, which the chip compiled again on every step (5.7 s a step for an 11 x 11 sheet)."""
    from unittest.mock import patch

    from neuron_sim.runtime import device as _device
    from tests.cloth.core.test_cloth_sheet_sizes import sheet
    from tests.support.simulated_trainium import trainium

    compiled = []
    with trainium():
        stand_in = _device._compile

        def count(kernel):
            compiled.append(kernel.segment)
            return stand_in(kernel)

        with patch.object(_device, '_compile', count):
            sim, _ = sheet('trainium', 5)
            sim.step(3)
    assert compiled.count('cloth_mass_load') == 1, compiled


@pytest.mark.simulator
def test_routed_sees_the_device_launch_of_a_kept_kernel():
    """``wiring_device.routed`` proves that the weight term ran its kernel on trainium by the launch alone: the
    kernel is built once per mesh, so a later step builds nothing, and on a chip the launch runs the compiled
    program without ``nki.simulate``. Here the stand-in runtime does the same (it runs the NKI simulator through
    a function the block does not watch), so only ``executor.launch`` can show the launch."""
    from unittest.mock import patch

    import nki

    from tests.api.deformables.test_trainium_materials import _cloth
    from tests.support import simulated_trainium
    from tests.support.wiring_device import routed

    unwatched = nki.simulate

    def chip(kernel, args):
        return unwatched(kernel.function)(*args)

    with simulated_trainium.trainium(), patch.object(simulated_trainium, 'simulate', chip):
        sim, _ = _cloth('trainium')
        sim.step()
        with routed(['cloth_mass_load'], device='trn') as record:
            sim.step()
    assert record.builds['cloth_mass_load'] == 0
    assert any(module.startswith('neuron_sim.cloth.loads.cloth_mass_load') for module in record.launches)


@pytest.mark.simulator
def test_a_cloth_field_read_copies_that_field_only_on_trainium():
    """``sim.solver('cloth').read(name)`` copies only the fields it is asked for from the device: the weight term
    reads seven cloth fields a step, and each read copied the whole declared state (on a chip about 92 ms a step
    of host time for a 32 x 32 sheet). The values are those of a read of every field."""
    from unittest.mock import patch

    from neuron_sim.runtime import device as _device
    from tests.api.deformables.test_trainium_materials import _cloth
    from tests.support.simulated_trainium import trainium

    with trainium():
        sim, _ = _cloth('trainium')
        sim.step()
        cloth = sim.solver('cloth')
        everything = cloth.read()
        transfer = _device._transfer_tensor
        with patch.object(_device, '_transfer_tensor', side_effect=transfer) as copies:
            one = cloth.read('position')
        assert copies.call_count == 1
        assert one.keys() == {'position'}
        np.testing.assert_array_equal(one['position'], everything['position'])
        with patch.object(_device, '_transfer_tensor', side_effect=transfer) as copies:
            two = cloth.read('velocity', 'position', env_ids=[1])
        assert copies.call_count == 2
        for name in two:
            np.testing.assert_array_equal(two[name], everything[name][[1]])
