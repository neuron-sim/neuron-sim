"""Closed-form triangles and independent three-edge energy differences.

Check actual NKI and compiled trn2 outputs against the reference.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_orthotropic.reference import cloth_orthotropic
from neuron_sim.cloth.core.cloth_orthotropic.reference import cloth_orthotropic as numpy_ref
from tests.support import compiled as compiled_support

FACE = np.array([[0, 1, 2]])
UV = np.array([[[0, 0], [2, 0], [0, 3]]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, *, difference=False):
    tolerance = 32 * np.finfo(actual.dtype).eps
    if difference:
        tolerance = max(tolerance, 32 * np.finfo(np.float64).eps ** (2 / 3))
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize('columns, modes', [
    ([[1, 0, 0], [0, 1, 0]], [0, 0, 0]),
    ([[0, 0, -1], [1, 0, 0]], [0, 0, 0]),
    ([[1.5, 0, 0], [0, 1, 0]], [0.625, 0, 0]),
    ([[1, 0, 0], [0, 1.5, 0]], [0, 0.625, 0]),
    ([[0.5, 0, 0], [0, 1.5, 0]], [-0.375, 0.625, 0]),
    ([[1, 0, 0], [0.6, 0, 0.8]], [0, 0, 0.6]),
    ([[1, 0, 0], [-0.5, 1, 0]], [0, 0.125, -0.5]),
    ([[0, 1, 0], [0, 1, 0]], [0, 0, 1]),
    ([[0, 0, 0], [0, 0, 0]], [-0.5, -0.5, 0]),
])
def test_single_face(dtype, columns, modes):
    current = (UV @ columns + [1, -1, 0]).astype(dtype)
    result = cloth_orthotropic(UV.astype(dtype), current, FACE, 2, 5, 3)
    np.testing.assert_array_equal(result.valid, [[True]])
    for field in result[:-1]:
        assert field.dtype == dtype
    warp, weft, shear = modes
    along, across = np.asarray(columns)
    at_one = -1.5 * (2 * warp * along + 3 * shear * across)
    at_two = -(5 * weft * across + 3 * shear * along)
    expected = np.array([[-at_one - at_two, at_one, at_two]])
    _close(result.warp_energy, [[3 * warp**2]])
    _close(result.weft_energy, [[7.5 * weft**2]])
    _close(result.shear_energy, [[4.5 * shear**2]])
    _close(result.force, expected[:, None])
    _close(result.node_force, expected)


def _energy(uv, points, stiffness):
    """Recover strains by fitting the three changes in squared side length."""
    sides = np.roll(uv, -1, axis=-2) - uv
    du, dv = sides.T
    system = np.column_stack((du**2, dv**2, du * dv))
    moved = np.roll(points, -1, axis=-2) - points
    change = np.sum(moved**2, axis=-1) - np.sum(sides**2, axis=-1)
    modes = np.linalg.solve(system, change[..., None])[..., 0] / 2
    area = abs(np.linalg.det(sides[:2])) / 2
    return area * stiffness * modes**2 / 2


def _reference_check(reference, current, faces, stiffness):
    result = cloth_orthotropic(reference, current, faces, *np.moveaxis(stiffness, -1, 0))
    assert result.valid.all()
    expected = np.zeros(current.shape)
    step = np.cbrt(np.finfo(np.float64).eps)
    offsets = step * np.eye(9).reshape(9, 1, 3, 3)
    for index, nodes in enumerate(faces):
        points = current[:, nodes].astype(np.float64)
        uv = reference[index].astype(np.float64)
        params = stiffness[..., index, :].astype(np.float64)
        energy = _energy(uv, points, params)
        for mode, actual in enumerate(result[:3]):
            _close(actual[:, index], energy[:, mode])
        minus = _energy(uv, points - offsets, params)
        plus = _energy(uv, points + offsets, params)
        force = ((minus - plus).sum(axis=-1) / (2 * step)).T.reshape(points.shape)
        _close(result.force[:, index], force, difference=True)
        for slot, node in enumerate(nodes):
            expected[:, node] += force[:, slot]
    _close(result.node_force, expected, difference=True)
    _close(result.force.sum(axis=2), 0)
    _close(np.cross(current[:, faces], result.force).sum(axis=2), 0)
    _close(result.node_force.sum(axis=1), 0)
    _close(np.cross(current, result.node_force).sum(axis=1), 0)


@pytest.mark.parametrize('stiffness', [[2, 0, 0], [0, 5, 0], [0, 0, 3], [2, 5, 3], [0, 0, 0]])
@pytest.mark.parametrize('flip', [False, True])
def test_oblique_material(dtype, stiffness, flip):
    reference = np.array([[[1, -2], [3, -1], [0.5, 0]]], dtype=dtype)
    if flip:
        reference[..., 0] *= -1
    current = np.array([[[0.2, 0, 0.3], [1.9, 1, 1], [-0.2, 1.8, -0.5]]], dtype=dtype)
    _reference_check(reference, current, FACE, np.array([stiffness], dtype=dtype))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(dtype, nenv):
    faces = np.array([[0, 1, 2], [2, 1, 3], [2, 4, 3]])
    reference = np.array([[0, 0], [2, 0], [0, 2], [2, 2], [1, 4]], dtype=dtype)[faces]
    rng = np.random.default_rng(631)
    base = [[0, 0, 0], [2, 0, 0.5], [0, 2, 0], [2, 2, -0.25], [1, 4, 0], [0, 0, 0]]
    current = (base + rng.uniform(-0.15, 0.15, (nenv, 6, 3))).astype(dtype)
    stiffness = rng.uniform(0.25, 2, (nenv, 3, 3)).astype(dtype)
    _reference_check(reference, current, faces, stiffness)


def test_rigid_rotation(dtype):
    angle = np.linspace(-np.pi, np.pi, 7)
    cosine, sine = np.cos(angle), np.sin(angle)
    axes = np.zeros((7, 2, 3))
    axes[:, 0, 0] = cosine
    axes[:, 0, 2] = sine
    axes[:, 1, 1] = 1
    current = (UV @ axes + [0.25, -1, 0.5]).astype(dtype)
    result = cloth_orthotropic(UV.astype(dtype), current, FACE, 2, 5, 3)
    assert result.valid.all()
    for field in result[:-1]:
        _close(field, 0)


def test_degenerate_between_valid_faces(dtype):
    reference = np.repeat(UV.astype(dtype), 5, axis=0)
    reference[1, 1] = 0
    reference[2, 2] = [4, 0]
    reference[3, 2] = [1, np.finfo(dtype).eps]
    current = np.array([[[0, 0, 0], [3, 0, 0], [0, 3, 0]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = cloth_orthotropic(reference, current, np.repeat(FACE, 5, axis=0), 2, 5, 3)
    np.testing.assert_array_equal(result.valid, [[True, False, False, False, True]])
    for field in result[:4]:
        np.testing.assert_array_equal(field[:, 1:4], 0)
    _close(result.node_force, [[[5.625, 0, 0], [-5.625, 0, 0], [0, 0, 0]]])


LIMIT = 16 * np.finfo(np.float32).eps
CASES = ('warp', 'weft', 'shear', 'swap', 'rotation', 'oblique', 'flip', 'disabled', 'collapse',
         'shared', 'invalid', 'tail', 'nonfinite', 'grouped')


def _case(case):
    nenv = {'warp': 1, 'tail': 129, 'grouped': 257}.get(case, 7)
    faces = np.array([[0, 1, 2]])
    reference = np.array([[[0, 0], [1, 0], [0, 1]]], np.float32)
    current = np.zeros((nenv, 3, 3), np.float32)
    current[:, 1, 0] = current[:, 2, 1] = 1
    stiffness = (2, 5, 3)
    if case in ('warp', 'weft'):
        axis = int(case == 'weft')
        current[:, axis + 1, axis] = 1.25
    elif case in ('shear', 'swap'):
        current[:, 2, 0] = 0.25
        if case == 'swap':
            reference = reference[..., ::-1]
            stiffness = (5, 2, 3)
    elif case == 'rotation':
        angles = np.linspace(-np.pi, np.pi, nenv)
        current[:, 1, 0] = np.cos(angles)
        current[:, 1, 2] = np.sin(angles)
        current += [0.25, -1, 0.5]
    elif case in ('oblique', 'flip', 'disabled'):
        reference[:] = [[1, -2], [3, -1], [0.5, 0]]
        current[:] = [[0.2, 0, 0.3], [1.9, 1, 1], [-0.2, 1.8, -0.5]]
        if case == 'flip':
            reference[..., 0] *= -1
        if case == 'disabled':
            stiffness = (0, 0, 0)
    elif case == 'collapse':
        current[::2] = 0
        current[1::2, 2] = 2 * current[1::2, 1]
    elif case == 'invalid':
        faces = np.repeat(faces, 5, axis=0)
        reference = np.repeat(reference, 5, axis=0)
        reference[1, 1] = 0
        reference[2, 2] = [4, 0]
        reference[3, 2] = [1, np.finfo(np.float32).eps]
        current[:, 1, 0] = 1.5
    elif case == 'nonfinite':
        current[:, 1, 0] = 1.25
        current[1, 2, 1] = np.nan
        warp = np.full((nenv, 1), 2, np.float32)
        warp[4] = np.inf
        stiffness = (warp, 5, 3)
    elif case in ('shared', 'tail', 'grouped'):
        faces = np.array([[0, 1, 2], [2, 1, 3], [2, 4, 3]])
        base = np.array([[0, 0, 0], [2, 0, 0.5], [0, 2, 0], [2, 2, -0.25], [1, 4, 0], [0, 0, 0]], np.float32)
        reference = base[faces, :2]
        rng = np.random.default_rng(631)
        current = (base + rng.uniform(-0.15, 0.15, (nenv, 6, 3))).astype(np.float32)
        stiffness = tuple(rng.uniform(0.25, 2, (nenv, 3, 3)).astype(np.float32).transpose(2, 0, 1))
    else:
        raise AssertionError(case)
    return reference, current, faces, *stiffness


def _kernel_check(case, actual, expected):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    if case in ('shear', 'swap'):
        transverse = actual.weft_energy if case == 'shear' else actual.warp_energy
        np.testing.assert_array_equal(transverse, 5 / 4096)
        np.testing.assert_array_equal(actual.shear_energy, 3 / 64)
    elif case == 'invalid':
        np.testing.assert_array_equal(actual.valid, np.broadcast_to([True, False, False, False, True], (7, 5)))
    elif case == 'nonfinite':
        bad = ~np.isfinite(actual.node_force).all(axis=(1, 2))
        np.testing.assert_array_equal(np.flatnonzero(bad), [1, 4])
    worst = (-1., '', ())
    for name in expected._fields[:-1]:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype and got.shape == ref.shape
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        assert np.isfinite(got[finite]).all()
        if case in ('disabled', 'invalid', 'warp', 'weft', 'shear', 'swap', 'collapse'):
            np.testing.assert_array_equal(got[ref == 0], 0)
        ratio = np.zeros(ref.shape)
        values = ref[finite].astype(np.float64)
        ratio[finite] = abs(got[finite] - values) / (abs(values) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[index]), name, index))
    assert worst[0] <= LIMIT, worst
    if case in ('shared', 'tail', 'grouped'):
        np.testing.assert_array_equal(actual.node_force[:, -1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.cloth.core.cloth_orthotropic import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = _case(case)
    with np.errstate(invalid='ignore'):
        expected = numpy_ref(*args)
        with simulator_only():
            actual = kernel.cloth_orthotropic(*args, G=2 if case == 'grouped' else 1)
    _kernel_check(case, actual, expected)


# The reference refuses a NaN stress as asymmetric (cloth_tension_field), so the tension-field mode has no
# 'nonfinite' case.
TENSION_CASES = tuple(case for case in CASES if case != 'nonfinite')


@pytest.mark.simulator
@pytest.mark.parametrize('case', TENSION_CASES)
def test_level1_tension_field(case):
    """``tension_field=True``: the kernel relaxes the stress as cloth_tension_field does; energies unrelaxed."""
    from neuron_sim.cloth.core.cloth_orthotropic import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = _case(case)
    expected = numpy_ref(*args, tension_field=True)
    with simulator_only():
        actual = kernel.cloth_orthotropic(*args, tension_field=True, G=2 if case == 'grouped' else 1)
    _kernel_check(case, actual, expected)


@pytest.mark.simulator
def test_tension_field_relaxes_compression():
    """A face compressed along the weft and stretched along the warp: the tension-field forces differ from the
    orthotropic ones (the compression is dropped), and the energies are the same."""
    from neuron_sim.cloth.core.cloth_orthotropic import kernel
    from tests.support.kernel_contract_checks import simulator_only

    reference, current, faces, *stiffness = _case('warp')
    current = current.copy()
    current[:, 2, 1] = 0.75
    with simulator_only():
        plain = kernel.cloth_orthotropic(reference, current, faces, *stiffness)
        relaxed = kernel.cloth_orthotropic(reference, current, faces, *stiffness, tension_field=True)
    expected = numpy_ref(reference, current, faces, *stiffness, tension_field=True)
    _kernel_check('warp', relaxed, expected)
    for name in ('warp_energy', 'weft_energy', 'shear_energy', 'valid'):
        np.testing.assert_array_equal(getattr(relaxed, name), getattr(plain, name))
    assert not np.allclose(relaxed.force, plain.force)


@pytest.mark.simulator
def test_default_mode_program_is_unchanged():
    """The tension-field mode adds instructions only when it is selected."""
    from neuron_sim.cloth.core.cloth_orthotropic import kernel

    reference, current, faces, *_ = _case('shared')
    plain = kernel.build(reference, faces, current.shape[1])
    assert dict(plain.instructions) == dict(kernel.build(reference, faces, current.shape[1],
                                                         tension_field=False).instructions)
    relaxed = kernel.build(reference, faces, current.shape[1], tension_field=True)
    assert sum(relaxed.instructions.values()) > sum(plain.instructions.values())


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, tmp_path):
    from neuron_sim.cloth.core.cloth_orthotropic import kernel
    from neuron_sim.runtime.conv import Kernel

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = []

    def compiled(program, *inputs):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], (0, 1)).all()
        launches.append(neff)
        return outputs

    args = _case(case)
    with np.errstate(invalid='ignore'):
        expected = numpy_ref(*args)
        with patch.object(Kernel, 'simulate_batch', compiled):
            actual = kernel.cloth_orthotropic(*args, G=2 if case == 'grouped' else 1)
    assert len(launches) == (2 if case in ('tail', 'grouped') else 1)
    _kernel_check(case, actual, expected)


@pytest.mark.compiled
@pytest.mark.parametrize('case', TENSION_CASES)
def test_level2_tension_field(case, tmp_path):
    from neuron_sim.cloth.core.cloth_orthotropic import kernel
    from neuron_sim.runtime.conv import Kernel

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = []

    def compiled(program, *inputs):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        launches.append(neff)
        return outputs

    args = _case(case)
    expected = numpy_ref(*args, tension_field=True)
    with patch.object(Kernel, 'simulate_batch', compiled):
        actual = kernel.cloth_orthotropic(*args, tension_field=True, G=2 if case == 'grouped' else 1)
    assert len(launches) == (2 if case in ('tail', 'grouped') else 1)
    _kernel_check(case, actual, expected)
