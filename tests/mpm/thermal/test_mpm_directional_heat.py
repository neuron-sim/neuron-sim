"""Affine tetrahedron solutions and a dense assembled heat operator for the directional heat reference.

Dynamic inputs, compared with the reference on both execution paths.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_directional_heat import reference as numpy_ref
from neuron_sim.mpm.thermal.mpm_directional_heat.reference import run
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(grid_temperature=batch([5, 7, 2, 9, 4, -3]), mass=batch([2, 3]),
                specific_heat=batch([3, 1]), temperature=batch([8, 1]), valid=batch([True, True], bool),
                node_index=batch([[0, 1, 2, 3, 0], [1, 2, 3, 4, 1]], np.int32),
                weight=batch([[.125, .25, .25, .25, .125], [.25, .125, .25, .25, .125]]),
                weight_gradient=batch([[[-.5, -.5, -.5], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-.5, -.5, -.5]],
                                       [[0, -1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [-1, 0, -1]]]),
                neighbor_valid=np.ones((count, 2, 5), bool),
                deformation_gradient=batch([[[0, -1, 0], [2, 0, 0], [0, 0, 1]],
                                            [[1, .25, 0], [.25, 1, 0], [0, 0, 1]]]),
                reference_volume=batch([.5, .25]), reference_axes=np.eye(3, dtype=dtype),
                conductivity=batch([[2, 3, 4], [1, 0, 2]]), dt=dtype(.03125))


def _reference_check(actual, reference, dtype):
    assert actual.dtype == dtype
    assert actual.shape == reference.shape
    ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('mode', ['rotated', 'isotropic', 'insulator', 'oblique'])
def test_linear_field(dtype, mode):
    case = _reference_case(dtype)
    case['valid'][0, 1] = False
    tensor = np.diag([3, 2, 4])
    if mode == 'isotropic':
        case['conductivity'].fill(2)
        tensor = 2 * np.eye(3)
    elif mode == 'insulator':
        case['conductivity'].fill(0)
        tensor = np.zeros((3, 3))
    elif mode == 'oblique':
        case['reference_axes'] = np.array([[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]], dtype)
        cosine, sine = case['reference_axes'][0, :2].astype(float)
        tensor = np.array([[2*sine**2 + 3*cosine**2, sine*cosine, 0],
                           [sine*cosine, 3*sine**2 + 2*cosine**2, 0], [0, 0, 4]])
    result = run(**case)
    gradient = np.array([2, -3, 4])
    np.testing.assert_array_equal(result.temperature_gradient[0, 0], gradient)
    flux = -tensor @ gradient
    _reference_check(result.conductivity_tensor[0, 0], tensor, dtype)
    _reference_check(result.heat_flux[0, 0], flux, dtype)
    _reference_check(result.conduction_heat[0], np.r_[-flux.sum(), flux, 0, 0] / 32, dtype)
    if mode == 'insulator':
        np.testing.assert_array_equal(result.grid_temperature_new, case['grid_temperature'])
        np.testing.assert_array_equal(result.particle_temperature, case['temperature'])


def _dense(case, env):
    initial = case['grid_temperature'][env].astype(float)
    source = initial.copy()
    fixed = case['fixed'][env].copy()
    fixed[5] = False
    source[fixed] = case['fixed_temperature'][env, fixed]
    step = float(case['dt'][env])
    axes = np.array([[[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.eye(3)])
    tensors = np.array([np.diag([3, 2, 4]), np.diag([1, 0, 2])])
    volumes = [1, 15/64]
    gradient = np.array([[[-1, 1, 0, 0, 0, 0], [-1, 0, 1, 0, 0, 0], [-1, 0, 0, 1, 0, 0]],
                         [[0, -1, 0, 0, 1, 0], [0, -1, 1, 0, 0, 0], [0, -1, 0, 1, 0, 0]]], float)
    stiffness = sum(volume * operator.T @ tensor @ operator
                    for volume, operator, tensor in zip(volumes, gradient, tensors, strict=True))
    internal = -step * stiffness @ source
    slot_capacity = np.array([[.75, 1.5, 1.5, 1.5, .75], [.75, .375, .75, .75, .375]])
    incidence = np.eye(6)[case['node_index'][env]]
    capacity = slot_capacity.ravel() @ incidence.reshape(-1, 6)
    delta = np.divide(internal, capacity, out=np.zeros(6), where=capacity > 0)
    delta[fixed] = source[fixed] - initial[fixed]
    external = np.where(fixed, capacity * delta - internal, 0)
    slots = slot_capacity * (incidence @ delta)
    heat = slots.sum(axis=1)
    grad_temp = gradient @ source
    flux = np.array([-tensor @ grad for tensor, grad in zip(tensors, grad_temp, strict=True)])
    local = step * np.array([[-flux[0].sum()/2, *flux[0], -flux[0].sum()/2],
                             np.array([-flux[1, 1], flux[1, 1], flux[1, 2], flux[1, 0],
                                       -flux[1, 0]-flux[1, 2]]) * volumes[1]])
    return (axes, tensors, grad_temp, flux, capacity, local, internal, external, initial + delta,
            slots, heat, np.array([8, 1]) + heat / [6, 3])


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('thermostat', [False, True])
def test_dense_operator(dtype, count, thermostat):
    case = _reference_case(dtype, count)
    rng = np.random.default_rng(42)
    case['grid_temperature'] = rng.uniform(-2, 2, (count, 6)).astype(dtype)
    case['dt'] = rng.uniform(.001, .04, count).astype(dtype)
    case['fixed'] = np.zeros((count, 6), bool)
    case['fixed'][:, [1, 5]] = thermostat
    case['fixed_temperature'] = rng.uniform(-1, 1, (count, 6)).astype(dtype)
    original = {key: value.copy() for key, value in case.items()}
    expected = [_dense(case, env) for env in range(count)]
    result = run(**case)
    ratios = [_reference_check(actual, np.stack(reference), dtype)
              for actual, reference in zip(result, zip(*expected, strict=True), strict=True)]
    for key, value in original.items():
        np.testing.assert_array_equal(case[key], value)
    if thermostat:
        np.testing.assert_array_equal(result.grid_temperature_new[:, 1], case['fixed_temperature'][:, 1])
    else:
        np.testing.assert_array_equal(result.boundary_heat, 0)
    np.testing.assert_array_equal(result.grid_temperature_new[:, 5], case['grid_temperature'][:, 5])
    ratios.append(_reference_check(result.conduction_heat.sum(axis=1), np.zeros(count), dtype))
    ratios.append(_reference_check(result.particle_heat.sum(axis=1), np.array([row[7].sum() for row in expected]),
                                   dtype))


@pytest.mark.parametrize('inactive', ['empty', 'masked', 'flipped', 'zero_mass', 'zero_step', 'uniform'])
def test_no_change(dtype, inactive):
    case = _reference_case(dtype)
    if inactive == 'empty':
        case['grid_temperature'] = np.empty((1, 0), dtype)
        case['neighbor_valid'].fill(False)
    elif inactive == 'masked':
        case['valid'].fill(False)
        case['node_index'].fill(-1)
        case['weight_gradient'].fill(np.nan)
        case['conductivity'].fill(np.nan)
    elif inactive == 'flipped':
        case['deformation_gradient'] *= -1
    elif inactive == 'zero_mass':
        case['mass'].fill(0)
    elif inactive == 'zero_step':
        case['dt'] = 0
    else:
        case['grid_temperature'].fill(7)
        case['weight'][0, 0] = [.11, .19, .23, .17, .3]
        case['neighbor_valid'][0, 0, 2] = False
    result = run(**case)
    np.testing.assert_array_equal(result.grid_temperature_new, case['grid_temperature'])
    np.testing.assert_array_equal(result.particle_temperature, case['temperature'])
    for value in (result.slot_conduction, result.conduction_heat, result.boundary_heat,
                  result.slot_heat, result.particle_heat):
        np.testing.assert_array_equal(value, 0)
    if inactive == 'zero_step':
        np.testing.assert_array_equal(result.heat_flux[0, 0], [-6, 6, -16])
    else:
        np.testing.assert_array_equal(result.heat_flux, 0)


def test_truncated_support(dtype):
    case = _reference_case(dtype)
    case['valid'][0, 1] = False
    case['neighbor_valid'][0, 0, [2, 3]] = False
    case['node_index'][0, 0, [2, 3]] = -1
    result = run(**case)
    np.testing.assert_array_equal(result.grid_capacity, [[3, 3, 0, 0, 0, 0]])
    np.testing.assert_array_equal(result.temperature_gradient[0, 0], [4, 2, 2])
    np.testing.assert_array_equal(result.conduction_heat, [[36/32, -36/32, 0, 0, 0, 0]])


def test_environment_isolation(dtype):
    case = _reference_case(dtype, 129)
    case['grid_temperature'][128, 1] = -4
    case['conductivity'][127] = 0
    case['valid'][0] = False
    case['node_index'][0] = -1
    case['fixed'] = np.zeros((129, 6), bool)
    case['fixed'][64, 1] = True
    result = run(**case)
    for env in [0, 1, 63, 64, 65, 126, 127, 128]:
        single = {key: value[env:env+1] if value.shape[:1] == (129,) else value for key, value in case.items()}
        for batched, isolated in zip(result, run(**single), strict=True):
            np.testing.assert_array_equal(batched[env], isolated[0])
    np.testing.assert_array_equal(result.conduction_heat[127], 0)
    np.testing.assert_array_equal(result.heat_flux[128, 0], [27, 6, -16])
    np.testing.assert_array_equal(result.grid_temperature_new[64, 1], 7)
    np.testing.assert_array_equal(result.boundary_heat[64, 1], -result.conduction_heat[64, 1])


@pytest.mark.parametrize(('field', 'value', 'error'), [('conductivity', -1, ValueError),
                                                      ('reference_axes', 0, ValueError),
                                                      ('node_index', 6, IndexError)])
def test_invalid_inputs(dtype, field, value, error):
    case = _reference_case(dtype)
    case[field].fill(value)
    with pytest.raises(error):
        run(**case)


CASES = ('linear', 'swap', 'shear', 'truncated', 'disabled', 'insulator', 'uniform', 'fixed', 'clamp',
         'irregular', 'empty', 'mixed')
BOUND = 16 * np.finfo(np.float32).eps


def _kernel_case(mode):
    count = 129 if mode == 'mixed' else (1 if mode in ('linear', 'swap') else 7)

    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    case = dict(grid_temperature=batch([2, 3, 4, 5, 1, -7]), mass=batch([2, 1]), specific_heat=batch([2, 3]),
                temperature=batch([12, -1]), valid=batch([True, True], bool),
                node_index=batch([[0, 1, 2, 3, 0], [1, 2, 3, 4, 1]], np.int32),
                weight=batch([[1, 2, 2, 2, 1], [2, 1, 2, 2, 1]]),
                weight_gradient=batch([[[-4, -4, -4], [8, 0, 0], [0, 8, 0], [0, 0, 8], [-4, -4, -4]],
                                       [[0, -8, 0], [0, 8, 0], [0, 0, 8], [8, 0, 0], [-8, 0, -8]]]),
                neighbor_valid=np.ones((count, 2, 5), bool), reference_volume=batch([.5, .25]),
                deformation_gradient=batch([[[0, -1, 0], [2, 0, 0], [0, 0, 1]],
                                            [[1, .25, 0], [.25, 1, 0], [0, 0, 1]]]),
                reference_axes=np.eye(3, dtype=np.float32), conductivity=batch([[1, 3, 2], [2, 1, 0]]),
                dt=np.float32(1 / 32))
    if mode == 'swap':
        case['reference_axes'] = case['reference_axes'][[1, 0, 2]]
    if mode in ('shear', 'mixed'):
        case['reference_axes'] = batch([[[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]], np.eye(3)])
        case['deformation_gradient'][::2, 1] = [[1, .5, .125], [0, 1, .25], [0, 0, 1.5]]
        case['dt'] = (np.arange(count, dtype=np.float32) % 5) / 128
        case['mass'][::3, 0] = 1.5
        case['specific_heat'][1::3, 1] = 2
        case['reference_volume'][::4, 1] = .75
        case['temperature'][:, 0] += np.arange(count, dtype=np.float32) / 16
    if mode in ('truncated', 'mixed'):
        case['neighbor_valid'][1::3, 0, [0, 2]] = False
        case['node_index'][1::3, 0, [0, 2]] = -1
        case['weight_gradient'][1::3, 0, [0, 2]] = np.nan
        case['weight'][2::3, 0, 3] = -1
        case['neighbor_valid'][::5, 1] = False
        case['weight'][::5, 1] = np.nan
    if mode == 'disabled':
        case['valid'][0, 0] = False
        case['conductivity'][0, 0] = np.nan
        case['mass'][1, 0] = 0
        case['specific_heat'][2, 0] = -1
        case['deformation_gradient'][3, 0] *= -1
        case['deformation_gradient'][4, 0] = np.nan
        case['deformation_gradient'][5, 0] = 0
        case['valid'][6] = False
    if mode == 'insulator':
        case['conductivity'].fill(0)
    if mode == 'uniform':
        case['grid_temperature'].fill(11)
        case['weight'][:, 0, 1] = 1.33
    if mode == 'irregular':
        case['weight'][:, 0] = [1.1, 1.3, .7, 2.4, 1.2]
        case['weight_gradient'][::2, 0, 0] = [1.25, 3, -2.5]
        case['node_index'][1::2, 1, 2] = 2
        case['dt'] = np.linspace(0, .03, count, dtype=np.float32)
    if mode == 'empty':
        for name in ('node_index', 'weight', 'weight_gradient', 'neighbor_valid'):
            case[name] = case[name][:, :, :0]
    if mode in ('fixed', 'clamp', 'mixed'):
        case['fixed'] = batch([False, True, False, False, False, True], bool)
        case['fixed'][1::2, 1] = False
        if mode != 'clamp':
            case['fixed_temperature'] = batch([0, 3.5, 0, 0, 0, 90])
    if mode == 'mixed':
        case['node_index'][::7, 1, 2] = 0
        case['valid'][0] = False
        case['conductivity'][127] = 0
        case['grid_temperature'][128, 2] = -2
    return case


def _kernel_check(mode, case, actual, expected):
    assert actual._fields == expected._fields
    worst = 0.
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        assert np.isfinite(got).all(), name
        ratio = np.abs(got.astype(float) - ref) / (BOUND * (1 + np.abs(ref.astype(float))))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max(initial=0.))
    unchanged = expected.particle_heat == 0
    np.testing.assert_array_equal(actual.particle_temperature[unchanged].view('u4'),
                                  case['temperature'][unchanged].view('u4'))
    locked = (expected.grid_capacity == 0) | case.get('fixed', False) | (expected.conduction_heat == 0)
    np.testing.assert_array_equal(actual.grid_temperature_new[locked].view('u4'),
                                  expected.grid_temperature_new[locked].view('u4'))
    empty = (case['weight'] <= 0) | ~case['neighbor_valid'] | ~case['valid'][..., None]
    for slots in (actual.slot_heat, actual.slot_conduction):
        np.testing.assert_array_equal(slots[empty], 0.)
    if 'fixed' not in case:
        np.testing.assert_array_equal(actual.boundary_heat, 0.)
    for left, right in ((actual.conduction_heat, np.zeros_like(actual.boundary_heat)),
                        (actual.particle_heat, actual.boundary_heat)):
        balance = left.sum(axis=1, dtype=float) - right.sum(axis=1, dtype=float)
        scale = 1 + np.abs(expected.slot_conduction).sum(axis=(1, 2)) + np.abs(expected.boundary_heat).sum(axis=1)
        assert np.all(np.abs(balance) <= BOUND * scale)
    if mode in ('linear', 'swap'):
        flux = [-3, -2, -6] if mode == 'linear' else [-1, -6, -6]
        np.testing.assert_allclose(actual.heat_flux[0, 0], flux, atol=BOUND, rtol=BOUND)
    if mode in ('uniform', 'insulator'):
        np.testing.assert_array_equal(actual.slot_conduction, 0.)
        np.testing.assert_array_equal(actual.slot_heat, 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', CASES)
def test_nki(mode):
    from neuron_sim.mpm.thermal.mpm_directional_heat import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    case = _kernel_case(mode)
    expected = numpy_ref.run(**case)
    with simulator_only():
        actual = device.run(**case)
    _kernel_check(mode, case, actual, expected)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_directional_heat import kernel as device

    result = device.build(nnode=6, nparticle=2, nneighbor=5)
    assert 0 < result.sbuf_peak <= _conv.CAPACITY
    return result


@pytest.mark.compiled
@pytest.mark.parametrize('mode', CASES)
def test_trn2(mode, kernel, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_directional_heat import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    case = _kernel_case(mode)
    expected = numpy_ref.run(**case)
    data = device.prepare(**case)
    if mode == 'empty':
        kernel = device.build(nnode=6, nparticle=2, nneighbor=1)
    batches = []
    for number, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(number)
        folder.mkdir()
        with patch.object(compiled, '_compile_bir_to_neff', with_stats):
            path, result = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(path).stat().st_size > 0 and len(result) == len(expected)
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['DMA'] > 0
        for index, output in enumerate(result):
            np.testing.assert_array_equal(output, np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), strict=True)
        batches.append(result)
    assert len(batches) == (data.nenv + 127) // 128
    values = []
    for index, ref in enumerate(expected):
        physical = np.concatenate([batch[index] for batch in batches])
        if not ref.size:
            np.testing.assert_array_equal(physical, 0.)
            physical = physical[:, :, :, :0]
        physical = physical.reshape(len(batches) * 128, *ref.shape[1:])
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
        values.append(physical[:data.nenv])
    _kernel_check(mode, case, device.DirectionalHeat(*values), expected)


NON_FINITE = [('temperature', np.nan), ('temperature', np.inf), ('mass', np.inf), ('specific_heat', np.nan)]


def _poisoned(case, field, bad):
    """``(poisoned, dropped)``: particle 1 of environment 0 with ``field`` set to ``bad``, and the same particle
    made invalid instead. Node 4 is reached only by that particle."""
    poisoned = case | {field: case[field].copy()}
    poisoned[field][0, 1] = bad
    dropped = case | {'valid': case['valid'].copy()}
    dropped['valid'][0, 1] = False
    return poisoned, dropped


@pytest.mark.parametrize('field,bad', NON_FINITE)
def test_non_finite_particle_leaves_only_itself_out(dtype, field, bad):
    """As in mpm_heat_transfer, which makes this term's grid temperature: the particle adds no capacity and no
    conduction, keeps its temperature, and the others of its environment step as if it were not valid."""
    case = _reference_case(dtype, 2)
    poisoned, dropped = _poisoned(case, field, bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    for name, value in zip(result._fields, result, strict=True):
        np.testing.assert_array_equal(value[1], getattr(clean, name)[1], err_msg=name)
        if name == 'particle_temperature':
            np.testing.assert_array_equal(value[0, 0], left_out.particle_temperature[0, 0])
            np.testing.assert_array_equal(value[0, 1], poisoned['temperature'][0, 1])
        else:
            np.testing.assert_array_equal(value[0], getattr(left_out, name)[0], err_msg=name)
            assert np.isfinite(value).all(), name


@pytest.mark.simulator
@pytest.mark.parametrize('field,bad', NON_FINITE)
def test_nki_non_finite_particle_leaves_only_itself_out(field, bad):
    from neuron_sim.mpm.thermal.mpm_directional_heat import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    case = _kernel_case('shear')
    poisoned, dropped = _poisoned(case, field, bad)
    with simulator_only():
        result, left_out = device.run(**poisoned), device.run(**dropped)
    expected = numpy_ref.run(**poisoned)
    for name, value in zip(result._fields, result, strict=True):
        if name == 'particle_temperature':
            np.testing.assert_array_equal(value[0, 0].view('u4'), left_out.particle_temperature[0, 0].view('u4'))
            np.testing.assert_array_equal(value[0, 1].view('u4'), poisoned['temperature'][0, 1].view('u4'))
            np.testing.assert_array_equal(value[1:].view('u4'), left_out.particle_temperature[1:].view('u4'))
        else:
            np.testing.assert_array_equal(value.view('u4'), getattr(left_out, name).view('u4'), err_msg=name)
        reference = getattr(expected, name)
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(reference), err_msg=name)
        finite = np.isfinite(reference)
        ratio = np.abs(value[finite].astype(float) - reference[finite]) / (BOUND * (1 + np.abs(reference[finite])))
        assert np.all(ratio <= 1), name


def _subnormal_case():
    """Particle 1, of 2**-120 kg and conducting, reaches node 4 through a weight 2**-20 only: a subnormal node
    capacity (about 2**-141 J/K), next to the nodes it shares with particle 0."""
    case = _kernel_case('irregular')
    case['mass'][:, 1] = 2.**-120
    case['weight'][:, 1, 3] = 2.**-20
    return case


def test_reference_subnormal_node_capacity():
    """A node whose capacity is at or below the smallest normal float32 is empty (``mpm_grid_update.static.held``):
    its temperature stays, it passes no heat on, and it is left out of the conduction stencil of the conducting
    particle that reaches it, renormalised over its other slots, so conduction still conserves energy: the slot
    conduction of each particle and the node conduction sum to zero, and the particles receive what the nodes
    exchange. Before the stencil rule the empty node's conduction change was lost (the particles received the sum of
    the others', not zero); the kernel's reciprocal of that capacity had been inf, NaN in the node temperature and
    particle 1's heat (test_nki_subnormal_node_capacity, 2026-12-28)."""
    case = _subnormal_case()
    result = numpy_ref.run(**case)
    assert (0 < result.grid_capacity[:, 4]).all() and (result.grid_capacity[:, 4] <= np.finfo(np.float32).tiny).all()
    np.testing.assert_array_equal(result.grid_temperature_new[:, 4], case['grid_temperature'][:, 4])
    np.testing.assert_array_equal(result.slot_heat[:, 1, 3], 0)
    np.testing.assert_array_equal(result.slot_conduction[:, 1, 3], 0)
    np.testing.assert_array_equal(result.conduction_heat[:, 4], 0)
    assert np.abs(result.slot_conduction[1:, 1]).max(axis=-1).min() > 1e-3  # env 0 has dt 0
    assert result.particle_heat[:, 1].any()
    for field in result:
        assert np.isfinite(field).all()
    for total, terms in ((result.slot_conduction.sum(axis=-1, dtype=float), np.abs(result.slot_conduction).sum(-1)),
                         (result.conduction_heat.sum(axis=-1, dtype=float), np.abs(result.conduction_heat).sum(-1)),
                         (result.particle_heat.sum(axis=-1, dtype=float), np.abs(result.slot_heat).sum((-2, -1)))):
        assert (np.abs(total) <= BOUND * (1 + terms)).all()


@pytest.mark.simulator
def test_nki_subnormal_node_capacity():
    from neuron_sim.mpm.thermal.mpm_directional_heat import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    case = _subnormal_case()
    expected = numpy_ref.run(**case)
    with simulator_only():
        actual = device.run(**case)
    _kernel_check('subnormal', case, actual, expected)
