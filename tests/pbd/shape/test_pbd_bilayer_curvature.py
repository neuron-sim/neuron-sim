"""Strip solutions and an independent radial-coordinate hinge replay, then every bilayer output of the kernel.

The kernel cases compare every bilayer output at both NKI execution levels.
"""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_bilayer_curvature.reference import pbd_bilayer_curvature
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _strip(dtype, count=1, shared=False):
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [-1, 0, 0]]
    position = np.tile(np.array(vertices, dtype), (count, 1, 1))
    hinges = np.array([[0, 1, 2, 3], [0, 2, 4, 1]])[:2 if shared else 1]
    shape = count, len(hinges)
    return dict(timestep=.5, position=position, predicted_position=position.copy(),
                inv_mass=np.ones(position.shape[:2], dtype),
                temperature=np.tile(np.array([20, 28], dtype), (*shape, 1)),
                reference_temperature=np.full((*shape, 2), 20, dtype), expansion=np.full((*shape, 2), 1 / 64, dtype),
                thickness=np.full(shape, .5, dtype), dual_length=np.full(shape, .75, dtype),
                rest_angle=np.zeros(shape, dtype), compliance=np.full(shape, .5, dtype), hinges=hinges,
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones(shape, bool), iterations=1)


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('difference', [-8, 0, 8])
@pytest.mark.parametrize('support', ['free', 'clamped', 'fixed'])
def test_uniform_strip(dtype, difference, support):
    data = _strip(dtype)
    data['temperature'][0, 0] = [36, 36 + difference]
    if support == 'fixed':
        data['inv_mass'][:] = 0
    elif support == 'clamped':
        data['inv_mass'][0, :2] = 0
    result = pbd_bilayer_curvature(**data)
    curvature = difference / 32
    angle = curvature * .75
    change = angle / {'free': 8, 'clamped': 4, 'fixed': 2}[support]
    impulse = np.zeros_like(data['position'])
    impulse[0, :, 2] = np.array([2, 0, -1, -1, 0]) * change
    offset = impulse * data['inv_mass'][..., None]
    for actual, expected in [(result.curvature, curvature), (result.target_angle, angle),
                             (result.multiplier, change)]:
        np.testing.assert_array_equal(actual, [[expected]])
    np.testing.assert_array_equal(result.position, data['position'] + offset)
    np.testing.assert_array_equal(result.velocity, offset * 2)
    np.testing.assert_array_equal(result.reaction, (offset - impulse) * 4)


@pytest.mark.parametrize('dt', [.125, 1.])
def test_fixed_thermal_cycle(dtype, dt):
    data = _strip(dtype)
    data.update(timestep=dt, iterations=4)
    data['inv_mass'][:] = 0
    data['predicted_position'][:] = np.nan
    for heat in (8, 8, -8, 0):
        data['temperature'][0, 0, 1] = 20 + heat
        result = pbd_bilayer_curvature(**data)
        force = heat * 3 / 64
        reaction = np.zeros_like(data['position'])
        reaction[0, [0, 2, 3], 2] = [-2 * force, force, force]
        _exact(result.position, data['position'])
        _exact(result.velocity, np.zeros_like(data['position']))
        np.testing.assert_array_equal(result.reaction, reaction)
        np.testing.assert_array_equal(result.multiplier, [[force * dt**2]])
        data['rest_angle'] = result.rest_angle


@pytest.mark.parametrize('sign', [-1, 1])
def test_wrapped_rigid_hinge(dtype, sign):
    data = _strip(dtype)
    data['temperature'][:] = 30
    data['rest_angle'][:] = sign * 3.5
    data['compliance'][:] = 0
    data['inv_mass'][:] = [0, 0, 0, 1, 0]
    result = pbd_bilayer_curvature(**data)
    _exact(result.target_angle, data['rest_angle'])
    reference = sign * (3.5 - 2 * np.pi)
    ratio = abs(float(result.multiplier.item()) - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
    assert ratio <= 1
    assert result.position[0, 3, 2] == -result.multiplier.item()


def test_cycle_and_layer_swap(dtype):
    data = _strip(dtype)
    data['rest_angle'][:] = .125
    data['reference_temperature'][:] = [12, 16]
    data['expansion'][:] = [1 / 32, 1 / 64]
    data['iterations'] = 3
    for temperatures, swap, expected in [([16, 32], False, .3125), ([16, 32], False, .3125),
                                         ([16, 32], True, -.0625), ([12, 16], False, .125)]:
        data['temperature'][:] = temperatures
        inputs = data.copy()
        if swap:
            for key in ('temperature', 'reference_temperature', 'expansion'):
                inputs[key] = data[key][..., ::-1]
        result = pbd_bilayer_curvature(**inputs)
        _exact(result.rest_angle, np.array([[.125]], dtype))
        _exact(result.target_angle, np.array([[expected]], dtype))
        data.update(position=result.position, predicted_position=result.position, rest_angle=result.rest_angle)


def _radial_frame(points):
    origin, end, first, second = points
    axis = end - origin
    length = np.linalg.norm(axis)
    axis /= length
    along = (points[2:] - origin) @ axis
    radial = np.array([first, second]) - origin - along[:, None] * axis
    angle = np.arctan2(np.cross(radial[1], radial[0]) @ axis, -radial[0] @ radial[1])
    tips = np.cross(axis, radial) / np.sum(radial**2, axis=1)[:, None]
    tips[0] *= -1
    end_gradient = -(along @ tips) / length
    return angle, np.vstack((-tips.sum(axis=0) - end_gradient, end_gradient, tips))


def _replay(data):
    weights = data['inv_mass'].astype(float)
    original = data['position'].astype(float)
    points = np.where(weights[..., None] == 0, original, data['predicted_position'])
    cold, hot = np.moveaxis(data['temperature'].astype(float), -1, 0)
    curvature = (hot - cold) / (64 * data['thickness'].astype(float))
    target = data['rest_angle'] + data['dual_length'] * curvature
    force = np.zeros_like(target)
    reaction = np.zeros_like(points)
    dt = data['timestep']
    for _ in range(data['iterations']):
        snapshot = points.copy()
        # A hinge's change is scaled by the reciprocal of the largest solved-hinge count among its nodes, for the
        # multiplier, the reaction and the motion alike: the plain sum over-shoots a node with several hinges, which
        # diverges on a mesh, and scaling only the motion would soften a compliant hinge.
        moves = np.zeros_like(points)
        counts = np.zeros(points.shape[:-1])
        for env in range(len(points)):
            for nodes in data['hinges']:
                counts[env, nodes] += 1
            for slot, nodes in enumerate(data['hinges']):
                angle, gradient = _radial_frame(snapshot[env, nodes])
                residual = angle - target[env, slot]
                error = np.arctan2(np.sin(residual), np.cos(residual))
                stiffness = 1 / float(data['compliance'][env, slot])
                response = weights[env, nodes] @ np.sum(gradient**2, axis=1)
                delta = -(force[env, slot] + stiffness * error) / (1 + stiffness * response * dt**2)
                delta /= counts[env, nodes].max()
                force[env, slot] += delta
                for node, direction in zip(nodes, gradient, strict=True):
                    if weights[env, node]:
                        moves[env, node] += direction * (weights[env, node] * dt**2 * delta)
                    else:
                        reaction[env, node] -= direction * delta
        points += moves
    return curvature, target, points, (points - original) / dt, force * dt**2, reaction


@pytest.mark.parametrize(('count', 'rounds'), [(1, 0), (7, 1), (129, 4)])
def test_shared_face(dtype, count, rounds):
    data = _strip(dtype, count, shared=True)
    data['iterations'] = rounds
    data['inv_mass'][:] = [0, .5, 1, 2, 0]
    data['predicted_position'][:, :, 2] = [np.nan, .0625, -.125, .25, np.nan]
    data['predicted_position'][:, 2, 0] = .25
    data['thickness'][:] = [.5, .875]
    data['dual_length'][:] = [.625, 1.25]
    data['rest_angle'][:] = [.125, -.0625]
    data['compliance'][:] = [.375, .75]
    data['temperature'][:, 1, 1] = np.linspace(8, 32, count)
    saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = _replay(data)
    result = pbd_bilayer_curvature(**data)
    for key, value in saved.items():
        _exact(data[key], value)
    fixed = data['inv_mass'] == 0
    _exact(result.position[fixed], data['position'][fixed])
    _exact(result.velocity[fixed], np.zeros_like(data['position'][fixed]))
    _exact(result.reaction[~fixed], np.zeros_like(data['position'][~fixed]))
    for _name, actual, reference in zip(result._fields[1:], result[1:], expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
        assert np.all(ratio <= 1)


@pytest.mark.parametrize('mode', ['disabled', 'padding', 'collapsed', 'rigid_fixed', 'empty'])
def test_no_response(dtype, mode):
    data = _strip(dtype)
    data['iterations'] = 3
    data['predicted_position'][0, 0, 0] = -0.
    data['predicted_position'][0, 3, 2] = .25
    if mode == 'disabled':
        data['constraint_valid'][:] = False
    elif mode == 'padding':
        data['valid'][0, 2] = False
        data['predicted_position'][0, 2] = np.nan
    elif mode == 'collapsed':
        data['predicted_position'][0, 2] = [.5, 0, 0]
    elif mode == 'rigid_fixed':
        data['inv_mass'][:] = 0
        data['compliance'][:] = 0
    else:
        data['hinges'] = data['hinges'][:0]
        for key in ('temperature', 'expansion', 'reference_temperature', 'rest_angle', 'compliance',
                    'constraint_valid', 'dual_length', 'thickness'):
            data[key] = data[key][:, :0]
    if mode in ('disabled', 'padding'):
        data['thickness'][:] = np.nan
        data['rest_angle'][:] = .25
    result = pbd_bilayer_curvature(**data)
    if mode in ('disabled', 'padding'):
        _exact(result.target_angle, data['rest_angle'])
        _exact(result.curvature, np.zeros_like(data['rest_angle']))
    expected = np.where(data['valid'][..., None], data['predicted_position'], 0)
    if mode == 'rigid_fixed':
        expected = data['position']
    _exact(result.position, expected)
    _exact(result.multiplier, np.zeros_like(data['rest_angle']))
    _exact(result.reaction, np.zeros_like(expected))
    speed = (expected - data['position']) * 2
    speed[~data['valid']] = 0
    _exact(result.velocity, speed)


@pytest.mark.parametrize(('field', 'value'), [('thickness', 0), ('thickness', -1), ('dual_length', 0),
                                              ('temperature', np.nan), ('expansion', np.inf), ('compliance', -1)])
def test_invalid_active_material(dtype, field, value):
    data = _strip(dtype)
    data['iterations'] = 0
    data[field][:] = value
    with pytest.raises(ValueError):
        pbd_bilayer_curvature(**data)


CASES = ('heat', 'reverse', 'cycle', 'layers', 'shared', 'clamped', 'fixed', 'rigid', 'masked',
         'collapsed', 'zero', 'empty', 'isothermal', 'stiff', 'disabled', 'mixed')


def _case(name):
    count = 129 if name == 'shared' else 1 if name == 'heat' else 7
    data = _strip(np.float32, count, shared=name in ('shared', 'clamped', 'masked'))
    if name == 'isothermal':
        data['temperature'][:] = 37
        data['rest_angle'][:] = -.25
    elif name == 'stiff':
        data['compliance'][:] = 0
        data['timestep'] = .25
        data['inv_mass'][:, 0] = 0
    elif name == 'disabled':
        data['constraint_valid'][:] = False
        data['rest_angle'][:] = -.125
        data['expansion'][:] = np.nan
        data['predicted_position'][:, 2, 1] = .75
    elif name == 'mixed':
        data['inv_mass'][::2] = 0
        data['compliance'][::2] = 0
        data['temperature'][:, 0, 1] = np.linspace(12, 28, count)
    elif name == 'reverse':
        data['temperature'][:] = [34, 16]
        data['rest_angle'][:] = 2 * np.pi + .125
    elif name == 'layers':
        data['temperature'][:] = [17, 35]
        data['reference_temperature'][:] = [21, 24]
        data['expansion'][:] = [.013, .021]
        data['thickness'][:, 0] = np.linspace(.25, 1.25, count)
    elif name in ('shared', 'clamped'):
        data['iterations'] = 3 if name == 'shared' else 2
        data['inv_mass'][:] = [0, .5, 1, 2, 0]
        data['predicted_position'][:, :, 2] = [np.nan, .0625, -.125, .25, np.nan]
        data['predicted_position'][:, 2, 0] = .25
        data['predicted_position'][:, 1, 1] = np.linspace(-.125, .25, count)
        data['thickness'][:] = [.5, .875]
        data['dual_length'][:] = [.625, 1.25]
        data['rest_angle'][:] = [.125, -.0625]
        data['compliance'][:] = [.375, .75]
        data['temperature'][:, 1, 1] = np.linspace(8, 32, count)
    elif name in ('fixed', 'rigid'):
        data['inv_mass'][:] = 0
        data['predicted_position'][:] = np.nan
        data['position'][:, 0, 0] = -0.
        if name == 'rigid':
            data['compliance'][:] = 0
    elif name == 'masked':
        data['constraint_valid'][::2, 0] = False
        data['temperature'][::2, 0] = np.nan
        data['rest_angle'][::2, 0] = np.nan
        data['valid'][1::2, 4] = False
        data['inv_mass'][1::2, 4] = np.nan
        data['predicted_position'][1::2, 4] = np.nan
        data['thickness'][1::2, 1] = 0
    elif name == 'collapsed':
        data['predicted_position'][:, 2] = data['position'][:, 0]
    elif name == 'zero':
        data['iterations'] = 0
        data['predicted_position'][:, 2, 2] = .25
    elif name == 'empty':
        data['hinges'] = data['hinges'][:0]
        for field in ('temperature', 'reference_temperature', 'expansion', 'thickness', 'dual_length',
                      'rest_angle', 'compliance', 'constraint_valid'):
            data[field] = data[field][:, :0]
    return data


def _compare(data, actual, expected):
    dynamic = data['valid'] & (data['inv_mass'] > 0)
    fixed = data['valid'] & ~dynamic
    enabled = data['constraint_valid'] & data['valid'][:, data['hinges']].all(axis=-1)
    assert actual._fields == expected._fields
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        if name == 'rest_angle':
            assert got.tobytes() == want.tobytes(), name
        elif name in ('position', 'velocity', 'reaction'):
            exact = ~fixed if name == 'reaction' else ~dynamic
            exact |= ~expected.multiplier.any(axis=1)[:, None]
            assert got[exact].tobytes() == want[exact].tobytes(), name
        else:
            exact = want == 0 if name == 'multiplier' else ~enabled
            assert got[exact].tobytes() == want[exact].tobytes(), name
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        reference = want[finite].astype(float)
        error = abs(got[finite] - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
        assert np.all(ratio <= 1), (name, ratio.max())


def _check(name, launch=None):
    from neuron_sim.pbd.shape.pbd_bilayer_curvature import kernel
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    data = _case(name)
    programs = []

    def run(program, *args):
        if not programs:
            programs.append(program)
        built = programs[0]
        assert built.sbuf_peak <= CAPACITY
        return built.simulate_batch(*args) if launch is None else launch(built, *args)

    for difference in ((8, -8, 0) if name == 'cycle' else (None,)):
        if difference is not None:
            data['temperature'][:] = [30, 30 + difference]
            data['inv_mass'][:, :2] = 0
        expected = pbd_bilayer_curvature(**data)
        with simulator_only() if launch is None else nullcontext():
            actual = kernel.pbd_bilayer_curvature(**data, launch=run)
        _compare(data, actual, expected)
        if difference is not None:
            data.update(rest_angle=actual.rest_angle, position=actual.position, predicted_position=actual.position)


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    _check(name)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path, monkeypatch):
    from nki.compiler import driver
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = driver._compile_bir_to_neff

    def allocated(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compiler(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(driver, '_compile_bir_to_neff', allocated)
    compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(program, *args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
        return outputs

    _check(name, launch)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ('layers', 'stale', 'reaction'))
def test_nki_mutations(fault, monkeypatch):
    from neuron_sim.pbd.shape.pbd_bilayer_curvature import kernel

    simulate = kernel.conv.Kernel.simulate_batch
    commit = kernel._commit
    previous = None

    def wrong_inputs(program, *args):
        nonlocal previous
        inputs = dict(zip(program.reads, args, strict=True))
        if fault == 'layers':
            for field in ('temperature', 'reference_temperature', 'expansion'):
                inputs[field] = inputs[field][..., ::-1].copy()
        current = simulate(program, *inputs.values())
        if fault == 'stale' and previous is not None:
            return (*current[:2], previous, *current[3:])
        previous = current[2]
        return current

    def missing_reaction(cx, total, points, mass, fixed, reaction, dt_squared):
        commit(cx, total, points, mass, fixed, reaction, dt_squared)
        cx.issue('fill', reaction, reaction, 0.)

    if fault == 'reaction':
        monkeypatch.setattr(kernel, '_commit', missing_reaction)
    else:
        monkeypatch.setattr(kernel.conv.Kernel, 'simulate_batch', wrong_inputs)
    with pytest.raises(AssertionError, match={'layers': 'curvature', 'stale': 'target_angle',
                                             'reaction': 'reaction'}[fault]):
        _check('clamped' if fault == 'reaction' else 'cycle')
