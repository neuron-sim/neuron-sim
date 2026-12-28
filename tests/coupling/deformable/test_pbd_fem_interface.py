"""Full logical snapshots from real NKI launches and compiled trn2 programs."""

import inspect
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.deformable.pbd_fem_interface import static as declaration
from neuron_sim.coupling.deformable.pbd_fem_interface.reference import InterfaceStep, pbd_fem_interface
from neuron_sim.coupling.deformable.pbd_fem_interface.reference import pbd_fem_interface as reference
from neuron_sim.coupling.deformable.pbd_fem_interface.static import BINDING
from tests.support import compiled

CASES = [
    ('shared', 7, 4), ('single', 1, 1), ('pbd_fixed', 7, 2), ('fem_fixed', 1, 2),
    ('both_fixed', 7, 2), ('zero_rounds', 7, 0), ('warm', 7, 3), ('invalid', 7, 3),
    ('disabled', 1, 1), ('empty', 1, 1), ('order', 1, 1), ('continuous', 129, 3),
    ('point', 7, 2), ('triangle', 7, 3), ('translate', 7, 2), ('reset', 7, 1),
    ('hard', 7, 1), ('mixed', 7, 2), ('zero_weight', 7, 2), ('closed', 1, 1),
]


def case(dtype=np.float64, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    pbd = batch([[1, 2, 3], [5, -2, 3]])
    fem = batch([[0, 0, 0], [4, 0, 0], [0, 4, 0]])
    return dict(
        timestep=0.5, iterations=1,
        pbd_original=pbd - 1, pbd_predicted=pbd, pbd_inv_mass=batch([2, 1]),
        pbd_valid=np.ones((count, 2), bool), pbd_nodes=np.array([[0, 1]]), pbd_weights=batch([[0.25, 0.75]]),
        fem_original=fem + 2, fem_predicted=fem, fem_inv_mass=batch([1, 2, 4]),
        fem_valid=np.ones((count, 3), bool), fem_nodes=np.array([[0, 1, 2]]), fem_weights=batch([[0.5, 0.25, 0.25]]),
        compliance=batch([11 / 64]), interface_valid=np.ones((count, 1), bool),
    )


def test_binding():
    assert BINDING is declaration.BINDING
    assert declaration.STAGES == ()
    assert BINDING.segment == pbd_fem_interface.__name__
    assert BINDING.reads == tuple(inspect.signature(pbd_fem_interface).parameters)
    assert BINDING.writes == InterfaceStep._fields


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds', [1, 4])
def test_single_closed_form(dtype, rounds):
    data = case(dtype)
    data['iterations'] = rounds
    for field in data.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    result = pbd_fem_interface(**data)
    for field in result:
        assert field.dtype in (dtype, np.bool_)
    equal(result.pbd_inv_effective_mass, [[11 / 16]])
    equal(result.fem_inv_effective_mass, [[10 / 16]])
    equal(result.pbd_anchor[:, 0], [[[4, -1, 3]]])
    equal(result.fem_anchor[:, 0], [[[1, 1, 0]]])
    change = np.array([-1.5, 1, -1.5])
    equal(result.multiplier, change[None, None])
    equal(result.delta_multiplier[:, 0], result.multiplier)
    equal(result.delta_multiplier[:, 1:], 0)
    equal(result.multiplier_history[:, 0], 0)
    equal(result.residual[:, -1], -11 / 16 * result.multiplier)
    pbd_shift = np.outer([0.5, 0.75], change)
    fem_shift = -np.outer([0.5, 0.5, 1], change)
    equal(result.pbd_position, data['pbd_predicted'] + pbd_shift)
    equal(result.fem_position, data['fem_predicted'] + fem_shift)
    equal(result.pbd_velocity, 2 * (1 + pbd_shift[None]))
    equal(result.fem_velocity, 2 * (-2 + fem_shift[None]))
    equal(result.history_valid, True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_dense_system(dtype, count):
    data = case(dtype, count)
    rng = np.random.default_rng(69)
    for side in ('pbd', 'fem'):
        for name in ('original', 'predicted', 'inv_mass'):
            field = data[f'{side}_{name}']
            field[:] = rng.uniform(0.2, 1.2, field.shape)
    data.update(iterations=3, pbd_nodes=np.array([[0, 1], [1, 0]]), fem_nodes=np.array([[0, 1, 2], [2, 0, 1]]),
                pbd_weights=[[0.25, 0.75], [0.5, 0.5]], fem_weights=[[0.5, 0.25, 0.25], [0.75, 0.125, 0.125]],
                compliance=rng.uniform(0, 0.2, (count, 2)).astype(dtype), interface_valid=True,
                previous_multiplier=rng.uniform(-0.1, 0.1, (count, 2, 3)).astype(dtype),
                previous_valid=np.ones((count, 2), bool), previous_timestep=1., warm_start=True)
    result = pbd_fem_interface(**data)
    jacobian = np.array([[0.25, 0.75, -0.5, -0.25, -0.25], [0.5, 0.5, -0.125, -0.125, -0.75]])
    ratios = []

    def check(actual, expected):
        assert actual.dtype == dtype and actual.shape == expected.shape
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (abs(expected) + 1))
        ratios.append(ratio.max())
        assert np.all(ratio <= 1), ratio

    for env in range(count):
        def joined(name, row=env):
            return np.concatenate([data[f'{side}_{name}'][row] for side in ('pbd', 'fem')]).astype(float)

        inverse = np.diag(joined('inv_mass'))
        response = inverse @ jacobian.T
        check(result.pbd_inv_effective_mass[env], np.diag(jacobian[:, :2] @ response[:2]))
        check(result.fem_inv_effective_mass[env], np.diag(jacobian[:, 2:] @ response[2:]))
        alpha = 4 * data['compliance'][env, :, None].astype(float)
        diagonal = np.diag(jacobian @ response)[:, None] + alpha
        # Both ties touch all five nodes, so every node has two responsive ties: each round scales each tie's
        # change by 1/2, for the multiplier and the motion alike (the plain sum over-shoots a node with several
        # ties, which diverges on a mesh). The seed moves both ties at once and takes the same 1/2 of half the
        # dt²-rescaled multiplier (dt 1/2 after 1).
        multiplier = data['previous_multiplier'][env].astype(float) / 16
        position = joined('predicted') + response @ multiplier
        for index in range(4):
            check(result.pbd_anchor[env, index], jacobian[:, :2] @ position[:2])
            check(result.fem_anchor[env, index], -jacobian[:, 2:] @ position[2:])
            check(result.residual[env, index], jacobian @ position)
            check(result.multiplier_history[env, index], multiplier)
            if index < 3:
                change = -(jacobian @ position + alpha * multiplier) / diagonal / 2
                check(result.delta_multiplier[env, index], change)
                multiplier += change
                position += response @ change
        check(result.multiplier[env], multiplier)
        check(np.concatenate([result.pbd_position[env], result.fem_position[env]]), position)
        check(np.concatenate([result.pbd_velocity[env], result.fem_velocity[env]]), 2 * (position - joined('original')))
    equal(result.active, True)
    equal(result.responsive, True)
    equal(result.history_valid, True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_rigid_motion(dtype):
    data = case(dtype)
    data['pbd_original'][:] = [[-2, 4, 0], [2, 0, 0]]
    data['fem_original'] = data['fem_predicted'].copy()
    for side in ('pbd', 'fem'):
        original = data[f'{side}_original']
        data[f'{side}_predicted'][:] = original[..., [1, 0, 2]] * [-1, 1, 1] + [5, 7, -3]
    result = pbd_fem_interface(**data)
    equal(result.residual, 0)
    equal(result.multiplier_history, 0)
    for side in ('pbd', 'fem'):
        predicted = data[f'{side}_predicted']
        equal(getattr(result, f'{side}_position'), predicted)
        equal(getattr(result, f'{side}_velocity'), 2 * (predicted - data[f'{side}_original']))


@pytest.mark.parametrize('fixed', ['pbd', 'fem'])
def test_hard_tie_one_fixed_side(fixed):
    data = case()
    data['compliance'] = 0
    data[f'{fixed}_inv_mass'][:] = 0
    data['pbd_weights'] = [[1, 0]]
    data['fem_weights'] = [[0, 1, 0]]
    result = pbd_fem_interface(**data)
    equal(getattr(result, f'{fixed}_position'), data[f'{fixed}_original'])
    equal(getattr(result, f'{fixed}_velocity'), 0)
    equal(result.residual[:, 1], 0)
    equal(result.pbd_position[:, 0], result.fem_position[:, 1])
    equal(result.responsive, True)


@pytest.mark.parametrize('compliance', [0, 1])
def test_history_lifecycle(compliance):
    data = case(count=7)
    data.update(compliance=compliance, warm_start=np.array([True] * 6 + [False])[:, None],
                previous_valid=np.array([True] * 4 + [False, True, True])[:, None],
                previous_multiplier=np.ones((7, 1, 3)), previous_timestep=0.25)
    data['pbd_valid'][1, 0] = False
    data['pbd_predicted'][1, 0] = np.nan
    data['interface_valid'][2] = False
    data['fem_weights'][2] = np.nan
    for side in ('pbd', 'fem'):
        data[f'{side}_inv_mass'][3] = 0
    data['previous_multiplier'][5, 0, 1] = np.nan
    result = pbd_fem_interface(**data)
    equal(result.active[:, 0], [True, False, False, True, True, True, True])
    equal(result.responsive[:, 0], [True, False, False, False, True, True, True])
    equal(result.history_valid, result.responsive)
    equal(result.multiplier_history[0, 0], 2)          # half of 1 * (0.5 / 0.25)²
    equal(result.multiplier_history[1:, 0], 0)
    equal(result.multiplier_history[1:4], 0)
    equal(result.residual[1:3], 0)
    equal(result.residual[3, :, 0], [[0, -5, 0], [0, -5, 0]])
    equal(result.pbd_position[1, 0], 0)
    equal(result.pbd_velocity[1, 0], 0)
    for side in ('pbd', 'fem'):
        equal(getattr(result, f'{side}_position')[3], data[f'{side}_original'][3])
        equal(getattr(result, f'{side}_velocity')[3], 0)
    assert all(np.isfinite(field).all() for field in result)
    restored = case(count=7)
    restored.update(previous_multiplier=result.multiplier, previous_valid=result.history_valid,
                    previous_timestep=0.5, warm_start=True)
    following = pbd_fem_interface(**restored)
    equal(following.multiplier_history[:, 0], result.multiplier / 2)
    equal(following.multiplier_history[1:4, 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_slot_order(dtype):
    data = case(dtype)
    large = 2 / np.finfo(dtype).eps
    data.update(pbd_nodes=np.zeros((3, 1), int), pbd_weights=1, fem_nodes=np.tile([0, 1, 2], (3, 1)),
                fem_weights=np.eye(3), compliance=0, interface_valid=True)
    data['pbd_predicted'][:] = 0
    data['fem_inv_mass'][:] = 0
    data['fem_original'][0] = [[large, large, 0], [-large, 1, 0], [1, -large, 0]]
    result = pbd_fem_interface(**data)
    # The three ties share the PBD node and every FEM node, so each tie's change (the FEM node it is tied to, over
    # the PBD inverse mass 2) is scaled by 1/3 and the PBD node moves by their sum in slot order.
    terms = data['fem_original'][0] * np.reciprocal(dtype(3))
    equal(result.pbd_position[0, 0], (terms[0] + terms[1]) + terms[2])
    equal(result.fem_velocity, 0)


def test_reset_history_with_no_previous_step():
    data = case()
    data.update(warm_start=True, previous_valid=np.zeros((1, 1), bool), previous_timestep=0,
                previous_multiplier=np.full((1, 1, 3), np.nan))
    result = pbd_fem_interface(**data)
    equal(result.multiplier_history[:, 0], 0)
    equal(result.multiplier, [[[-1.5, 1, -1.5]]])


def test_zero_rounds():
    data = case()
    data.update(iterations=0, previous_multiplier=np.ones((1, 1, 3)), previous_valid=np.ones((1, 1), bool),
                previous_timestep=0.5, warm_start=True)
    result = pbd_fem_interface(**data)
    equal(result.multiplier_history, 0)
    equal(result.history_valid, False)
    equal(result.residual, [[[[3, -2, 3]]]])
    assert result.delta_multiplier.shape == (1, 0, 1, 3)
    equal(result.pbd_velocity, 2)
    equal(result.fem_velocity, -4)


@pytest.mark.parametrize('slots', [0, 2])
def test_empty_or_disabled_padding(slots):
    data = case()
    data.update(interface_valid=False, pbd_nodes=np.full((slots, 2), -1), fem_nodes=np.full((slots, 3), 99),
                compliance=np.nan, pbd_weights=np.nan, fem_weights=np.nan)
    result = pbd_fem_interface(**data)
    assert result.multiplier.shape == (1, slots, 3)
    equal(result.multiplier_history, 0)
    equal(result.pbd_position, data['pbd_predicted'])
    equal(result.fem_position, data['fem_predicted'])


@pytest.mark.parametrize(('key', 'value'), [
    ('timestep', 0), ('timestep', np.inf), ('iterations', -1), ('iterations', True),
    ('pbd_nodes', np.array([[0, 0]])), ('fem_nodes', np.array([[0, 1, -1]])),
    ('fem_weights', [[-1, 1, 1]]), ('pbd_weights', [[0.2, 0.7]]), ('compliance', -1),
    ('pbd_inv_mass', np.array([[1., np.inf]])), ('interface_valid', 1),
])
def test_reject_invalid_inputs(key, value):
    data = case()
    data[key] = value
    with pytest.raises((ValueError, TypeError)):
        pbd_fem_interface(**data)


def _scene(case, count, rounds):
    rng = np.random.default_rng(169 + count)

    def vectors(size):
        return rng.uniform(-1, 1, (count, size, 3)).astype(np.float32)

    data = dict(timestep=0.5, iterations=rounds, pbd_nodes=np.array([[0, 1], [1, 2], [2, 0]]),
                fem_nodes=np.array([[0, 1, 2], [2, 3, 1], [3, 1, 0]]),
                pbd_weights=np.broadcast_to([[.75, .25], [.5, .5], [.25, .75]], (count, 3, 2)).copy(),
                fem_weights=np.broadcast_to([[.25, .5, .25], [.5, .125, .375], [0, .75, .25]], (count, 3, 3)).copy(),
                compliance=np.broadcast_to([0., .125, .25], (count, 3)).copy(),
                interface_valid=np.ones((count, 3), bool))
    for side, size in (('pbd', 3), ('fem', 4)):
        data[side + '_original'] = vectors(size)
        data[side + '_predicted'] = vectors(size)
        mass = rng.uniform(.25, 2, (count, size)).astype(np.float32)
        mass[::3, -1] = 0
        if case in (side + '_fixed', 'both_fixed'):
            mass.fill(0)
            data[side + '_original'][0, 0, 0] = -0.
        data[side + '_inv_mass'] = mass
        data[side + '_valid'] = np.ones_like(mass, bool)
    if case in ('warm', 'continuous', 'zero_rounds', 'invalid', 'both_fixed'):
        data.update(warm_start=np.ones((count, 3), bool), previous_valid=np.ones((count, 3), bool),
                    previous_timestep=.25, previous_multiplier=vectors(3) / 16)
        data['warm_start'][::3, 0] = False
        data['previous_valid'][::2, 1] = False
        data['previous_multiplier'][1::4, 2, 2] = np.nan
        data['previous_multiplier'][2::4, 0, 1] = -np.inf
    if case in ('invalid', 'continuous'):
        data['interface_valid'][::2, 1] = False
        data['compliance'][::2, 1] = np.nan
        data['pbd_weights'][::2, 1] = np.nan
        data['pbd_weights'][1::2, 2] = [.4, .6]
        for index, side in enumerate(('pbd', 'fem')):
            data[side + '_valid'][index::5, 0] = False
            for suffix in ('_original', '_predicted', '_inv_mass'):
                data[side + suffix][index::5, 0] = np.nan
    if case in ('disabled', 'empty', 'single', 'closed'):
        slots = {'disabled': 2, 'empty': 0, 'single': 1, 'closed': 1}[case]
        for side in ('pbd', 'fem'):
            data[side + '_nodes'] = data[side + '_nodes'][:slots]
            data[side + '_weights'] = data[side + '_weights'][0, :slots]
            if case in ('disabled', 'empty'):
                data[side + '_nodes'].fill(-1)
                data[side + '_weights'].fill(np.nan)
        data.update(interface_valid=case in ('single', 'closed'), compliance=.04 if case == 'single' else np.nan)
    if case == 'closed':
        data.update(pbd_weights=[1, 0], fem_weights=[1, 0, 0], compliance=.25)
        data['pbd_inv_mass'][0, 0] = 2
        data['fem_inv_mass'][0, 0] = 1
        data['pbd_predicted'][0, 0] = [4, -8, 2]
        data['fem_predicted'][0, 0] = 0
    if case == 'point':
        data.update(pbd_nodes=np.arange(3)[:, None], pbd_weights=1.)
    if case == 'triangle':
        data.update(pbd_nodes=np.array([[1, 0, 2], [2, 1, 0], [0, 2, 1]]), pbd_weights=[.2, .3, .5])
    if case == 'translate':
        for side in ('pbd', 'fem'):
            data[side + '_inv_mass'].fill(1)
            data[side + '_original'].fill(0)
            data[side + '_predicted'][:] = [1, -2, 3]
    if case == 'reset':
        data.update(warm_start=True, previous_valid=np.zeros((count, 3), bool), previous_timestep=0.,
                    previous_multiplier=np.full((count, 3, 3), np.nan))
    if case == 'hard':
        data.update(timestep=.3, compliance=0.)
    if case == 'mixed':
        data['pbd_inv_mass'][::2, :2] = 0
        data['fem_inv_mass'][::2, :3] = 0
        data['interface_valid'][1::2, 2] = False
    if case == 'zero_weight':
        data.update(pbd_weights=[1., 0.], fem_weights=[0., 1., 0.])
        data['fem_valid'][::2, 0] = False
    if case == 'order':
        large = 2.**24
        data.update(pbd_nodes=np.array([[0, 1], [1, 0], [0, 2]]), pbd_weights=[[1, 0], [0, 1], [1, 0]],
                    fem_nodes=np.tile([0, 1, 2], (3, 1)), fem_weights=np.eye(3), compliance=0.)
        data['pbd_inv_mass'].fill(1)
        data['pbd_predicted'].fill(0)
        data['fem_inv_mass'].fill(0)
        data['fem_original'][0, :3] = [[large, large, 0], [-large, 1, 0], [1, -large, 0]]
    return data


def _check(actual, expected, data):
    assert actual._fields == expected._fields == BINDING.writes
    worst = (0., '', ())
    for name, got, ref in zip(BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype == np.bool_:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        assert ref.dtype == np.float32
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(got), predicate(ref), err_msg=name)
        if name.endswith(('_position', '_velocity')):
            side = name.split('_')[0]
            exact = ~data[side + '_valid'] | (data[side + '_inv_mass'] == 0)
            exact |= ~expected.responsive.any(axis=1, keepdims=True)
        else:
            exact = ~expected.responsive
            if ref.ndim == 4:
                exact = np.broadcast_to(exact[:, None], ref.shape[:-1])
        np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32), err_msg=name)
        target = ref.astype(np.float64)
        finite = np.isfinite(target)
        ratio = np.zeros_like(target)
        ratio[finite] = abs(got[finite] - target[finite]) / (16 * np.finfo(np.float32).eps * (1 + abs(target[finite])))
        if ratio.max(initial=0) > worst[0]:
            worst = float(ratio.max()), name, tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert worst[0] <= 1, worst


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,rounds', CASES)
def test_projection(level, case, count, rounds, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.pbd_fem_interface import kernel as device
    from neuron_sim.runtime import conv as _conv

    assert device.BINDING is BINDING
    assert tuple(inspect.signature(device.pbd_fem_interface).parameters) == BINDING.reads
    data = _scene(case, count, rounds)
    kernel = device.build(device.pack(**data))
    assert isinstance(kernel, _conv.Kernel) and 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
    simulate = kernel.simulate_batch
    launches = 0
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()

    def launch(*args):
        nonlocal launches
        launches += 1
        if level == 'nki':
            output = simulate(*args)
        else:
            folder = tmp_path / str(launches)
            folder.mkdir()
            neff, output = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
            counts = compiler['instruction_counts'](folder)
            assert Path(neff).stat().st_size and counts['TENSOR_TENSOR'] > 0
        for name, value in zip(kernel.output_names, output, strict=True):
            if name in ('active', 'responsive', 'history_valid'):
                assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
        return output

    monkeypatch.setattr(kernel, 'simulate_batch', launch)
    expected = reference(**data)
    actual = kernel.simulate(device.pack(**data))
    _check(actual, expected, data)
    if case == 'order':
        # The three ties share PBD node 0 and every FEM node, so each tie's change (the FEM node it is tied to) is
        # scaled by 1/3 and PBD node 0 moves by their sum in slot order.
        terms = data['fem_original'][0, :3] * np.reciprocal(np.float32(3))
        np.testing.assert_array_equal(actual.pbd_position[0, 0], (terms[0] + terms[1]) + terms[2])
    if case == 'closed':
        np.testing.assert_array_equal(actual.multiplier[0, 0], [-1, 2, -.5])
        np.testing.assert_array_equal(actual.pbd_position[0, 0], [2, -4, 1])
        np.testing.assert_array_equal(actual.fem_position[0, 0], [1, -2, .5])
    if case == 'continuous':
        def following(result):
            frame = _scene('shared', count, rounds)
            frame.update(previous_multiplier=result.multiplier, previous_valid=result.history_valid,
                         previous_timestep=data['timestep'], warm_start=True, timestep=.375)
            for side in ('pbd', 'fem'):
                frame[side + '_original'] = getattr(result, side + '_position')
            return frame

        next_data = following(actual)
        next_actual = kernel.simulate(device.pack(**next_data))
        _check(next_actual, reference(**following(expected)), next_data)
        np.testing.assert_array_equal(next_actual.multiplier_history[:, 0][~actual.history_valid], 0)
    assert launches == (count + 127) // 128 * (1 + int(case == 'continuous'))


@pytest.mark.simulator
def test_nki_public_entry():
    from neuron_sim.coupling.deformable.pbd_fem_interface import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data = _scene('warm', 7, 3)
    with _testing.simulator_only():
        actual = device.pbd_fem_interface(**data)
    _check(actual, reference(**data), data)
