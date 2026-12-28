"""Analytic dry-friction cases and a scalar row-space replay.

Change runtime joint rows on a single build at each simulation level.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_joint_loss.reference import tgs_joint_loss
from neuron_sim.solver.tgs.tgs_joint_loss.reference import tgs_joint_loss as reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _scene(dtype, hinge=False, count=1, slots=1):
    bodies = (count, 3)
    joints = (count, slots)
    mass = np.zeros(bodies, dtype)
    mass[:, 1] = 1
    return dict(xpos=np.zeros((*bodies, 3), dtype), xquat=np.tile(np.array([1, 0, 0, 0], dtype), (*bodies, 1)),
                linear=np.zeros((*bodies, 3), dtype), angular=np.zeros((*bodies, 3), dtype), inv_mass=mass,
                inv_inertia=mass[..., None, None] * np.eye(3, dtype=dtype),
                body=np.tile(np.array([[0, 1], [1, 2], [2, 0]])[:slots], (count, 1, 1)),
                local_axis=np.tile(np.array([2, 0, 0], dtype), (*joints, 1)),
                local_anchor=np.zeros((*joints, 3), dtype),
                hinge=np.full(joints, hinge), valid=np.ones(joints, bool), frictionloss=np.ones(joints, dtype),
                timestep=1., substeps=4, iterations=3)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('hinge', [False, True])
@pytest.mark.parametrize('initial,force,changes', [
    (0, 1, [0, 0, 0, 0]), (2, 0, [0, 0, 0, 0]), (0.125, 1, [-0.125, 0, 0, 0]),
    (-0.625, 1, [0.25, 0.25, 0.125, 0]), (2, 1, [-0.25] * 4), (-1, 1, [0.25] * 4),
])
def test_fixed_end(dtype, hinge, initial, force, changes):
    data = _scene(dtype, hinge)
    data['frictionloss'][:] = force
    data['angular' if hinge else 'linear'][0, 1, 0] = initial
    result = tgs_joint_loss(**data)
    final = initial + np.cumsum(changes)
    before = np.r_[initial, final[:-1]]
    np.testing.assert_array_equal(result.response, 1)
    np.testing.assert_array_equal(result.speed[0, 0, :, 0], before)
    np.testing.assert_array_equal(result.delta[0, 0, :, 0], changes)
    np.testing.assert_array_equal(result.delta[..., 1:], 0)
    np.testing.assert_array_equal(result.impulse[0, 0], changes)
    np.testing.assert_array_equal(result.budget, force)
    np.testing.assert_array_equal(result.spent, sum(np.abs(changes)))
    np.testing.assert_array_equal(result.loss[0, 0], (before**2 - final**2) / 2)
    np.testing.assert_array_equal(result.dissipation, (initial**2 - final[-1]**2) / 2)
    moving, untouched = (result.angular, result.linear) if hinge else (result.linear, result.angular)
    np.testing.assert_array_equal(moving[0, 1, :, 0], final)
    np.testing.assert_array_equal(untouched, 0)
    if not hinge:
        np.testing.assert_array_equal(result.xpos[0, 1, :, 0], np.cumsum(final) / 4)
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        np.testing.assert_array_equal(getattr(result, name)[:, 0], np.repeat(data[name][:, :1], 4, axis=1))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('hinge', [False, True])
def test_shared_reversal(dtype, hinge):
    data = _scene(dtype, hinge, slots=2)
    data.update(substeps=2, iterations=1)
    data['frictionloss'][0] = [0.5, 2]
    data['angular' if hinge else 'linear'][0, :, 0] = [0, 0.5, -4]
    result = tgs_joint_loss(**data)
    np.testing.assert_array_equal(result.speed[0, ..., 0], [[0.5, -0.75], [-4.25, -3.5]])
    np.testing.assert_array_equal(result.impulse[0], [[-0.25, 0.25], [1, 1]])
    np.testing.assert_array_equal(result.spent, [[0.5, 2]])
    np.testing.assert_array_equal(result.dissipation, [[0.25, 6.75]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_sweep_release_not_double_charged(dtype):
    data = _scene(dtype, slots=2)
    data.update(substeps=1, iterations=3)
    data['frictionloss'][0] = [0.25, 1]
    data['linear'][0, :, 0] = [0, 0.125, -4]
    result = tgs_joint_loss(**data)
    np.testing.assert_array_equal(result.delta[0, :, 0], [[-0.125, 0.375, 0], [1, 0, 0]])
    np.testing.assert_array_equal(result.linear[0, :, 0, 0], [0, -0.625, -4])
    np.testing.assert_array_equal(result.spent, [[0.25, 1]])
    assert np.abs(result.delta).sum() > result.budget.sum()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_eccentric_slide(dtype):
    data = _scene(dtype)
    data.update(substeps=1, iterations=1)
    data['inv_mass'][0, 0] = 2
    data['inv_inertia'][0, 0] = np.eye(3)
    data['xpos'][0, 1, 1] = 1
    data['local_anchor'][0, 0, 1] = 1
    data['angular'][0, 0, 2] = 2
    result = tgs_joint_loss(**data)
    np.testing.assert_array_equal(result.speed, 4)
    np.testing.assert_array_equal(result.response, 8)
    np.testing.assert_array_equal(result.impulse, -0.5)
    np.testing.assert_array_equal(result.linear[0, :, 0, 0], [1, -0.5, 0])
    np.testing.assert_array_equal(result.angular[0, :, 0, 2], [1, 0.5, 0])
    np.testing.assert_array_equal(result.dissipation, 1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('slots', [0, 2])
def test_no_response_and_padding(dtype, slots):
    data = _scene(dtype, slots=slots)
    data['linear'][0, 1, 0] = 2
    data['inv_mass'][:] = 0
    data['inv_inertia'][:] = 0
    data['valid'][:, 1:] = False
    data['body'][:, 1:] = -99
    for name in ('local_axis', 'local_anchor', 'frictionloss'):
        data[name][:, 1:] = np.nan
    with np.errstate(all='raise'):
        result = tgs_joint_loss(**data)
    assert result.speed.shape == (1, slots, 4, 3)
    for field in (result.response, result.delta, result.impulse, result.spent, result.loss, result.dissipation):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.linear, np.repeat(data['linear'][:, :, None], 4, axis=2))
    np.testing.assert_array_equal(result.xpos[0, 1, :, 0], [0.5, 1, 1.5, 2])
    if slots:
        np.testing.assert_array_equal(result.speed[:, 0], 2)
        for field in (result.axis, result.speed, result.budget):
            np.testing.assert_array_equal(field[:, 1], 0)


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _replay(data, env):
    pos, quat, linear, angular, mass, inertia, axis, anchor, force = (
        data[key][env].astype(float) for key in ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia',
                                                'local_axis', 'local_anchor', 'frictionloss'))
    velocity = np.column_stack((linear, angular)).ravel()
    weight = np.zeros((velocity.size, velocity.size))
    for index, value in enumerate(mass):
        start = 6 * index
        weight[start:start+3, start:start+3] = value * np.eye(3)
        weight[start+3:start+6, start+3:start+6] = inertia[index]
    steps, sweeps = data['substeps'], data['iterations']
    duration = data['timestep'] / steps
    shape = (len(force), steps)
    axes = np.zeros((*shape, 3))
    response, impulse, loss = np.zeros((3, *shape))
    speed, delta = np.zeros((2, *shape, sweeps))
    history = []
    for step in range(steps):
        jacobian = np.zeros((len(force), velocity.size))
        for slot, (first, second) in enumerate(data['body'][env]):
            direction = _rotation(quat[first]) @ (axis[slot] / np.linalg.norm(axis[slot]))
            axes[slot, step] = direction
            point = pos[second] + _rotation(quat[second]) @ anchor[slot]
            for index, sign in ((first, -1), (second, 1)):
                start = 6 * index
                if data['hinge'][env, slot]:
                    jacobian[slot, start+3:start+6] = sign * direction
                else:
                    jacobian[slot, start:start+3] = sign * direction
                    for component, basis in enumerate(np.eye(3)):
                        tangent = np.cross(basis, point - pos[index])
                        jacobian[slot, start+3+component] = sign * (direction @ tangent)
        coupling = jacobian @ weight @ jacobian.T
        entry = jacobian @ velocity
        response[:, step] = coupling.diagonal()
        total = impulse[:, step]
        for sweep in range(sweeps):
            for slot, bound in enumerate(force * duration):
                slope = coupling[slot, slot]
                other = entry[slot] + sum(value * total[col] for col, value in enumerate(coupling[slot]) if col != slot)
                before = other + slope * total[slot]
                target = min(bound, max(-bound, -other / slope))
                after = other + slope * target
                speed[slot, step, sweep] = before
                delta[slot, step, sweep] = target - total[slot]
                loss[slot, step] += (before**2 - after**2) / (2 * slope)
                total[slot] = target
        velocity += weight @ jacobian.T @ total
        linear, angular = np.split(velocity.reshape(-1, 6), 2, axis=1)
        pos += duration * linear
        for index, spin in enumerate(angular):
            mujoco.mju_quatIntegrate(quat[index], _rotation(quat[index]).T @ spin, duration)
        history.append((pos.copy(), quat.copy(), linear.copy(), angular.copy()))
    states = [np.stack(values, axis=1) for values in zip(*history, strict=True)]
    return (*states, axes, response, speed, delta, impulse, loss, force * data['timestep'],
            np.abs(impulse).sum(axis=1), loss.sum(axis=1))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count,sweeps', [(1, 1), (129, 3)])
def test_dynamic_rows(dtype, count, sweeps):
    data = _scene(dtype, count=count, slots=3)
    data.update(iterations=sweeps, timestep=0.5)
    rng = np.random.default_rng(75)
    for key in ('xpos', 'linear', 'angular', 'local_axis', 'local_anchor'):
        data[key][:] = rng.uniform(-0.5, 0.5, data[key].shape)
    quat = rng.normal(size=data['xquat'].shape)
    data['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    data['hinge'][:] = [True, False, True]
    data['inv_mass'][:] = rng.uniform(0.25, 1, (count, 3))
    factor = rng.uniform(-0.4, 0.4, (count, 3, 3, 3))
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3) * 0.5
    data['frictionloss'][:] = rng.uniform(0.1, 1, (count, 3))
    references = [_replay(data, env) for env in range(count)]
    result = tgs_joint_loss(**data)
    ratios = {}
    for name, actual, values in zip(result._fields, result, zip(*references, strict=True), strict=True):
        expected = np.stack(values)
        assert actual.dtype == dtype and actual.shape == expected.shape
        ratio = np.abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        ratios[name] = ratio.max()
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    assert np.all(result.speed * result.delta <= 0)
    assert np.all(result.loss >= 0)
    assert np.all(result.spent <= result.budget)
    assert np.all(np.abs(result.impulse) <= result.budget[..., None] / data['substeps'])
    assert np.all(np.ptp(result.response, axis=2) > 0)
    if count == 129:
        data['angular'][64] *= -2
        altered = tgs_joint_loss(**data)
        keep = np.arange(count) != 64
        for original, changed in zip(result, altered, strict=True):
            np.testing.assert_array_equal(original[keep], changed[keep])
        assert not np.array_equal(result.impulse[64], altered.impulse[64])


def _inputs(count=1):
    data = _scene(np.float32, count=count, slots=2)
    data.update(substeps=2, iterations=2, accumulated=np.zeros((count, 2), np.float32))
    return data


def _batches(program, data):
    count = len(data['valid'])
    fields = SimpleNamespace(nenv=count, **data)
    fields.timestep = np.full(count, data['timestep'], np.float32)
    return program.batches(fields)


def _check(data, batches):
    from neuron_sim.solver.tgs.tgs_joint_loss import kernel as device

    expected = reference(**data)
    count = len(data['valid'])
    assert len(batches) == (count + 127) // 128
    results = []
    worst = (0., '', 0)
    for name, parts, target in zip(expected._fields, zip(*batches, strict=True), expected, strict=True):
        for part in parts:
            assert part.dtype == np.float32 and part.shape[:3] == (128, 1, target.shape[1])
        actual = np.concatenate(parts)[:count].reshape(target.shape)
        assert np.isfinite(actual).all(), name
        error = abs(actual.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, actual[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        if name in ('linear', 'angular'):
            fixed = (data['inv_mass'] == 0) & ~(data['inv_inertia'] != 0).any(axis=(-2, -1))
            np.testing.assert_array_equal(actual[fixed].view('u4'), target[fixed].view('u4'))
        if name in ('response', 'impulse', 'delta', 'loss'):
            inactive = expected.response == 0
            np.testing.assert_array_equal(actual[inactive].view('u4'), target[inactive].view('u4'))
        if name in ('budget', 'spent', 'dissipation'):
            inactive = (expected.response == 0).all(axis=2)
            np.testing.assert_array_equal(actual[inactive].view('u4'), target[inactive].view('u4'))
        results.append(actual)
    return device.JointLossTrace(*results)


def _compile(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    initial = _inputs()
    args, = _batches(program, initial)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    _check(initial, [outputs])
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={tables}']
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*ports):
        for name, value in zip(program.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiled', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_joint_loss import kernel as device

    program = device.build(nbody=3, nslot=2, substeps=2, iterations=2)
    assert program.writes == device.JointLossTrace._fields
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    launch = program.simulate_batch if request.param == 'nki' else _compile(program, tmp_path_factory.mktemp('loss'))

    def execute(data):
        return _check(data, [launch(*args) for args in _batches(program, data)])

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize('slots,started', [(0, False), (1, False), (1, True)])
def test_nki_array_wrapper(slots, started):
    from neuron_sim.solver.tgs.tgs_joint_loss import kernel as device

    data = _scene(np.float32, count=7, slots=slots)
    data.pop('local_anchor')
    data['linear'][:, 1, 0] = 2
    data['angular'][:, 1, 0] = .5
    if started:
        data['accumulated'] = np.linspace(-.25, .25, 7, dtype=np.float32)[:, None]
    result = device.tgs_joint_loss(**data, G=2)
    for actual, expected in zip(result, reference(**data), strict=True):
        assert actual.shape == expected.shape and actual.dtype == np.float32
        assert np.all(abs(actual - expected) <= 16 * np.finfo(np.float32).eps * (1 + abs(expected)))


def test_stick_and_slide(run):
    data = _inputs(7)
    data['valid'][:, 1] = False
    data['linear'][:, 1, 0] = [0, .125, -.125, 2, -2, .75, -.75]
    result = run(data)
    np.testing.assert_array_equal(result.impulse[3:5, 0], [[-.5, -.5], [.5, .5]])
    np.testing.assert_array_equal(result.spent[:1], 0)


def test_substep_budget_not_whole_step(run):
    data = _inputs()
    data['linear'][0, 1, 0] = 3
    data['frictionloss'][0] = [.75, 0]
    result = run(data)
    np.testing.assert_array_equal(result.impulse[0, 0], [-.375, -.375])
    assert abs(result.impulse[0, 0, 0]) != result.budget[0, 0]
    np.testing.assert_array_equal(result.delta[..., 1], 0)


def test_shared_reversal_and_release(run):
    data = _inputs()
    data['frictionloss'][0] = [.5, 2]
    data['linear'][0, :, 0] = [0, .5, -4]
    result = run(data)
    np.testing.assert_array_equal(result.speed[0, 1, 0, 0], -4.25)
    assert result.delta[0, 0, 0, 0] < 0 < result.delta[0, 0, 0, 1]
    assert result.spent[0, 0] < abs(result.delta[0, 0]).sum()


def test_opposite_substeps_do_not_refund_budget(run):
    data = _inputs()
    data['valid'][0, 1] = False
    data['angular'][0, 0, 2] = 2 * np.pi
    data['linear'][0, 1, 0] = 2
    result = run(data)
    np.testing.assert_array_equal(result.impulse[0, 0], [-.5, .5])
    assert result.spent[0, 0] == 1 and result.impulse.sum() == 0


def test_zero_response_and_poison_padding(run):
    data = _inputs(7)
    data['inv_mass'][:] = data['inv_inertia'][:] = 0
    data['linear'][:, 1, 0] = -2
    data['valid'][:, 1] = False
    data['body'][:, 1] = -99
    for name in ('frictionloss', 'local_axis', 'local_anchor'):
        data[name][:, 1] = np.nan
    result = run(data)
    for field in result[4:]:
        np.testing.assert_array_equal(field[:, 1], 0)
    np.testing.assert_array_equal(result.speed[:, 0], -2)
    np.testing.assert_array_equal(result.xpos[0, 1, :, 0], [-1, -2])


def test_eccentric_dynamic_axis(run):
    data = _inputs()
    data['inv_mass'][0, 0] = 2
    data['inv_inertia'][0, 0] = np.eye(3)
    data['xpos'][0, 1, 1] = 1
    data['local_anchor'][0, 0, 1] = 1
    data['angular'][0, 0, 2] = 2
    data['hinge'][0, 1] = True
    data['local_axis'][0, 1] = [0, 0, 3]
    result = run(data)
    assert result.axis[0, 0, 1, 1] > .1
    assert result.impulse[0, 0, 0] < 0 and result.impulse[0, 1, 0] > 0


def test_rebind_axis_force_and_mask(run):
    data = _inputs()
    data['hinge'][:] = True
    data['angular'][0, 1] = [3, -2, 0]
    data['valid'][0, 1] = False
    first = run(data)
    data['local_axis'][0, 0] = [0, 4, 0]
    second = run(data)
    data['angular'] *= -1
    data['valid'][0] = [False, True]
    last = run(data)
    assert first.impulse[0, 0, 0] < 0 < second.impulse[0, 0, 0]
    assert last.spent[0, 0] == 0 < last.spent[0, 1]


def test_mixed_tail(run):
    data = _inputs(129)
    rng = np.random.default_rng(175)
    data['timestep'] = .125
    for name in ('xpos', 'linear', 'angular', 'local_axis', 'local_anchor', 'xquat'):
        field = data[name]
        field[:] = rng.uniform(-.75, .75, field.shape)
    data['xquat'] /= np.linalg.norm(data['xquat'], axis=-1, keepdims=True)
    data['body'][::3] = [[2, 0], [0, 1]]
    data['inv_mass'][:] = rng.uniform(.25, 1.5, data['inv_mass'].shape)
    matrix = rng.uniform(-.5, .5, data['inv_inertia'].shape).astype(np.float32)
    data['inv_inertia'][:] = matrix @ matrix.swapaxes(-1, -2) + np.eye(3)
    data['hinge'][::2, 0] = data['hinge'][1::2, 1] = True
    data['valid'][::5, 1] = False
    data['frictionloss'][:] = rng.uniform(0, 3, data['valid'].shape)
    result = run(data)
    assert not np.array_equal(result.xquat[0], result.xquat[128])


def test_accumulated_start(run):
    """The first substep's accumulator starts from ``accumulated`` (impulses of earlier sweeps the velocities
    already hold): the clamp bounds it plus this call's changes, padding slots ignore it."""
    data = _inputs(7)
    data['valid'][:, 1] = False
    data['linear'][:, 1, 0] = [0, .125, -.125, 2, -2, .75, -.75]
    data['accumulated'][:, 0] = [.5, -.5, .25, -.375, .375, .5, -.5]
    data['accumulated'][:, 1] = np.nan
    result = run(data)
    zero = reference(**{**data, 'accumulated': None})
    assert not np.array_equal(result.impulse[:, 0, 0], zero.impulse[:, 0, 0])
    np.testing.assert_array_equal(result.impulse[:, 1], 0)
    assert np.all(np.abs(result.impulse) <= .5)
