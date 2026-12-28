"""Exercise the same bound step on the NKI and trn2 simulators.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.core.pbd_batch_state import reference as batch
from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.core.pbd_distance_step.reference import pbd_distance_step
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, edges, frame, mixed, scene


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def launch(kernel, *args):
        from nki import _config

        folder = tmp_path_factory.mktemp('pbd_entry')
        compiler = compiled.namespace()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, result = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                   simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return result

    def run(kernel, state):
        assert isinstance(kernel, _conv.Kernel) and kernel.reads == ports.BINDING.reads
        assert kernel.writes == ports.BINDING.writes and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        before = {name: value.copy() for name, value in state.data.items()}
        if request.param == 'nki':
            with _testing.simulator_only():
                output = kernel.simulate(state)
        else:
            output = kernel.run(state, launch)
        assert output.committed and not state.committed and output.plan == state.plan
        for name, value in state.data.items():
            np.testing.assert_array_equal(value, before[name])
            assert not np.shares_memory(value, output.data[name])
        return output

    return run


def _check(actual, expected):
    reference = expected.data
    fixed = ~reference['dynamic']
    worst = 0.
    for name, target in reference.items():
        value = actual.data[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype != np.float32 or name in ports.READ_ONLY + ('original_position', 'correction',
                                                                    'history_timestep', 'history_compliance'):
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all()
        scale = abs(target.astype(float))
        rounds = 1
        if name in ('position', 'velocity', 'predicted_position'):
            np.testing.assert_array_equal(value[fixed].view('u4'), target[fixed].view('u4'))
        if name == 'velocity' and expected.plan.substeps == 1:
            scale = (abs(reference['original_position'].astype(float)) + abs(reference['position'].astype(float)))
            scale /= reference['timestep'][:, None, None]
        if name.endswith('_residual'):
            rest = reference[name.replace('_residual', '_rest')][:, None, :].astype(float)
            scale = abs(target + rest) + abs(rest)
            rounds = np.arange(1, target.shape[1] + 1)[None, :, None]
        if name.endswith(('_multiplier', '_residual')):
            zero = target == 0
            if name.endswith('_residual'):
                # Masked rows report exactly zero; an active row's residual is a rounded length or angle that the
                # reference may round to zero where the kernel's last-ulp different positions give one ulp.
                family = name.removesuffix('_residual')
                nodes = expected.plan.endpoints(family)
                active = reference[family + '_valid'] & reference['valid'][:, nodes].all(axis=-1)
                zero &= ~active[:, None, :]
            np.testing.assert_array_equal(value[zero].view('u4'), target[zero].view('u4'))
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + scale)
        ratio = (abs(value.astype(float) - target) / bound).max(initial=0.)
        assert ratio <= 1, (name, ratio)
        worst = max(worst, float(ratio))


@pytest.mark.simulator
@pytest.mark.parametrize('count,schedule', [
    (1, ()), (7, ((),)), (7, ((ports.FAMILIES,),)), (7, ((('angle',), ('distance',), ('area',)),)),
    (7, ((('area', 'angle'), (), ('distance',)),)), (129, ((ports.FAMILIES,), (ports.FAMILIES,))),
])
def test_schedule(execute, count, schedule):
    from neuron_sim.pbd.core import pbd_step_entry

    plan = replace(MIXED, schedule=schedule)
    inputs = scene(count, np.float32)
    inputs['velocity'][:, 1, 2] = .25
    inputs['families']['distance'][3][1::3, 1] = False
    inputs['valid'][2::5, 2] = False
    inputs['acceleration'][-1, 3, 2] = 1.5
    state = ports.bind(plan, **inputs)
    actual = execute(pbd_step_entry.build(state), state)
    _check(actual, ports.commit(state, mixed(inputs, plan)))
    assert actual.data['predicted_position'][-1, 3, 2] == .375


@pytest.mark.simulator
def test_no_response(execute):
    from neuron_sim.pbd.core import pbd_step_entry

    inputs = scene(3, np.float32)
    inputs['inv_mass'][0] = 0
    inputs['position'][1, 2] = [3, 0, 0]
    inputs['families']['distance'][3][1] = False
    inputs['position'][2, 1] = 0
    inputs['families']['distance'][3][2, 1] = False
    plan = replace(MIXED, schedule=((ports.FAMILIES,),))
    state = ports.bind(plan, **inputs)
    actual = execute(pbd_step_entry.build(plan), state)
    _check(actual, ports.commit(state, mixed(inputs, plan)))
    np.testing.assert_array_equal(actual.data['position'].view('u4'), inputs['position'].view('u4'))


@pytest.mark.simulator
def test_zero_response_keeps_lambda(execute):
    from neuron_sim.pbd.core import pbd_step_entry

    inputs = scene(1, np.float32)
    _, rest, soft, enabled = inputs['families']['distance']
    rest[0, 0] = soft[0, 0] = 0
    enabled[0, 1] = False
    plan = replace(MIXED, schedule=((('distance',),), (('distance',),)))
    state = ports.bind(plan, **inputs)
    actual = execute(pbd_step_entry.build(plan), state)
    _check(actual, ports.commit(state, mixed(inputs, plan)))
    np.testing.assert_array_equal(actual.data['distance_multiplier'], [[-2, 0]])
    np.testing.assert_array_equal(actual.data['position'][0, 1], 0)


@pytest.mark.simulator
def test_two_steps_and_faults(execute):
    from neuron_sim.pbd.core import pbd_step_entry

    inputs = scene(7, np.float32)
    plan = replace(MIXED, schedule=((ports.FAMILIES,), (('distance', 'area'),)))
    kernel = pbd_step_entry.build(plan)
    state = ports.bind(plan, **inputs)
    first = execute(kernel, state)
    expected = ports.commit(state, mixed(inputs, plan))
    _check(first, expected)
    short = replace(plan, schedule=(plan.schedule[0], ()))
    wrong = execute(kernel, ports.bind(short, **inputs))
    with pytest.raises(AssertionError):
        _check(wrong, expected)
    swapped = replace(first, data=dict(first.data, distance_multiplier=first.data['distance_multiplier'][:, ::-1]))
    with pytest.raises(AssertionError):
        _check(swapped, expected)
    plan = replace(plan, schedule=((('angle',),), (('distance',),)))
    inputs['acceleration'][:, 1, 2] = 1
    inputs['families']['distance'][3][::2, 0] = False
    inputs['position'][0, 1, 0] = 4
    state = ports.bind(plan, **inputs, previous=first, reset=np.arange(7) == 0)
    np.testing.assert_array_equal(state.data['position'][1:], first.data['position'][1:])
    np.testing.assert_array_equal(state.data['velocity'][1:], first.data['velocity'][1:])
    second = execute(kernel, state)
    inputs.update(position=state.data['position'], velocity=state.data['velocity'])
    expected = ports.commit(state, mixed(inputs, plan))
    _check(second, expected)
    stale = replace(second, data=dict(second.data, predicted_position=first.data['predicted_position']))
    with pytest.raises(AssertionError):
        _check(stale, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['distance', 'compliant'])
def test_ordered_edges(execute, mode):
    from neuron_sim.pbd.core import pbd_step_entry

    plan = replace(FRAME, mode=mode, warm_start=False, substeps=2 if mode == 'compliant' else 1)
    inputs = edges(7, np.float32)
    _, rest, soft, enabled = inputs['families']['distance']
    enabled[1::2, 0] = False
    state = ports.bind(plan, **inputs)
    kwargs = {name: value for name, value in inputs.items() if name != 'families'}
    kwargs.update(rest_length=rest, constraint_valid=enabled, endpoints=plan.endpoints('distance'), iterations=2)
    if mode == 'distance':
        result = pbd_distance_step(**kwargs)
    else:
        result = pbd_compliant_step(**kwargs, compliance=soft, substeps=plan.substeps)
    _check(execute(pbd_step_entry.build(plan), state), ports.commit(state, result))


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['frame', 'batch'])
def test_history_commit(execute, mode):
    from neuron_sim.pbd.core import pbd_step_entry

    plan = replace(FRAME, mode=mode, warm_start=mode == 'frame')
    kernel = pbd_step_entry.build(plan)
    inputs = edges(7, np.float32)
    inputs['position'][:] = inputs['position'][0]
    ids, rest, soft, enabled = inputs['families']['distance']
    binding = batch.Binding(plan.node_id, inputs['position'][0], inputs['velocity'][0], inputs['inv_mass'][0],
                            ids, plan.distance, rest[0], soft[0])
    previous = None
    history = None
    for step in (.5, .25):
        inputs['timestep'] = step
        if previous is not None:
            enabled[1::2, 0] = False
            inputs['acceleration'][:, 1, 2] = 1
            if mode == 'frame':
                soft[:, 0] *= 2
        state = ports.bind(plan, **inputs, previous=previous)
        if mode == 'batch':
            old = batch.initialize(binding, 7) if previous is None else history
            result = batch.advance(old, step, inputs['acceleration'], 2, constraint_valid=enabled)
            history = result.state
        else:
            inputs.update(position=state.data['position'], velocity=state.data['velocity'])
            result = frame(inputs, plan, history)
            history = result.history
        expected = ports.commit(state, result)
        previous = execute(kernel, state)
        _check(previous, expected)
        history = history._replace(multiplier=previous.data['history_multiplier'])
        if mode == 'batch':
            history = history._replace(position=previous.data['position'], velocity=previous.data['velocity'])
    assert previous.data['initial_multiplier'][0, 0] != 0
    assert previous.data['claimed_slot'][1, 0] == -1
    assert not previous.data['history_valid'][1, 0]
    stale = replace(previous, data=dict(previous.data, history_multiplier=state.data['history_multiplier']))
    with pytest.raises(AssertionError):
        _check(stale, expected)


@pytest.mark.simulator
def test_rebound_slots(execute):
    from neuron_sim.pbd.core import pbd_step_entry

    inputs = edges(7, np.float32)
    previous = frame(inputs)
    old = ports.commit(ports.bind(FRAME, **inputs), previous)
    plan = replace(FRAME, distance=((3, 1), (1, 0)))
    inputs['families']['distance'] = tuple(value[..., ::-1].copy() for value in inputs['families']['distance'])
    state = ports.bind(plan, **inputs, previous=old)
    inputs.update(position=previous.position, velocity=previous.velocity)
    expected = ports.commit(state, frame(inputs, plan, previous.history))
    actual = execute(pbd_step_entry.build(plan), state)
    _check(actual, expected)
    np.testing.assert_array_equal(actual.data['claimed_slot'][0], [1, 0])
    np.testing.assert_array_equal(actual.data['history_slot'][0], [0, 1])
