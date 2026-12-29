"""Continuous cable step trajectories against the independent float32 cable implementations.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry
from neuron_sim.cable.core.cable_full_step import reference as cable_full_step
from neuron_sim.cable.core.cable_tension_limit import reference as cable_tension_limit
from neuron_sim.cable.supports.cable_winch import reference as cable_winch

MODEL = schema.Dimensions(1, 5)
KEY = 2**57 + 7
MATERIALS = {KEY: batch.Binding(0.125, 0.25, 1.5, 0.001, 20)}
DT = 0.75
ROUNDS = 3
POSE = np.array([[0, 0, 0], [0.75, 0.5, 0.25], [1.5, 0.875, 0.625],
                 [2, 1.5, 1], [2.75, 1.875, 1.25]], np.float32)


def initial(count):
    state = batch.empty(count, 1, 5, np.float32)
    state.cable_id[:] = KEY
    state.node_id[:] = [KEY, 41, 19, 99, KEY + 2**21]
    state.arc[:] = np.arange(5)
    state.position[:] = POSE
    state.position[..., 2] += np.arange(count)[:, None, None] / 512
    state.velocity[..., 2, 1] = 0.03125
    state.reference_length[:] = [0.75, 0.875, 0.75, 0.8125]
    state.mass[:] = [1, 2, 3, 4]
    state.momentum[:] = [0.5, 1, -0.25]
    state.plastic_stretch[:] = 0.015625
    state.internal_extension[:] = [0.03125, 0.0625, 0.015625, 0.125]
    state.temperature[:] = [23, 27, 25, 21]
    state.fixed[..., 0] = True
    state.fixed[1::7, :, -1] = True
    state.fixed[2::7, :, 1] = True
    state.node_id[3::7, :, 2] = -1
    state.reverse[3::7] = True
    state.arc[3::7] = [4, 3, 2, 1, 0]
    state.node_id[4::7, :, 1:] = -1
    state.node_id[5::7] = -1
    state.fixed[5::7] = False
    state.cable_id[5::7] = -1
    state.fixed[6::7] = False
    return schema.pack(MODEL, state, length=np.full_like(state.mass, 1.25))


def inputs(count, frame, previous):
    if previous is None:
        target = initial(count)
    else:
        state = batch.State(**schema.unpack(MODEL, previous))
        moving = previous['moving'].copy()
        state.fixed[::7, :, -1] = True
        state.position[::7, :, -1, 2] += 0.0625
        state.velocity[::7, :, -1, 2] = 0.125
        moving[::7, :, 1] = True
        moving[3::7, :, 1] = True
        state.velocity[3::7, :, 0, 0] = -0.125
        if frame == 1:
            state.arc[1::7] = [0, 0.5, 1.75, 3, 4]
            state.arc[6::7] = [0.25, 1, 2.5, 3, 4.5]
            state.node_id[2::7, :, 3] = -1
            state.position[1::7, :, 1:3] = -9
        target = schema.pack(MODEL, state, length=previous['length'], moving=moving)
    load = np.random.default_rng(902 + frame).uniform(-0.04, 0.04, target['position'].shape).astype(np.float32)
    load[..., 0, 0] += 0.1875
    controls = dict(inv_mass=0.75, external_force=load, rest_position=POSE, stiffness=0.125, damping=0.0625,
                    bending_stiffness=0.03125, speed=(-0.125, -0.625, 0.25)[frame], min_length=0.75, max_length=1.5)
    return target, controls


def reference(target, controls, previous):
    state = batch.State(**schema.unpack(MODEL, target))
    if previous is not None:
        old = batch.State(**schema.unpack(MODEL, previous))
        state = batch.restore(old._replace(fixed=np.zeros_like(old.fixed)), state)
    response = batch.run(MATERIALS, state, DT)
    result = schema.pack(MODEL, response.state, length=target['length'], moving=target['moving'])
    for index in np.ndindex(state.cable_id.shape):
        nodes = np.flatnonzero(state.node_id[index] >= 0)
        if not nodes.size:
            continue
        slots = nodes[:-1]
        edges = np.column_stack((nodes[:-1], nodes[1:]))
        pose, velocity = state.position[index][None], state.velocity[index][None]
        fixed = state.fixed[index]
        weights = np.where(fixed, 0, controls['inv_mass']).astype(np.float32)
        force = controls['external_force'][index] + response.node_force[index]
        axial = cable_full_step.run(pose, velocity, weights, edges, state.reference_length[index][slots],
                                    controls['stiffness'], controls['damping'], POSE, controls['bending_stiffness'],
                                    force, DT, node_valid=state.node_id[index] >= 0, fixed=fixed)
        step = cable_winch.run(pose, velocity, weights, edges, target['length'][index][slots], controls['speed'],
                               controls['min_length'], controls['max_length'], axial.node_force, DT, ROUNDS)
        limit = cable_tension_limit.run(pose, velocity, weights, edges, step.length, axial.node_force, DT, ROUNDS)
        geometry = cable_bending_geometry.run(pose, edges)
        result['actual_length'][index][slots] = geometry.edge_length[0]
        for name in ('length', 'actual_change', 'work', 'tension', 'no_response'):
            result[name][index][slots] = getattr(step, name)[0]
        for name in ('position', 'velocity', 'reaction'):
            result[name][index][nodes] = getattr(step, name)[0, nodes]
        result['predicted_position'][index][nodes] = limit.predicted_position[0, nodes]
        result['node_force'][index][nodes] = axial.node_force[0, nodes]
        for endpoint in np.flatnonzero(target['moving'][index]):
            node = nodes[0 if endpoint == state.reverse[index] else -1]
            result['velocity'][index][node] = velocity[0, node]
    return result


def check(got, expected, names, propagated=None):
    """``got`` within the cable kernel bound of ``expected``: 16 float32 eps of 1 + |value| (three rounds for tension
    and reaction), plus ``propagated[name]`` where given, the difference a step takes in from inputs that already
    differ (an absolute ``expected``-shaped array, see tests/cable/core/test_cable_resident_steps.py ``follow``).
    The fixed and empty nodes, and the masked rows, are compared bit for bit."""
    assert got.keys() == expected.keys() == schema.AXES.keys()
    for name in names:
        actual, want = got[name], expected[name]
        assert actual.dtype == want.dtype and actual.shape == want.shape
        if want.dtype != np.float32:
            equal(actual, want, err_msg=name)
            continue
        finite = np.isfinite(want)
        equal(np.isfinite(actual), finite)
        equal(actual[~finite], want[~finite])
        values = want[finite].astype(np.float64)
        error = np.abs(actual[finite] - values)
        rounds = ROUNDS if name in ('reaction', 'tension') else 1
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + np.abs(values))
        if propagated is not None and name in propagated:
            bound = bound + np.asarray(propagated[name], np.float64)[finite]
        ratio = error / bound
        assert np.all(ratio <= 1), (name, ratio.max(), ratio.argmax())
        if name in ('position', 'velocity', 'predicted_position'):
            mask = expected['fixed'] | (expected['node_id'] < 0)
        elif name in ('tension', 'work', 'length', 'actual_change'):
            mask = expected['no_response']
        elif name == 'reaction':
            mask = ~expected['fixed']
        else:
            continue
        equal(actual[mask].view(np.uint32), want[mask].view(np.uint32), err_msg=name)


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def launch(program, data):
        if request.param == 'nki':
            with _testing.simulator_only():
                return program.simulate(data)
        from nki import _config

        from tests.support import compiled
        from tests.support.chip_probe import resources

        chunks = []
        for args in program.batches(data):
            folder = tmp_path_factory.mktemp('cable')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                path, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            chunks.append(outputs)
        fields = {}
        for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            values = np.concatenate(parts).reshape(-1, *host.shape[1:])
            equal(values[data.nenv:], np.broadcast_to(values[0], values[data.nenv:].shape))
            fields[name] = values[:data.nenv]
        return data.replace(**fields)

    return launch


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(execute, request):
    from neuron_sim.cable.core import cable_step_entry as entry

    count = request.param
    program = entry.build(MODEL, iterations=ROUNDS)
    previous = None
    frames = []
    for frame in range(3):
        target, controls = inputs(count, frame, previous)
        expected = reference(target, controls, previous)
        data = entry.bind(MODEL, target, MATERIALS, DT, previous=previous, **controls)
        actual = entry.unpack(MODEL, target, execute(program, data))
        frames.append((actual, expected))
        previous = actual
    return frames


@pytest.mark.simulator
@pytest.mark.parametrize('names', [schema.BATCH, schema.READ_ONLY + ('moving',),
                                   ('length', 'actual_length', 'actual_change', 'work', 'no_response'),
                                   ('tension', 'node_force', 'reaction', 'predicted_position')])
def test_complete_exit(trajectory, names):
    for actual, expected in trajectory:
        check(actual, expected, names)


@pytest.mark.simulator
def test_committed_step(trajectory):
    first, second, third = (actual for actual, _ in trajectory)
    equal(first['tension'][0], 0)
    assert np.any(second['tension'][0] > 0)
    assert np.any(second['position'][0] != second['predicted_position'][0])
    equal(third['length'][0], second['length'][0] + third['actual_change'][0])
    assert np.any(third['internal_extension'][0] != second['internal_extension'][0])
    if len(first['arc']) > 1:
        assert second['no_response'][2, 0, 0]
        assert second['node_id'][2, 0, 3] == -1
        assert second['velocity'][3, 0, 0, 0] == -0.125
        equal(second['reaction'][5], 0)
        half = first['reference_length'][1, 0, 0] / 2
        assert abs(second['reference_length'][1, 0, 0] - half) <= 16 * np.finfo(np.float32).eps * (1 + half)
    if len(first['arc']) > 128:
        assert not np.array_equal(third['position'][0], third['position'][128])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['wrong_endpoint', 'double_support', 'stale_length'])
def test_injected_fault(execute, fault, monkeypatch):
    from neuron_sim.cable.core import cable_step_entry as entry

    target, controls = inputs(7, 1, initial(7))
    expected = reference(target, controls, None)
    emit = entry.cable_winch.emit

    def corrupt(cx, edges, iterations):
        emit(cx, edges, iterations)
        load = cx.fields['reaction']
        if fault == 'wrong_endpoint':
            cx.issue('copy', load.rows(0, 1), load.rows(4, 1))
        elif fault == 'double_support':
            cx.issue('add', load, load, load)
        else:
            cx.issue('copy', cx.fields['length'], cx.fields['initial_length'])

    monkeypatch.setattr(entry.cable_winch, 'emit', corrupt)
    data = entry.bind(MODEL, target, MATERIALS, DT, **controls)
    actual = entry.unpack(MODEL, target, execute(entry.build(MODEL), data))
    with pytest.raises(AssertionError, match='length|reaction'):
        check(actual, expected, ('length', 'reaction'))
