"""Exact host exchange against independent PBD reference steps.
"""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.core.pbd_batch_state import reference as batch
from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.core.pbd_distance_step.reference import pbd_distance_step
from neuron_sim.pbd.shape.pbd_frame_alignment.reference import pbd_frame_alignment
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history
from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import ScheduleFamily, pbd_mixed_schedule

GROUPS = ((('area', 'distance'), (), ('angle',)), (('distance',), ('angle', 'area')))
MIXED = ports.Plan((11, 12, 13, 14), ((0, 1), (1, 3)), ((0, 1, 2),), ((0, 1, 2),), GROUPS)
FRAME = ports.Plan(MIXED.node_id, MIXED.distance, mode='frame', iterations=2, warm_start=True)


def scene(count=1, dtype=np.float64):
    def rows(values):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    position = rows([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 3, 0]])
    position[:, 1, 0] += np.arange(count) / 512
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                inv_mass=rows([0, 1, .5, 1]), valid=np.ones((count, 4), bool), families={
                    'distance': (np.array([80, 90]), rows([1, 1.5]), rows([.25, 0]), np.ones((count, 2), bool)),
                    'angle': (np.array([80]), rows([.25]), rows([.125]), np.ones((count, 1), bool)),
                    'area': (np.array([80]), rows([.75]), rows([.25]), np.ones((count, 1), bool)),
                })


def edges(count=1, dtype=np.float64):
    inputs = scene(count, dtype)
    inputs['families'] = {'distance': inputs['families']['distance']}
    return inputs


def mixed(inputs, plan=MIXED):
    families = {name: ScheduleFamily(plan.endpoints(name), *values[1:])
                for name, values in inputs['families'].items()}
    nodes = {key: value for key, value in inputs.items() if key != 'families'}
    return pbd_mixed_schedule(**nodes, **families, schedule=plan.schedule)


def frame(inputs, plan=FRAME, history=None):
    ids, rest, soft, enabled = inputs['families']['distance']
    nodes = {key: value for key, value in inputs.items() if key != 'families'}
    return pbd_frame_history(**nodes, rest_length=rest, compliance=soft, endpoints=plan.endpoints('distance'),
                             constraint_valid=enabled, constraint_id=ids, iterations=plan.iterations,
                             warm_start=plan.warm_start, history=history)


def test_extension_ownership_and_axes():
    specs = {field.name: field for field in ports.FIELDS}
    assert len(specs) == len(ports.FIELDS) == len(ports.AXES)
    assert ports.BINDING.reads == ports.STATE + ports.READ_ONLY
    assert ports.BINDING.writes == ports.STATE + ports.SCRATCH
    assert set(ports.BINDING.reads) & set(ports.BINDING.writes) == set(ports.STATE)
    assert 'correction' in ports.SCRATCH and 'history_multiplier' in ports.STATE
    assert 'distance_multiplier' in ports.SCRATCH
    assert layout.tile_shape(specs['position'], MIXED, 1) == (128, 1, 4, 3)
    assert layout.tile_shape(specs['angle_residual'], MIXED, 1) == (128, 1, 2, 1)
    assert layout.field_shapes(specs['distance_valid'], FRAME)[0] == (2,)
    assert not any(spec.stage == 'pbd' for spec in layout.table(None).values())


def test_group_boundaries_survive_binding():
    inputs = scene()
    state = ports.bind(MIXED, **inputs)
    assert state.plan.schedule == GROUPS
    assert state.plan.distance == ((0, 1), (1, 3))
    result = mixed(inputs)
    reversed_groups = replace(MIXED, schedule=(GROUPS[0][::-1], GROUPS[1]))
    assert not np.array_equal(result.position, mixed(inputs, reversed_groups).position)
    ports.check_exchange(state, ports.commit(state, result), result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_continuous_exchange_129(dtype):
    inputs = scene(129, dtype)
    inputs['families']['distance'][3][1::3, 1] = False
    inputs['valid'][2::5, 2] = False
    inputs['acceleration'][-1, 1, 2] = 2
    previous = None
    reference = inputs.copy()
    for _ in range(3):
        state = ports.bind(MIXED, **inputs, previous=previous)
        for name in ports.FAMILIES:
            assert not state.data[name + '_multiplier'].any()
        result = mixed(reference)
        previous = ports.commit(state, result)
        data = previous.data
        assert_array_equal(data['original_position'], reference['position'])
        assert_array_equal(data['position'][:, 0], 0)
        assert_array_equal(data['velocity'][:, 0], 0)
        assert_array_equal(data['fixed'][:, 0], True)
        assert not data['history_valid'].any()
        for name in ('position', 'velocity', 'predicted_position'):
            assert_array_equal(data[name], getattr(result, name))
            assert not np.shares_memory(data[name], getattr(result, name))
        for name in ports.FAMILIES:
            assert_array_equal(data[name + '_multiplier'], result.multiplier[name])
            assert_array_equal(data[name + '_residual'], result.residual[name])
        reference.update(position=result.position, velocity=result.velocity)
    assert data['position'][-1, 1, 2] != 0


def test_rank_deficient_and_fixed_no_response():
    inputs = scene(2)
    inputs['inv_mass'][0] = 0
    inputs['position'][1, 2] = [3, 0, 0]
    inputs['families']['distance'][3][1] = False
    result = mixed(inputs)
    data = ports.commit(ports.bind(MIXED, **inputs), result).data
    assert_array_equal(data['position'], inputs['position'])
    assert_array_equal(data['area_residual'][:, :, 0], [[.25, .25], [-.75, -.75]])
    for name in ports.FAMILIES:
        assert_array_equal(data[name + '_multiplier'], 0)


def test_a_nan_node_keeps_the_fixed_anchor_and_its_row():
    """Mixed mode: a NaN node next to a fixed one commits; the anchor, the other nodes and rows are clean."""
    inputs, clean = scene(2), scene(2)
    inputs['position'][0, 1] = np.nan
    result = mixed(inputs)
    data = ports.commit(ports.bind(MIXED, **inputs), result).data
    assert_array_equal(data['position'][0, 0], inputs['position'][0, 0])
    assert_array_equal(data['velocity'][0, 0], 0)
    assert np.isnan(data['position'][0, 1]).all()
    # Every row of environment 0 touches node 1, so none is solved: nodes 2 and 3 stay where they were.
    assert_array_equal(data['position'][0, 2:], inputs['position'][0, 2:])
    assert_array_equal(data['velocity'][0, 2:], 0)
    expected = mixed(clean)
    for name in ('position', 'velocity', 'predicted_position'):
        assert_array_equal(data[name][1], getattr(expected, name)[1], err_msg=name)
    for name in ports.FAMILIES:
        assert np.isfinite(data[name + '_multiplier'][0]).all()
        assert_array_equal(data[name + '_multiplier'][1], expected.multiplier[name][1], err_msg=name)
        assert_array_equal(data[name + '_residual'][1], expected.residual[name][1], err_msg=name)


def test_a_fixed_node_bound_at_nan_did_not_move():
    """A fixed node whose position is NaN in one environment stays NaN; the commit of the batch is not refused."""
    inputs = scene(2)
    inputs['position'][0, 0] = np.nan
    data = ports.commit(ports.bind(MIXED, **inputs), mixed(inputs)).data
    assert np.isnan(data['position'][0, 0]).all()
    assert_array_equal(data['velocity'][:, 0], 0)
    assert_array_equal(data['position'][1], mixed(scene(2)).position[1])


def test_zero_response_keeps_only_the_current_step_multiplier():
    inputs = scene(dtype=np.float32)
    ids, rest, soft, enabled = inputs['families']['distance']
    rest[0, 0] = soft[0, 0] = 0
    enabled[0, 1] = False
    plan = replace(MIXED, schedule=((('distance',),), (('distance',),)))
    result = mixed(inputs, plan)
    output = ports.commit(ports.bind(plan, **inputs), result)
    assert_array_equal(output.data['position'][0, 1], 0)
    assert_array_equal(output.data['distance_multiplier'], [[-2, 0]])
    assert_array_equal(output.data['distance_residual'], 0)
    following = ports.bind(plan, **inputs, previous=output)
    assert_array_equal(following.data['distance_multiplier'], 0)
    assert_array_equal(following.data['history_multiplier'], 0)


def test_rank_one_alignment_to_mixed_nodes():
    inputs = scene(dtype=np.float32)
    inputs['inv_mass'][:] = [0, 0, .5, 0]
    nodes = {key: value for key, value in inputs.items() if key != 'families'}
    aligned = pbd_frame_alignment(**nodes, nodes=np.array([[0, 1, 2]]), weights=np.eye(3, dtype=np.float32)[None, None],
                                  target_frame=np.array([[[[0, 1, 0], [0, 0, 1]]]], np.float32),
                                  locked=np.ones((1, 1, 2), bool), constraint_valid=np.ones((1, 1), bool), iterations=1)
    assert aligned.correction[0, 0, 2, 2] != 0
    inputs.update(position=aligned.position, velocity=aligned.velocity)
    state = ports.bind(MIXED, **inputs)
    assert_array_equal(state.data['original_position'], aligned.position)
    assert_array_equal(state.data['velocity'], aligned.velocity)
    assert_array_equal(state.data['correction'], 0)
    output = ports.commit(state, mixed(inputs))
    assert_array_equal(output.data['position'][:, [0, 1, 3]], aligned.position[:, [0, 1, 3]])


@pytest.mark.parametrize('count', [0, 1, 7])
def test_empty_capacity(count):
    inputs = scene(count)
    plan = ports.Plan(MIXED.node_id, schedule=((), ((),)))
    for name, values in inputs['families'].items():
        inputs['families'][name] = tuple(value[..., :0] for value in values)
    data = ports.commit(ports.bind(plan, **inputs), mixed(inputs, plan)).data
    assert data['angle_residual'].shape == (count, 2, 0)
    assert_array_equal(data['position'], inputs['position'])


@pytest.mark.parametrize('mode', ['distance', 'compliant'])
def test_distance_and_substep_lifetime(mode):
    plan = replace(FRAME, mode=mode, warm_start=False, substeps=2 if mode == 'compliant' else 1)
    inputs = edges()
    ids, rest, soft, enabled = inputs['families']['distance']
    enabled[:, 1] = False
    kwargs = {key: value for key, value in inputs.items() if key != 'families'}
    kwargs.update(endpoints=np.array(FRAME.distance), rest_length=rest, constraint_valid=enabled, iterations=2)
    if mode == 'distance':
        result = pbd_distance_step(**kwargs)
    else:
        result = pbd_compliant_step(**kwargs, compliance=soft, substeps=2)
    output = ports.commit(ports.bind(plan, **inputs), result)
    if mode == 'compliant':
        assert_array_equal(output.data['distance_multiplier'], result.multiplier)
        assert result.multiplier[0, 0] != 0
    else:
        assert output.data['position'][0, 1, 0] == 1
    following = ports.bind(plan, **inputs, previous=output)
    assert not following.data['history_valid'].any()
    assert not following.data['distance_multiplier'].any()


def test_frame_reorder_soft_conversion_and_disabled_gap():
    inputs = edges(2, np.float32)
    first = frame(inputs)
    old = ports.commit(ports.bind(FRAME, **inputs), first)
    plan = replace(FRAME, distance=((3, 1), (1, 0)))
    inputs['timestep'] = .25
    values = tuple(value[..., ::-1].copy() for value in inputs['families']['distance'])
    inputs['families']['distance'] = values
    values[2][:, 1] *= 2
    values[3][1, 0] = False
    state = ports.bind(plan, **inputs, previous=old)
    inputs.update(position=first.position, velocity=first.velocity)
    second = frame(inputs, plan, first.history)
    output = ports.commit(state, second)
    assert_array_equal(output.data['claimed_slot'], [[1, 0], [-1, 0]])
    # Half the force-preserving seed (/ 8 soft, / 4 rigid), over the claimed rows at node 1: two in the first
    # environment, one in the second (see pbd_frame_history).
    assert_array_equal(output.data['initial_multiplier'][:, 1], first.history.multiplier[:, 0] / [32, 16])
    assert output.data['initial_multiplier'][0, 0] == first.history.multiplier[0, 1] / 16
    values[3][:] = True
    inputs.update(position=second.position, velocity=second.velocity)
    third = frame(inputs, plan, second.history)
    resumed = ports.commit(ports.bind(plan, **inputs, previous=output), third)
    assert resumed.data['claimed_slot'][1, 0] == -1
    assert resumed.data['initial_multiplier'][1, 0] == 0


def test_history_claim_and_snapshot_validation():
    inputs = edges()
    initial = ports.bind(FRAME, **inputs)
    first = frame(inputs)
    with pytest.raises(ValueError, match='committed'):
        ports.bind(FRAME, **inputs, previous=initial)
    previous = ports.commit(initial, first)
    state = ports.bind(FRAME, **inputs, previous=previous)
    inputs.update(position=first.position, velocity=first.velocity)
    result = frame(inputs, history=first.history)
    with pytest.raises(ValueError, match='claim'):
        ports.commit(state, result._replace(claimed_slot=result.claimed_slot[:, ::-1]))
    with pytest.raises(ValueError, match='seed'):
        ports.commit(state, result._replace(initial_multiplier=result.initial_multiplier[:, ::-1]))
    wrong = result.history._replace(constraint_id=result.history.constraint_id[:, ::-1])
    with pytest.raises(ValueError, match='identity'):
        ports.commit(state, result._replace(history=wrong))
    previous.data['history_multiplier'][:] = previous.data['history_multiplier'][:, ::-1]
    with pytest.raises(ValueError, match='committed history'):
        ports.bind(FRAME, **inputs, previous=previous)


def test_disabled_history_never_reappears():
    inputs = edges()
    old = ports.commit(ports.bind(FRAME, **inputs), frame(inputs))
    inputs['families']['distance'][3][:] = False
    state = ports.bind(FRAME, **inputs, previous=old)
    assert_array_equal(state.data['history_valid'], False)
    assert_array_equal(state.data['history_slot'], -1)
    assert_array_equal(state.data['history_multiplier'], 0)
    state.data['history_multiplier'][0, 0] = old.data['history_multiplier'][0, 0]
    with pytest.raises(ValueError, match='inactive history'):
        state.validate()


@pytest.mark.parametrize('change', ['zero', 'cold', 'rigidity', 'target', 'id', 'rewire', 'fixed', 'invalid'])
def test_history_breaks(change):
    inputs = edges()
    first = frame(inputs)
    previous = ports.commit(ports.bind(FRAME, **inputs), first)
    plan = FRAME
    ids, rest, soft, enabled = inputs['families']['distance']
    if change == 'zero':
        plan = replace(plan, iterations=0)
    elif change == 'cold':
        plan = replace(plan, warm_start=False)
    elif change == 'rigidity':
        soft[0, 0] = 0
    elif change == 'target':
        rest[0, 0] += .25
    elif change == 'id':
        ids[0] += 1
    elif change == 'rewire':
        plan = replace(plan, distance=((0, 2), (1, 3)))
    elif change == 'fixed':
        inputs['inv_mass'][0, 1] = 0
    else:
        inputs['valid'][0, 0] = False
    state = ports.bind(plan, **inputs, previous=previous)
    inputs.update(position=first.position, velocity=first.velocity)
    output = ports.commit(state, frame(inputs, plan, first.history))
    assert output.data['claimed_slot'][0, 0] == -1
    if change in ('zero', 'fixed', 'invalid'):
        assert not output.data['history_valid'][0, 0]
        assert output.data['history_multiplier'][0, 0] == 0


def test_batch_rebind_reset_and_material_change():
    inputs = edges(7)
    plan = replace(FRAME, mode='batch', warm_start=False)
    inputs['position'][:] = inputs['position'][0]

    def binding():
        ids, rest, soft, enabled = inputs['families']['distance']
        return batch.Binding(plan.node_id, inputs['position'][0], inputs['velocity'][0], inputs['inv_mass'][0],
                             ids, plan.distance, rest[0], soft[0])

    first = batch.advance(batch.initialize(binding(), 7), .5, inputs['acceleration'], 2)
    old = ports.commit(ports.bind(plan, **inputs), first)
    plan = replace(plan, node_id=(12, 11, 13, 14), distance=((3, 0), (0, 1)))
    for name in ('position', 'inv_mass'):
        inputs[name] = inputs[name][:, [1, 0, 2, 3]]
    inputs['position'][:, 1, 0] = -.5
    inputs['timestep'] = .25
    values = tuple(value[..., ::-1].copy() for value in inputs['families']['distance'])
    inputs['families']['distance'] = values
    values[2][:, 1] *= 2
    reset = np.arange(7) == 3
    migrated = batch.reset(batch.migrate(first.state, binding()), reset)
    state = ports.bind(plan, **inputs, previous=old, reset=reset)
    for name, field in [('history_timestep', 'timestep'), ('history_multiplier', 'multiplier'),
                        ('history_valid', 'history_valid'), ('position', 'position'), ('velocity', 'velocity')]:
        assert_array_equal(state.data[name], getattr(migrated, field))
    second = batch.advance(migrated, .25, inputs['acceleration'], 2)
    output = ports.commit(state, second)
    assert_array_equal(output.data['claimed_slot'][:, 0], np.where(reset, -1, 0))
    assert_array_equal(output.data['claimed_slot'][:, 1], -1)
    assert_array_equal(output.data['history_multiplier'], second.state.multiplier)


@pytest.mark.parametrize('fault', ['slot', 'groups', 'inactive', 'alias', 'axes', 'capacity', 'dtype', 'id'])
def test_exchange_rejects_corruption(fault):
    inputs = scene(3)
    inputs['families']['distance'][3][1, 1] = False
    state = ports.bind(MIXED, **inputs)
    result = mixed(inputs)
    output = ports.commit(state, result)
    data = output.data
    if fault == 'slot':
        data['distance_multiplier'][0] = data['distance_multiplier'][0, ::-1]
    elif fault == 'groups':
        output = replace(output, plan=replace(MIXED, schedule=(GROUPS[0][::-1], GROUPS[1])))
    elif fault == 'inactive':
        data['history_valid'][1, 1] = True
        data['history_multiplier'][1, 1] = 3
    elif fault == 'alias':
        data['original_position'] = state.data['position']
    elif fault == 'axes':
        data['angle_residual'] = data['angle_residual'].swapaxes(1, 2)
    elif fault == 'capacity':
        data['inv_mass'] = data['inv_mass'][:, :-1].copy()
    elif fault == 'dtype':
        data['valid'] = data['valid'].astype(np.int32)
    else:
        data['distance_id'][0] = 42
    with pytest.raises(ValueError):
        ports.check_exchange(state, output, result)


@pytest.mark.parametrize('change', [dict(node_id=(1, 1, 2, 3)), dict(distance=((0, 4),)), dict(area=((1, 2),)),
                                    dict(schedule=((('angle', 'angle'),),)), dict(schedule=((('volume',),),))])
def test_invalid_static_identity(change):
    with pytest.raises(ValueError):
        replace(MIXED, **change)
