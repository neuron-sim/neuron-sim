"""Check source and destination slots against persistent, independently labelled endpoints."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.pbd_rigid.pbd_rigid_ports import bind_distance, bind_joint
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import static as exchange
from neuron_sim.pbd.core import pbd_step_state as step
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history


def _frame(count=1, nodes=(10, 20, 30), edges=((0, 1), (1, 2)), ids=(51, 52), soft=(.25, 0),
           dt=.5, warm=True, rounds=1, dtype=np.float32):
    plan = step.Plan(nodes, edges, mode='frame', iterations=rounds, warm_start=warm)
    position = np.zeros((count, len(nodes), 3), dtype)
    position[:, :, 0] = [0, 4, 8]
    shape = count, len(edges)
    family = (np.asarray(ids, np.int64), np.ones(shape, dtype), np.broadcast_to(np.asarray(soft, dtype), shape),
              np.ones(shape, bool))
    return step.bind(plan, dt, position, np.zeros_like(position), np.zeros_like(position),
                     np.ones(position.shape[:2], dtype), np.ones(position.shape[:2], bool), {'distance': family})


def _commit(state):
    data, plan = state.data, state.plan
    frame = pbd_frame_history(data['timestep'][0], data['position'], data['velocity'], data['acceleration'],
                              data['inv_mass'], data['distance_rest'], data['distance_compliance'],
                              plan.endpoints('distance'), data['valid'], data['distance_valid'], plan.iterations,
                              data['distance_id'])
    return step.commit(state, frame)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nodes,edges', [((10, 20, 30), ((2, 1), (1, 0))), ((30, 10, 20), ((2, 0), (1, 2)))])
def test_distance_undirected_sources(dtype, nodes, edges):
    old = _commit(_frame(dtype=dtype))
    current = _frame(nodes=nodes, edges=edges, ids=(52, 51), soft=(0, .5), dt=.25, dtype=dtype)
    bound = bind_distance(current, old)
    bound.validate()
    assert_array_equal(bound.data['history_slot'], [[1, 0]])
    assert_array_equal(bound.data['history_multiplier'], [[-2, -1]])
    assert_array_equal(bound.data['history_compliance'], [[0, .25]])
    assert_array_equal(bound.data['history_timestep'], [.5])
    assert_array_equal(bound.data['position'], current.data['position'])
    assert_array_equal(bound.data['initial_multiplier'], 0)
    assert_array_equal(bound.data['claimed_slot'], -1)
    assert_array_equal(current.data['history_valid'], False)
    assert not np.shares_memory(bound.data['history_multiplier'], old.data['history_multiplier'])


@pytest.mark.parametrize('change', ['id', 'node', 'rest', 'rigidity', 'disabled', 'invalid', 'fixed'])
def test_distance_breaks_only_changed_identity(change):
    current = _frame(nodes=(40, 20, 30) if change == 'node' else (10, 20, 30))
    data = current.data
    if change == 'fixed':
        data['inv_mass'][0, :2] = 0
        data['fixed'][0, :2] = True
        data['dynamic'][0, :2] = False
    elif change == 'invalid':
        data['valid'][0, 0] = data['dynamic'][0, 0] = False
    elif change != 'node':
        name, value = {'id': ('id', 77), 'rest': ('rest', 2), 'rigidity': ('compliance', 0),
                       'disabled': ('valid', False)}[change]
        data['distance_' + name][0, 0] = value
    bound = bind_distance(current, _commit(_frame()))
    assert_array_equal(bound.data['history_slot'], [[-1, 1]])
    assert_array_equal(bound.data['history_valid'], [[False, True]])
    assert_array_equal(bound.data['history_multiplier'], [[0, -2]])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_release_restore_and_reset_are_row_local(count):
    released = _frame(count)
    released.data['distance_valid'][::3, 0] = False
    released.data['distance_valid'][1::3, 1] = False
    old = _commit(released)
    reset = np.arange(count) == 128
    current = _frame(count)
    bound = bind_distance(current, old, reset=reset)
    expected = np.tile([[-1, 1], [0, -1], [0, 1]], ((count + 2) // 3, 1))[:count]
    expected[reset] = -1
    assert_array_equal(bound.data['history_slot'], expected)
    assert_array_equal(bound.data['history_valid'], expected >= 0)
    assert_array_equal(bound.data['history_multiplier'][expected < 0], 0)
    assert_array_equal(bound.data['history_multiplier'][::3, 1], -1.5)


def test_same_pair_batched_ids_and_slot_reuse():
    edges = ((0, 1), (1, 0))
    old = _commit(_frame(2, edges=edges, soft=(.25, .25)))
    current = _frame(2, edges=edges, ids=[[52, 51], [51, 99]], soft=(.125, .125))
    data = bind_distance(current, old).data
    assert_array_equal(data['history_slot'], [[1, 0], [0, -1]])
    assert_array_equal(data['history_multiplier'], np.array([[-1 / 3, -1], [-1, 0]], np.float32))


@pytest.mark.parametrize('warm,rounds', [(False, 1), (True, 0)])
def test_cold_distance(warm, rounds):
    result = bind_distance(_frame(warm=warm, rounds=rounds), _commit(_frame()))
    assert_array_equal(result.data['history_slot'], -1)
    assert_array_equal(result.data['history_valid'], False)
    assert_array_equal(result.data['history_multiplier'], 0)


def test_empty_distance_and_no_stale_sources():
    old = _commit(_frame())
    empty = bind_distance(_frame(edges=(), ids=(), soft=()), old)
    assert empty.data['history_slot'].shape == (1, 0)
    assert_array_equal(bind_distance(bind_distance(_frame(), old)).data['history_slot'], -1)


@pytest.mark.simulator
def test_distance_device_scales_and_rejects_coincident_pair():
    from neuron_sim.pbd.core import pbd_step_entry

    current = _frame(2, edges=((2, 1), (1, 0)), ids=(52, 51), soft=(0, .5), dt=.25)
    for name in ('position', 'original_position'):
        current.data[name][1] = 0
    bound = bind_distance(current, _commit(_frame(2)))
    assert_array_equal(bound.data['history_slot'], [[1, 0], [1, 0]])
    output = pbd_step_entry.build(bound).simulate(bound)
    assert_array_equal(output.data['claimed_slot'], [[1, 0], [-1, -1]])
    # Half the force-preserving [-.5, -.125], over the two claimed rows at node 1 (see pbd_frame_history).
    assert_array_equal(output.data['initial_multiplier'], [[-.125, -.03125], [0, 0]])
    assert_array_equal(output.data['history_valid'], [[True, True], [False, False]])


def _joint(count=1, bodies=(80, 90)):
    def rows(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    quat = rows([[1, 0, 0, 0]] * 2)
    return dict(predicted_position=rows([[0, 0, 0]] * 3), xpos=rows([[0, 0, 0]] * 2), xquat=quat,
                predicted_xpos=rows([[{80: 2, 90: 6}[key], 0, 0] for key in bodies]), predicted_xquat=quat.copy(),
                body_inv_mass=rows([1, 1]), inv_inertia=np.zeros((count, 2, 3, 3), np.float32),
                body_valid=rows([True, True], bool), link_nodes=np.array([[20], [20]]),
                link_bodies=np.array([80, 90]), weights=rows([[1], [1]]), local_anchor=rows([[0, 0, 0]] * 2),
                compliance=rows([0, 0]), constraint_valid=rows([True, True], bool), iterations=1,
                rigid_id=np.array(bodies), link_id=np.array([52, 51]), generation=rows([4, 5], np.int64))


@pytest.mark.simulator
@pytest.mark.parametrize('nodes,targets', [((10, 20, 30), [[1, 0], [1, 2]]), ((20, 30, 10), [[0, 2], [0, 1]])])
@pytest.mark.parametrize('bodies,body_slots', [((80, 90), [0, 1]), ((90, 80), [1, 0])])
def test_independent_joint_routes(nodes, targets, bodies, body_slots):
    fields = _joint(7, bodies)
    fields['link_nodes'] = np.array([[20, 10], [20, 30]])
    fields['weights'] = np.tile([[.25, .75], [.5, .5]], (7, 1, 1)).astype(np.float32)
    ports = bind_joint(_frame(7, nodes=nodes), **fields)
    assert ports.binding is exchange.BINDING
    assert ports.binding.writes == exchange.Exchange._fields
    assert_array_equal(ports.bindings, targets)
    assert_array_equal(ports.body_id, body_slots)
    assert_array_equal(ports.data.routes, np.tile(np.column_stack((targets, body_slots)), (7, 1, 1)))
    assert_array_equal(ports.data.weights, fields['weights'])
    assert_array_equal(ports.data.position[0, :, 0], [0, 4, 8])
    assert_array_equal(ports.data.predicted_position, 0)


def _launch(ports):
    from neuron_sim.runtime import conv as _conv

    return _conv.run_segment(ports.spec, ports.data, ports.binding.segment)[0]


def _check_reactions(output):
    eps = 16 * np.finfo(np.float32).eps
    solved = np.ones((7, 2), bool)
    solved[3, 1] = solved[4, 0] = False
    diagonal = np.full((7, 2, 1), 2.)
    diagonal[5, 0] = 3
    rhs = np.zeros((7, 2, 3))
    rhs[:, 0, 0] = 2
    rhs[:, 1, 0] = 6 - np.where(solved[:, 0], 2 / diagonal[:, 0, 0], 0)
    rhs[6, 1, 0] += 1
    rhs[~solved] = 0
    expected = rhs / diagonal
    actual = output.multiplier.astype(float)
    product = diagonal * actual
    residual = abs(product - rhs) / (eps * (abs(product) + abs(rhs) + 1))
    forward = abs(actual - expected) / (eps * (abs(expected) + 1))
    assert residual.max() <= 1 and forward.max() <= 1
    assert_array_equal(actual[~solved], 0)
    assert_array_equal(output.correction[:, 0, :, 0], actual)
    assert_array_equal(output.translation[:, 0], -actual)
    nodes = np.zeros((7, 3, 3))
    nodes[:, 0] = expected.sum(axis=1)
    bodies = np.array([[[6, 0, 0], [2, 0, 0]]]) - expected[:, ::-1]
    bodies[4, 1] = 0
    assert_array_equal(output.xpos[4, 1], 0)
    for values, target in ((output.position, nodes), (output.xpos, bodies)):
        error = abs(values.astype(float) - target)
        ratio = error / (eps * (abs(target) + 1))
        assert ratio.max() <= 1


@pytest.mark.simulator
def test_joint_device_reactions_and_history_are_separate():
    count = 7
    fields = _joint(count, (90, 80))
    history = exchange.History(np.array([51, 52]), np.tile([5, 4], (count, 1)), np.array([[20], [20]]),
                               np.array([90, 80]), np.ones((count, 2, 1), np.float32),
                               np.zeros((count, 2, 3), np.float32), np.zeros((count, 2), np.float32),
                               np.ones((count, 2), bool), np.arange(count * 6, dtype=np.float32).reshape(count, 2, 3))
    history.valid[1, 1] = False
    fields['generation'][2, 0] += 1
    fields['constraint_valid'][3, 1] = False
    fields['body_valid'][4, 1] = False
    fields['compliance'][5, 0] = .25
    fields['local_anchor'][6, 1, 0] = 1
    output = _launch(bind_joint(_frame(count, nodes=(20, 30, 10)), history=history, **fields))
    slots = np.array([[1, 0], [-1, 0], [-1, 0], [1, -1], [-1, 0], [-1, 0], [1, -1]])
    assert_array_equal(output.claimed_slot, slots)
    assert_array_equal(output.previous_multiplier, np.where(slots[..., None] >= 0, history.multiplier[:, ::-1], 0))
    _check_reactions(output)
    assert_array_equal(output.history.valid, [[1, 1], [1, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
    assert_array_equal(output.history.multiplier, output.multiplier)


@pytest.mark.simulator
def test_joint_weight_order_shared_body_and_reconnect():
    fields = _joint(3)
    fields['link_bodies'][:] = 80
    fields['link_nodes'] = np.array([[20, 10], [30, 20]])
    fields['weights'] = np.tile([[.25, .75], [.5, .5]], (3, 1, 1)).astype(np.float32)
    fields['constraint_valid'][0, 0] = False
    first = _launch(bind_joint(_frame(3), **fields))
    assert_array_equal(first.history.node_id, [[10, 20], [20, 30]])
    assert_array_equal(first.history.rigid_id, [80, 80])
    assert_array_equal(first.history.weights[1], [[.75, .25], [.5, .5]])
    fields['constraint_valid'][:] = True
    fields['link_nodes'] = np.array([[10, 20], [20, 30]])
    fields['weights'][[0, 2], 0] = [.75, .25]
    fields['link_id'][1] = 99
    second = _launch(bind_joint(_frame(3, nodes=(20, 30, 10)), history=first.history, **fields))
    assert_array_equal(second.claimed_slot, [[-1, -1], [-1, -1], [0, -1]])
    assert_array_equal(second.previous_multiplier[second.claimed_slot < 0], 0)
    assert_array_equal(second.previous_multiplier[2, 0], first.history.multiplier[2, 0])
    assert_array_equal(second.history.valid, True)


@pytest.mark.simulator
def test_empty_joint_has_no_scatter_targets():
    fields = _joint()
    for name in ('link_nodes', 'link_bodies', 'link_id'):
        fields[name] = fields[name][:0]
    for name in ('weights', 'local_anchor', 'generation', 'constraint_valid', 'compliance'):
        fields[name] = fields[name][:, :0]
    ports = bind_joint(_frame(), **fields)
    assert ports.spec.links == 0 and ports.bindings.shape == (0, 1) and ports.body_id.shape == (0,)


@pytest.mark.simulator
@pytest.mark.parametrize('field,value', [('link_nodes', [[20], [50]]), ('link_bodies', [80, 10]),
                                         ('link_id', [51, 51]), ('rigid_id', [90, 90]), ('generation', [[0, -1]])])
def test_reject_invalid_joint_identity(field, value):
    fields = _joint()
    fields[field] = np.array(value)
    with pytest.raises(ValueError):
        bind_joint(_frame(), **fields)


def test_reject_mismatched_history():
    current = _frame()
    for old in (current, _commit(_frame(2)), _commit(_frame(dtype=np.float64))):
        with pytest.raises(ValueError):
            bind_distance(current, old)
    with pytest.raises(ValueError):
        bind_distance(replace(current, committed=True))
