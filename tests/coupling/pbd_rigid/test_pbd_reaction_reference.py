"""Check the distance-to-attachment handoff, including each projection's reaction."""

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_frame_history import reference as pbd_frame_history
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from tests.support.cases import pbd_reaction_reference as ref


class Errors:
    def __init__(self, dtype):
        self.dtype = dtype
        self.bound = 16 * np.finfo(dtype).eps
        self.peaks = {}

    def measure(self, name, error, scale, *, enforce=True):
        ratio = np.max(abs(error) / (self.bound * scale), initial=0.)
        assert np.isfinite(ratio)
        self.peaks[name] = max(self.peaks.get(name, 0.), float(ratio))
        if enforce:
            assert ratio <= 1, (name, ratio)

    def check(self, name, actual, expected):
        assert actual.shape == expected.shape and actual.dtype == self.dtype, name
        self.measure(name, actual.astype(float) - expected, 1 + abs(expected))

    def solve(self, matrix, rhs, actual, target):
        condition = np.linalg.cond(matrix, np.inf)
        self.peaks['condition'] = max(self.peaks.get('condition', 0.), float(condition.max()))
        terms = matrix * actual[..., None, :]
        self.measure('residual', terms.sum(-1) - rhs, 1 + abs(terms).sum(-1) + abs(rhs))
        self.measure('forward', actual - target, condition[..., None] * (1 + abs(target)))


def _exact(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert actual.tobytes() == expected.tobytes(), name


def _scene(count, dtype, locked):
    def batch(values):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    position = batch([[.125, .25, .125], [1.25, .125, -.25], [-.5, 1., .25], [-.75, -.5, 0.]])
    position[:, 0, 1] += np.arange(count, dtype=dtype) / 1024
    state = dict(position=position, velocity=batch([[.125, 0, -.125], [0, -.125, 0], [.25]*3, [-.125]*3]),
                 xpos=batch([[.25, .25, 0.]]), xquat=batch([[1., 0., 0., 0.]]),
                 body_velocity=batch([[.125, -.125, 0.]]), omega=batch([[0., 0., .25]]))
    common = dict(inv_mass=batch([.75, 1.25, 0., 0.]), valid=np.ones((count, 4), bool), iterations=3)
    mobile = np.ones((count, 1), dtype)
    if locked == 'mixed':
        mobile[::2] = 0
    elif locked:
        mobile[:] = 0
    for frame, step in enumerate((.5, .625, .375, .5)):
        order = np.array(((0, 1, 2, 3), (2, 0, 3, 1), (1, 3, 0, 2), (3, 2, 1, 0))[frame])
        links = np.array([1, 0] if frame % 2 else [0, 1])
        pairs = np.array([[0, 1], [0, 2], [3, 0], [2, 3]])[order]
        bindings = np.array([[0, 1], [0, 2]])[links]
        weights = batch([[.625, .375], [.75, .25]])[:, links]
        if frame % 2:
            pairs = pairs[:, ::-1]
            bindings, weights = bindings[:, ::-1], weights[:, :, ::-1]
        released = np.arange(count) % 3 != 1
        enabled = np.ones((count, 4), bool)
        generation = np.zeros((count, 2), int)
        if frame == 2:
            enabled[released, 1] = False
        if frame == 3:
            generation[released, 1] = 1
        nodes = dict(common, timestep=dtype(step))
        edges = dict(nodes, acceleration=np.full_like(position, -.0625), endpoints=pairs,
                     rest_length=batch([.875, .75, .9375, .5])[:, order],
                     compliance=batch([.125, .1875, .25, .125])[:, order] * dtype(1 + frame / 4),
                     constraint_id=np.array([71, 23, 37, 13])[order], constraint_valid=enabled[:, order])
        body = dict(nodes, body_inv_mass=.5 * mobile,
                    inv_inertia=batch([np.diag([0., 0., .75])]) * mobile[..., None, None],
                    body_valid=np.ones((count, 1), bool), bindings=bindings, weights=weights,
                    body_id=np.zeros(2, int), local_anchor=batch([[.375, -.25, .125], [-.25, .5, -.125]])[:, links],
                    compliance=batch([.125, .25])[:, links], constraint_valid=enabled[:, links],
                    node_id=np.array([43, 17, 31, 7]), rigid_id=np.array([61]),
                    link_id=np.array([89, 53])[links], generation=generation[:, links])
        yield state, edges, body


def _inherit(ids, solved, old, shape):
    claimed = np.full(solved.shape, -1, np.intp)
    values = np.zeros(shape, dtype=old['multiplier'].dtype if old else float)
    if old:
        for slot, identity in enumerate(ids):
            source = old['ids'].index(identity)
            keep = solved[:, slot] & old['valid'][:, source]
            claimed[keep, slot] = source
            values[keep, slot] = old['multiplier'][keep, source]
    return claimed, values


def _distance_input(edges, state, old):
    data = dict(edges, position=state['position'], velocity=state['velocity'])
    solved = edges['constraint_valid'] & (edges['inv_mass'][:, edges['endpoints']].sum(-1) > 0)
    claimed, previous = _inherit(edges['constraint_id'], solved, old, solved.shape)
    seed = previous.astype(float)
    if old:
        before = np.take_along_axis(old['compliance'], claimed, axis=1).astype(float)
        seed *= (float(edges['timestep']) / old['step'])**2 * before / edges['compliance']
        # Half the force-preserving seed, over the most claimed rows at a movable node of the row (the seed moves
        # every row at once; see pbd_frame_history).
        count = np.zeros(edges['inv_mass'].shape)
        for slot, pair in enumerate(edges['endpoints']):
            count[:, pair] += (claimed[:, slot] >= 0)[:, None]
        count *= edges['valid'] & (edges['inv_mass'] > 0)
        seed *= .5 / np.maximum(count[:, edges['endpoints']].max(axis=-1), 1)
    return data, claimed, seed


def _body_input(body, state, projected):
    step = float(body['timestep'])
    quat = state['xquat']
    angle = ref.yaw(quat) + step * state['omega'][..., 2]
    return dict(body, position=state['position'], predicted_position=projected,
                xpos=state['xpos'], xquat=quat, predicted_xpos=state['xpos'] + step * state['body_velocity'],
                predicted_xquat=ref.quaternion(angle).astype(quat.dtype))


def _fixed(data, result):
    fixed = data['inv_mass'] == 0
    _exact(result.position[fixed], data['position'][fixed], 'fixed position')
    _exact(result.velocity[fixed], np.zeros_like(data['position'][fixed]), 'fixed velocity')


def _check_distance(data, history, claimed, seed, errors):
    warm, *rounds = ref.distance(data, seed)
    points = None
    for count, target in enumerate(rounds, 1):
        result = pbd_frame_history.pbd_frame_history(**(data | dict(iterations=count)), history=history,
                                                     warm_start=True)
        _fixed(data, result)
        fixed = data['inv_mass'] == 0
        _exact(result.predicted_position[fixed], data['position'][fixed], 'fixed prediction')
        _exact(result.claimed_slot, claimed, 'distance identity')
        _exact(result.history.valid, target['valid'], 'distance solved')
        _exact(result.history.timestep, data['timestep'], 'distance interval')
        for name in ('endpoints', 'rest_length', 'compliance'):
            _exact(getattr(result.history, name), data[name], name)
        _exact(result.history.constraint_id, np.broadcast_to(data['constraint_id'], claimed.shape), 'distance ID')
        zeros = np.zeros_like(data['compliance'])
        _exact(result.initial_multiplier[claimed < 0], zeros[claimed < 0], 'unclaimed seed')
        _exact(result.history.multiplier[~target['valid']], zeros[~target['valid']], 'unsolved distance')
        errors.check('seed', result.initial_multiplier, seed)
        errors.check('distance total', result.history.multiplier, target['multiplier'])
        for name in ('predicted_position', 'position', 'velocity'):
            errors.check('distance ' + name, getattr(result, name), target[name])
        if points is None:
            points = result.predicted_position.astype(float)
            previous = result.initial_multiplier.astype(float)
            _scatter_distance(data, points, previous, warm, errors)
        change = result.history.multiplier.astype(float) - previous
        previous = result.history.multiplier.astype(float)
        active = target['valid']
        errors.solve(target['coefficient'][active, None, None], target['rhs'][active, None],
                     change[active, None], target['delta'][active, None])
        _scatter_distance(data, points, change, target, errors)
        errors.check('distance scatter', result.position, points)
    return result


def _scatter_distance(data, points, change, target, errors):
    step = float(data['timestep'])
    for slot, (left, right) in enumerate(data['endpoints']):
        axis = points[:, left] - points[:, right]
        impulse = axis * (change[:, slot] / (step * np.linalg.norm(axis, axis=1)))[:, None]
        expected = target['impulse'][:, slot]
        errors.measure('distance impulse', impulse - expected, 1 + abs(expected))
        for node, sign in ((left, 1), (right, -1)):
            points[:, node] += sign * step * data['inv_mass'][:, node, None] * impulse


def _check_body(data, result, old, errors):
    target = ref.exchange(data)
    _fixed(data, result)
    locked = data['body_inv_mass'] == 0
    for name in ('xpos', 'xquat'):
        _exact(getattr(result, name)[locked], data[name][locked], 'locked ' + name)
    for name in ('body_velocity', 'omega'):
        _exact(getattr(result, name)[locked], np.zeros_like(data['xpos'][locked]), 'locked ' + name)
    claimed, previous = _inherit(data['link_id'], target['solved'], old, data['local_anchor'].shape)
    _exact(result.claimed_slot, claimed, 'link identity')
    _exact(result.previous_multiplier, previous.astype(errors.dtype), 'previous multiplier')
    _exact(result.active, data['constraint_valid'], 'active')
    _exact(result.history.valid, target['solved'], 'link solved')
    _exact(result.history.multiplier, result.multiplier, 'committed multiplier')
    for name in ('link_id', 'generation', 'local_anchor', 'compliance'):
        _exact(getattr(result.history, name), data[name], name)
    _exact(result.history.rigid_id, data['rigid_id'][data['body_id']], 'rigid ID')
    nodes = data['node_id'][data['bindings']]
    _exact(result.history.node_id, np.sort(nodes, axis=1), 'node ID')
    ordered = np.take_along_axis(data['weights'], nodes.argsort(axis=1)[None], axis=2)
    _exact(result.history.weights, ordered, 'node weights')
    skipped = np.broadcast_to(~target['solved'][:, None], result.no_response.shape)
    _exact(result.no_response, skipped, 'no response')
    for name in ('delta_multiplier', 'correction', 'translation', 'rotation', 'response', 'multiplier_history'):
        inactive = getattr(result, name)[skipped]
        _exact(inactive, np.zeros_like(inactive), 'inactive ' + name)
    for name in ('material_anchor', 'rigid_anchor', 'multiplier'):
        inactive = getattr(result, name)[~target['solved']]
        _exact(inactive, np.zeros_like(inactive), 'inactive ' + name)
    for name in ('position', 'velocity', 'xpos', 'xquat', 'omega', 'body_velocity', 'material_anchor',
                 'rigid_anchor', 'multiplier', 'multiplier_history', 'delta_multiplier', 'correction',
                 'translation', 'rotation', 'response'):
        errors.check(name, getattr(result, name), target[name])
    errors.solve(target['system'][~skipped], target['rhs'][~skipped],
                 result.delta_multiplier[~skipped], target['delta_multiplier'][~skipped])
    _balance(data, result, target, errors)


def _balance(data, result, target, errors):
    step = float(data['timestep'])
    impulse = -result.delta_multiplier.astype(float) / step
    angle = ref.yaw(np.where(data['body_inv_mass'][..., None] > 0, data['predicted_xquat'], data['xquat']))
    angular = np.zeros_like(impulse)
    node = np.zeros_like(data['position'], dtype=float)
    for sweep in range(data['iterations']):
        for slot, ends in enumerate(data['bindings']):
            reaction = impulse[:, sweep, slot]
            arm = ref.arm_at(data['local_anchor'][:, slot], angle[:, 0])
            angular[:, sweep, slot] = np.cross(arm, reaction)
            angle[:, 0] += result.rotation[:, sweep, slot, 2]
            node[:, ends] -= data['weights'][:, slot, :, None] * reaction[:, None]
    for name, actual in (('impulse', impulse), ('angular_impulse', angular)):
        errors.measure(name, actual - target[name], 1 + abs(target[name]))
    mass = data['inv_mass'][..., None]
    predicted = np.where(mass > 0, data['predicted_position'], data['position'])
    errors.check('shared scatter', result.position, predicted + step * mass * node)
    free_velocity = (predicted.astype(float) - data['position']) / step
    errors.check('node impulse balance', result.velocity, free_velocity + mass * node)
    body = data['body_inv_mass'][..., None]
    center = np.where(body > 0, data['predicted_xpos'], data['xpos'])
    velocity = (center.astype(float) - data['xpos']) / step
    errors.check('COM balance', result.body_velocity, velocity + body * impulse.sum((1, 2))[:, None])
    inertia = data['inv_inertia'][:, 0, 2, 2]
    free = np.where(inertia > 0, ref.yaw(data['predicted_xquat'])[:, 0], ref.yaw(data['xquat'])[:, 0])
    omega = (free - ref.yaw(data['xquat'])[:, 0]) / step + inertia * angular[..., 2].sum((1, 2))
    errors.check('moment balance', result.omega[:, 0, 2], omega)


def _trajectory(dtype, count, locked):
    errors = Errors(dtype)
    distance_history = body_history = old_edges = old_links = independent_edges = None
    for frame, (initial, edges, body) in enumerate(_scene(count, dtype, locked)):
        if frame == 0:
            state = initial
            independent = {name: value.astype(float) for name, value in initial.items()}
        data, claimed, seed = _distance_input(edges, state, old_edges)
        projected = _check_distance(data, distance_history, claimed, seed, errors)
        current = _body_input(body, state, projected.position)
        result = pbd_rigid_exchange.run(**current, history=body_history)
        _check_body(current, result, old_links, errors)
        distance_history, body_history = projected.history, result.history
        old_edges = dict(ids=list(edges['constraint_id']), valid=distance_history.valid,
                         multiplier=distance_history.multiplier, step=float(edges['timestep']),
                         compliance=edges['compliance'])
        old_links = dict(ids=list(body['link_id']), valid=body_history.valid, multiplier=body_history.multiplier)
        state = {name: getattr(result, name) for name in initial}
        free, _, free_seed = _distance_input(edges, independent, independent_edges)
        end = list(ref.distance(free, free_seed))[-1]
        independent_edges = dict(old_edges, valid=end['valid'], multiplier=end['multiplier'])
        independent = ref.exchange(_body_input(body, independent, end['position']))
        for name, value in state.items():
            errors.measure('independent', value - independent[name], 1 + abs(independent[name]), enforce=False)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('locked', 'count'), [(False, 1), (False, 7), (False, 129), (True, 1),
                                             (True, 7), (True, 129), ('mixed', 7), ('mixed', 129)])
def test_reaction_trajectory(dtype, count, locked):
    _trajectory(dtype, count, locked)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('fault', 'diagnostic'), [
    ('double_seed', 'distance total'), ('carry_attachment', 'multiplier_history'),
    ('omit_shared', 'position'), ('move_fixed', 'fixed position'), ('claim_by_slot', 'link identity'),
])
def test_reject_fault(monkeypatch, dtype, fault, diagnostic):
    distance = pbd_frame_history.pbd_frame_history
    exchange = pbd_rigid_exchange.run

    def faulty_distance(**data):
        result = distance(**data)
        if fault == 'double_seed':
            result.history.multiplier[:] += result.initial_multiplier
        elif fault == 'move_fixed':
            fixed = data['inv_mass'] == 0
            result.position[fixed] += data['timestep'] * data['velocity'][fixed]
        return result

    def faulty_exchange(**data):
        result = exchange(**data)
        if fault == 'carry_attachment':
            result.multiplier_history[:] += result.previous_multiplier[:, None]
        elif fault == 'omit_shared':
            result.position[:, 0] -= result.correction[:, :, 1, 0].sum(1)
        elif fault == 'claim_by_slot' and data['history'] is not None:
            result.claimed_slot[:] = np.arange(len(data['link_id']))
        return result

    monkeypatch.setattr(pbd_frame_history, 'pbd_frame_history', faulty_distance)
    monkeypatch.setattr(pbd_rigid_exchange, 'run', faulty_exchange)
    with pytest.raises(AssertionError, match=diagnostic):
        _trajectory(dtype, 7, False)
