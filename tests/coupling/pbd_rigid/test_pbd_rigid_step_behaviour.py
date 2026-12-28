"""Public integrated steps checked against independent per-row reaction ledgers."""

from contextlib import nullcontext
from copy import copy
from inspect import signature

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher
from neuron_sim.pbd.core import step_pbd
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step as coupled
from neuron_sim.sim import Sim
from neuron_sim.pbd.core.pbd_step_state import Plan
from tests.support.cases import pbd_reaction_reference as ref
from tests.coupling.pbd_rigid.test_pbd_reaction_reference import Errors, _scene
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch

XML = '''<mujoco><option timestep="0.5" gravity="0 0 0"/>
<worldbody><body><freejoint/><geom size=".1" mass="2"/></body></worldbody></mujoco>'''
STEP = np.float32(.5)


def _links(body, frame, number):
    order = np.arange(number)[::-1] if frame % 2 else np.arange(number)
    inputs = {name: body[name][:, order].copy() for name in
              ('generation', 'weights', 'local_anchor', 'compliance', 'constraint_valid')}
    inputs.update(link_id=body['link_id'][order] + 2**40, link_nodes=body['node_id'][body['bindings'][order]],
                  link_bodies=body['rigid_id'][body['body_id'][order]])
    if frame % 2:
        inputs['weights'] = inputs['weights'][..., ::-1]
        inputs['link_nodes'] = inputs['link_nodes'][:, ::-1]
    if frame == 1:
        inputs['constraint_valid'][1::3, 0] = False
        inputs['generation'][2::3, -1] += 2**40
    elif frame >= 2:
        inputs['generation'][1::3, -1] += 1
    return inputs


def _start(device, count, locked, number, enabled=None):
    state, edges, body = next(_scene(count, np.float32, locked))
    sim = Sim(XML, count, device)
    velocity = np.concatenate((state['body_velocity'], state['omega']), axis=-1)[:, 0]
    velocity[body['body_inv_mass'][:, 0] == 0] = 0
    sim.write(qpos=np.concatenate((state['xpos'], state['xquat']), axis=-1)[:, 0], qvel=velocity)
    plan = Plan(body['node_id'], edges['endpoints'], mode='frame', iterations=2, warm_start=True)
    edges['iterations'] = body['iterations'] = 2
    family = tuple(edges[name] for name in ('constraint_id', 'rest_length', 'compliance', 'constraint_valid'))
    nodes = dict(position=state['position'], velocity=state['velocity'], acceleration=edges['acceleration'],
                 inv_mass=edges['inv_mass'], valid=edges['valid'], families={'distance': family})
    coupled.enable(sim, plan, bodies=[1], rigid_id=body['rigid_id'], iterations=2, enabled=enabled,
                   body_inv_mass=body['body_inv_mass'], inv_inertia=body['inv_inertia'], body_valid=body['body_valid'],
                   links=_links(body, 0, number), **nodes)
    return sim, edges, body


def _observe(sim, edges, body, number, frame, compiled=False):
    from tests.support import kernel_contract_checks as _testing

    links = _links(body, frame, number)
    if frame:
        coupled.set_links(sim, **links)
    before = coupled.read_state(sim)
    entry = sim.read('qpos', 'qvel', 'time')
    with _testing.simulator_only() if sim._device == 'sim' and not compiled else nullcontext():
        sim.step()
    records = launcher.last_run()['steps']
    assert [record['segment'] for record in records].count('pbd_rigid_step') == 1
    assert records[-1]['segment'] == 'pbd_rigid_step'
    assert not {'integrate_euler', 'step_pbd'} & {record['segment'] for record in records}
    if sim._device == 'sim':
        sequence = [leaf['kernel'] for leaf in records[-1]['steps']]
        batches = (len(entry['time']) + 127) // 128
        expected = ['integrate_euler', 'pbd_step_entry', 'coupling_point_motion']
        tail = ['pbd_rigid_trace', 'coupling_wrench_merge', 'coupling_generalized_load']
        sweeps = ['sweep'] * body['iterations'] if number else []
        joint = ['pbd_rigid_exchange_' + stage for stage in ('initialize', *sweeps, 'recover')]
        assert sequence == ([name for name in expected for _ in range(batches)] + joint * batches
                            + [name for name in tail for _ in range(batches)])
    actual = coupled.read_state(sim)
    after = sim.read('qpos', 'qvel', 'time', 'xfrc_applied')
    return before, entry, links, actual, after, edges, body


def _verify(record):
    before, entry, links, actual, after, edges, body = record
    errors = Errors(np.float32)
    nodes = before['nodes']
    current = actual['nodes']
    distance = dict(edges, position=nodes['position'], velocity=nodes['velocity'])
    seed = nodes['history_multiplier'].astype(float)
    # Half the force-preserving seed, over the most claimed rows at a movable node of the row (the seed moves
    # every row at once; see pbd_frame_history).
    claimed = nodes['history_valid'].astype(bool) & edges['constraint_valid']
    hits = np.zeros(edges['inv_mass'].shape)
    for slot, pair in enumerate(edges['endpoints']):
        hits[:, pair] += claimed[:, slot, None]
    hits *= edges['valid'] & (edges['inv_mass'] > 0)
    seed *= .5 / np.maximum(hits[:, edges['endpoints']].max(axis=-1), 1)
    previous_round, distance_ref = list(ref.distance(distance, seed))[-2:]
    live = distance_ref['valid']
    change = current['distance_multiplier'].astype(float) - previous_round['multiplier']
    errors.solve(distance_ref['coefficient'][live, None, None], distance_ref['rhs'][live, None],
                 change[live, None], distance_ref['delta'][live, None])
    errors.check('distance', actual['distance_position'], distance_ref['position'])
    errors.check('distance lambda', current['distance_multiplier'], distance_ref['multiplier'])
    errors.check('prediction', current['predicted_position'], distance_ref['predicted_position'])
    errors.check('distance seed', current['initial_multiplier'], seed)
    assert_array_equal(current['initial_multiplier'][~nodes['history_valid']], 0)
    assert_array_equal(current['history_valid'], distance_ref['valid'])
    assert_array_equal(current['claimed_slot'], np.where(nodes['history_valid'], np.arange(seed.shape[1]), -1))
    assert_array_equal(current['history_multiplier'], current['distance_multiplier'])
    start, velocity = entry['qpos'].astype(float), entry['qvel'].astype(float)
    center, quat = start[:, None, :3], start[:, None, 3:]
    angle = ref.yaw(quat)
    predicted = center + STEP * velocity[:, None, :3]
    predicted_angle = angle + STEP * velocity[:, None, 5]
    errors.check('free center', actual['predicted_xpos'], predicted)
    errors.check('free orientation', actual['predicted_xquat'], ref.quaternion(predicted_angle))
    lookup = {key: slot for slot, key in enumerate(body['node_id'])}
    bindings = np.asarray([[lookup[key] for key in row] for row in links['link_nodes']], int).reshape(-1, 2)
    inputs = dict(body, **links, position=nodes['position'], predicted_position=actual['distance_position'],
                  xpos=center, xquat=quat, predicted_xpos=actual['predicted_xpos'],
                  predicted_xquat=actual['predicted_xquat'], bindings=bindings)
    target = ref.exchange(inputs)
    for name in ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega', 'multiplier', 'response',
                 'correction', 'translation', 'rotation', 'multiplier_history', 'material_anchor', 'rigid_anchor'):
        errors.check(name, actual[name], target[name])
    solved = target['solved']
    used = np.broadcast_to(solved[:, None], actual['no_response'].shape)
    assert_array_equal(actual['no_response'], ~used)
    if used.any():
        errors.solve(target['system'][used], target['rhs'][used], actual['delta_multiplier'][used],
                     target['delta_multiplier'][used])
    assert_array_equal(actual['delta_multiplier'][~used], 0)
    assert_array_equal(actual['active'], links['constraint_valid'])
    assert_array_equal(actual['old_valid'], solved)
    assert_array_equal(actual['source_valid'], solved)
    assert_array_equal(actual['old_multiplier'], actual['multiplier'])
    assert_array_equal(actual['old_generation'], links['generation'])
    assert_array_equal(actual['old_link_id'], np.broadcast_to(links['link_id'], solved.shape))
    for slot, identity in enumerate(links['link_id']):
        source = list(before['old_link_id'][0]).index(identity)
        claim = (solved[:, slot] & before['old_valid'][:, source]
                 & (before['old_generation'][:, source] == links['generation'][:, slot]))
        assert_array_equal(actual['claimed_slot'][:, slot], np.where(claim, source, -1))
        assert_array_equal(actual['previous_multiplier'][:, slot],
                           np.where(claim[:, None], before['old_multiplier'][:, source], 0))
    assert_array_equal(current['position'], actual['position'])
    assert_array_equal(current['velocity'], actual['velocity'])
    assert_array_equal(current['position'][:, 2:], nodes['position'][:, 2:])
    assert_array_equal(current['velocity'][:, 2:], 0)
    assert_array_equal(after['time'], entry['time'] + STEP)
    assert_array_equal(after['xfrc_applied'], 0)
    errors.check('qpos', after['qpos'], np.concatenate((target['xpos'], target['xquat']), -1)[:, 0])
    errors.check('qvel', after['qvel'], np.concatenate((target['body_velocity'], target['omega']), -1)[:, 0])
    arm = ref.arm_at(links['local_anchor'].astype(float), angle)
    active = links['constraint_valid'][..., None]
    assert_array_equal(actual['point_valid'], active[..., 0])
    errors.check('boundary position', actual['point_position'], (center + arm) * active)
    boundary = velocity[:, None, :3] + np.cross(velocity[:, None, 3:], arm)
    errors.check('boundary velocity', actual['point_velocity'], boundary * active)
    origin = predicted[:, 0].copy()
    yaw = predicted_angle[:, 0].copy()
    points = np.empty_like(target['translation'])
    for sweep in range(body['iterations']):
        for slot in range(len(bindings)):
            index = slice(None), sweep, slot
            points[index] = origin + ref.arm_at(links['local_anchor'][:, slot].astype(float), yaw)
            origin += target['translation'][index]
            yaw += target['rotation'][index][:, 2]
    errors.check('pre-projection anchors', actual['pre_anchor'], points)
    per_link = -actual['delta_multiplier'].astype(float) / STEP
    errors.measure('link impulse', per_link - target['impulse'], 1 + abs(target['impulse']))
    entry_centers = np.broadcast_to(predicted[:, None], points.shape).copy()
    moves = target['translation'].reshape(len(center), -1, 3)
    entry_centers.reshape(len(center), -1, 3)[:, 1:] += moves.cumsum(1)[:, :-1]
    angular = np.cross(actual['pre_anchor'] - entry_centers, per_link)
    errors.measure('link torque', angular - target['angular_impulse'], 1 + abs(target['angular_impulse']))
    impulse = target['impulse'].sum((1, 2))[:, None]
    moment = np.cross(points - center[:, None], target['impulse']).sum((1, 2))[:, None]
    fixed = body['body_inv_mass'] == 0
    for name, value in (('body_impulse', impulse), ('angular_impulse', moment),
                        ('support_impulse', -impulse * fixed[..., None]),
                        ('support_angular_impulse', -moment * fixed[..., None])):
        errors.check(name, actual[name], value)
    local_moment = ref.arm_at(moment, -angle)
    errors.check('body force', actual['body_force'], impulse / STEP)
    errors.check('body torque', actual['body_torque'], moment / STEP)
    errors.check('external diagnostic', actual['xfrc_applied'], np.concatenate((impulse, moment), -1) / STEP)
    expected_force = np.concatenate((impulse, local_moment), -1)[:, 0] / STEP
    errors.check('generalized load', actual['qfrc_coupling'], expected_force * ~fixed)
    assert_array_equal(actual['projected'], solved.any(1, keepdims=True) & ~fixed)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
@pytest.mark.parametrize('count,locked,number,frames', [(1, False, 1, 1), (7, True, 2, 2), (7, False, 2, 3),
                                                       (129, 'mixed', 2, 2), (3, False, 1, 3), (1, False, 0, 1)])
def test_public_steps(level, count, locked, number, frames):
    sim, edges, body = _start('reference' if level == 'reference' else 'sim', count, locked, number)
    initial = coupled.read_state(sim)
    sim.forward()
    sim.step(0)
    assert_array_equal(sim.read('time')['time'], 0)
    assert_array_equal(coupled.read_state(sim)['nodes']['position'], initial['nodes']['position'])
    for frame in range(frames):
        _verify(_observe(sim, edges, body, number, frame))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
def test_disabled_rows(level):
    enabled = np.array([True, False, True])
    sim, edges, body = _start('reference' if level == 'reference' else 'sim', 3, False, 2, enabled)
    original = step_pbd.read_state(sim)
    sim.step(2)
    for name, value in step_pbd.read_state(sim).items():
        assert_array_equal(value[~enabled], original[name][~enabled])
    assert_array_equal(sim.read('time')['time'], 1)
    assert_array_equal(coupled.read_state(sim)['old_valid'][~enabled], False)
    assert_array_equal(sim.read('qpos')['qpos'][~enabled, :3], [[.375, .125, 0.]])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
def test_shared_node_two_bodies(level):
    xml = '''<mujoco><option timestep="0.5" gravity="0 0 0"/>
    <worldbody><body pos="1 0 0"><freejoint/><geom size=".1" mass="1"/></body>
    <body pos="-1 0 0"><geom size=".1"/></body></worldbody></mujoco>'''
    sim = Sim(xml, 1, 'reference' if level == 'reference' else 'sim')
    links = dict(link_nodes=np.array([[12], [12]]), link_bodies=np.array([21, 33]), link_id=np.array([7, 8]),
                 generation=np.zeros((1, 2), int), weights=np.ones((1, 2, 1), np.float32),
                 local_anchor=np.zeros((1, 2, 3), np.float32), compliance=np.zeros((1, 2), np.float32),
                 constraint_valid=np.ones((1, 2), bool))
    position = np.array([[[.25, 0., 0.]]], np.float32)
    coupled.enable(sim, Plan((12,), mode='distance'), bodies=[2, 1], rigid_id=[21, 33], iterations=1,
                   body_inv_mass=np.array([[0, 1]], np.float32), inv_inertia=np.zeros((1, 2, 3, 3), np.float32),
                   body_valid=np.ones((1, 2), bool), links=links, position=position, velocity=np.zeros_like(position),
                   acceleration=np.zeros_like(position), inv_mass=np.ones((1, 1), np.float32),
                   valid=np.ones((1, 1), bool), families={})
    sim.step()
    actual = coupled.read_state(sim)
    errors = Errors(np.float32)
    errors.check('ordered changes', actual['delta_multiplier'][0, 0, :, 0], np.array([-1.25, 1.]))
    errors.check('node endpoint', actual['position'], np.zeros_like(position))
    errors.check('body endpoint', actual['xpos'][0, :, 0], np.array([-1., 0.]))
    errors.check('reactions', actual['body_impulse'][0, :, 0], np.array([2.5, -2.]))
    errors.check('support', actual['support_impulse'][0, :, 0], np.array([-2.5, 0.]))
    errors.check('projected once', actual['qfrc_coupling'][0], np.array([-4., 0., 0., 0., 0., 0.]))
    assert_array_equal(actual['source_body_id'], [[-1, 1]])
    errors.check('rigid velocity', sim.read('qvel')['qvel'][0], np.array([-2., 0., 0., 0., 0., 0.]))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
def test_uncoupled_plan(level):
    sim = Sim(XML, 1, 'reference' if level == 'reference' else 'sim')
    sim.write(qvel=np.array([[.5, 0, 0, 0, 0, 0]], np.float32))
    sim.step()
    names = [item['segment'] for item in launcher.last_run()['steps']]
    assert names.count('integrate_euler') == 1 and 'pbd_rigid_step' not in names
    assert_array_equal(sim.read('qpos')['qpos'][0, :3], [.25, 0, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
def test_duplicate_source_is_atomic(level):
    sim, _, body = _start('reference' if level == 'reference' else 'sim', 1, False, 2)
    links = _links(body, 1, 2)
    links['link_id'][0] = links['link_id'][1]
    with pytest.raises(ValueError, match='unique link IDs'):
        coupled.set_links(sim, **links)
    assert_array_equal(sim.read('time')['time'], 0)
    sim.step()
    assert_array_equal(coupled.read_state(sim)['old_link_id'][0], _links(body, 0, 2)['link_id'])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
def test_material_change_and_release(level):
    sim, edges, body = _start('reference' if level == 'reference' else 'sim', 7, False, 2)
    sim.step()
    links = _links(body, 0, 2)
    links['weights'][0, 0] = [.5, .5]
    links['local_anchor'][1, 0, 1] += .125
    links['compliance'][2, 0] *= 2
    links['constraint_valid'][3, 0] = False
    links['generation'][4, 0] += 1
    coupled.set_links(sim, **links)
    distance = edges['constraint_valid'].copy()
    distance[::2, 0] = False
    step_pbd.set_activity(sim, distance=distance)
    sim.step()
    actual = coupled.read_state(sim)
    assert_array_equal(actual['claimed_slot'][:, 0], [-1] * 5 + [0, 0])
    assert_array_equal(actual['previous_multiplier'][:5, 0], 0)
    assert_array_equal(actual['claimed_slot'][:, 1], 1)
    assert_array_equal(actual['nodes']['history_valid'][::2, 0], False)
    assert_array_equal(actual['nodes']['initial_multiplier'][::2, 0], 0)
    assert_array_equal(actual['delta_multiplier'][3, :, 0], 0)
    assert_array_equal(actual['point_velocity'][3, 0], 0)
    coupled.set_links(sim, **_links(body, 0, 2))
    step_pbd.set_activity(sim, distance=edges['constraint_valid'])
    sim.step()
    restored = coupled.read_state(sim)
    assert_array_equal(restored['claimed_slot'][3], [-1, 1])
    assert_array_equal(restored['nodes']['claimed_slot'][::2, 0], -1)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['lost_link', 'claim', 'double_load', 'advance'])
def test_reference_rejects_fault(fault, monkeypatch):
    sim, edges, body = _start('reference', 7, False, 2)
    _verify(_observe(sim, edges, body, 2, 0))
    original = coupled._joint

    def corrupt(model, config, data, free, *args):
        outputs = original(model, config, data, free, *args)
        if fault == 'lost_link':
            outputs['delta_multiplier'][:, :, 1] = 0
        elif fault == 'claim':
            outputs['claimed_slot'][:, 0] = 0
        elif fault == 'double_load':
            outputs['body_impulse'] *= 2
        else:
            free.qpos[:, :3] += STEP * free.qvel[:, :3]
        return outputs

    monkeypatch.setattr(coupled, '_joint', corrupt)
    record = _observe(sim, edges, body, 2, 1)
    with pytest.raises(AssertionError):
        _verify(record)


@pytest.mark.simulator
def test_nki_missing_projection(monkeypatch):
    from neuron_sim.runtime import conv as _conv

    original = _conv.Kernel.simulate_batch

    def omit(kernel, *args):
        outputs = original(kernel, *args)
        if kernel.segment == 'pbd_rigid_exchange_sweep':
            outputs[kernel.writes.index('delta_multiplier')][:, :, 1] = 0
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', omit)
    sim, edges, body = _start('sim', 1, False, 2)
    record = _observe(sim, edges, body, 2, 0)
    with pytest.raises(AssertionError, match='residual'):
        _verify(record)


@pytest.fixture(scope='module')
def programs():
    return {}


@pytest.fixture
def compiled_steps(tmp_path_factory, programs, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    original = _conv.Kernel.simulate_batch
    launched = []
    active = False

    def execute(kernel, *args):
        if not active:
            return original(kernel, *args)
        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        physical = copy(kernel)
        physical.reads = tuple(signature(kernel.function).parameters)[:len(args)]
        physical.writes = kernel.output_names or kernel.writes
        key = kernel.segment, kernel.shapes, kernel.sbuf_peak
        folder = programs.get(key) or tmp_path_factory.mktemp(kernel.segment)
        outputs = _launch(programs, key, physical, args, folder)
        assert len(outputs) == len(physical.writes)
        launched.append(kernel.segment)
        return outputs

    original_step = coupled._step

    def integrated(*args):
        nonlocal active
        active = True
        try:
            return original_step(*args)
        finally:
            active = False

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', execute)
    monkeypatch.setattr(coupled, '_step', integrated)
    return launched


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count,locked,number,frames', [(129, 'mixed', 2, 2), (7, False, 2, 3),
                                                       (1, True, 2, 1), (3, False, 1, 2)])
def test_trn2_replay(compiled_steps, count, locked, number, frames):
    sim, edges, body = _start('sim', count, locked, number)
    for frame in range(frames):
        _verify(_observe(sim, edges, body, number, frame, compiled=True))
    assert len(compiled_steps) == 10 * frames * ((count + 127) // 128)
