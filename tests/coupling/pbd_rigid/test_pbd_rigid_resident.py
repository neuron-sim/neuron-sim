"""Exercise the declared device stages against independent distance and eccentric-body solves."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader, step_extension
from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports
from neuron_sim.pbd.core import pbd_step_state as step
from tests.support.cases import pbd_reaction_reference as ref
from tests.coupling.pbd_rigid.test_pbd_reaction_reference import Errors, _balance, _body_input, _scene
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch


@pytest.fixture(scope='module')
def programs():
    return {}


def _snapshot(runner, batch):
    return {name[3:]: getattr(batch, name).copy() for name in runner.plan.outputs}


def _frame(state, edges, body):
    topology = step.Plan(body['node_id'], edges['endpoints'], mode='frame', iterations=edges['iterations'],
                         warm_start=True)
    family = tuple(edges[key] for key in ('constraint_id', 'rest_length', 'compliance', 'constraint_valid'))
    current = step.bind(topology, edges['timestep'], state['position'], state['velocity'], edges['acceleration'],
                        edges['inv_mass'], edges['valid'], {'distance': family})
    fields = _body_input(body, state, state['position'])
    args = {name: value for name, value in fields.items() if name not in (
        'timestep', 'position', 'predicted_position', 'valid', 'inv_mass', 'bindings', 'body_id', 'node_id')}
    ports = pbd_rigid_ports.bind_joint(current, state['position'], link_nodes=body['node_id'][body['bindings']],
                                       link_bodies=body['rigid_id'][body['body_id']], **args)
    return current, ports, fields


def _expected(edges, fields, state, before):
    count = len(state['position'])
    claims = np.full(edges['constraint_valid'].shape, -1, np.int32)
    seed = np.zeros_like(claims, float)
    for slot, key in enumerate(edges['constraint_id']):
        for old in range(claims.shape[1]):
            match = ((before['distance_old_constraint_id'][:, old, 0] == key)
                     & before['distance_old_valid'][:, old, 0].astype(bool) & edges['constraint_valid'][:, slot]
                     & (before['distance_old_rest_length'][:, old, 0] == edges['rest_length'][:, slot])
                     & (np.sort(before['distance_old_endpoints'][:, old]) == np.sort(edges['endpoints'][slot])).all(1))
            claims[match, slot] = old
            ratio = float(edges['timestep']) / before['distance_old_timestep'][match, 0, 0].astype(float)
            seed[match, slot] = (before['distance_old_multiplier'][match, old, 0] * ratio**2
                                 * before['distance_old_compliance'][match, old, 0] / edges['compliance'][match, slot])
    # Half the force-preserving seed, over the most claimed rows at a movable node of the row (the seed moves
    # every row at once; see pbd_frame_history).
    hits = np.zeros(edges['inv_mass'].shape)
    for slot, pair in enumerate(edges['endpoints']):
        hits[:, pair] += (claims[:, slot] >= 0)[:, None]
    hits *= edges['valid'] & (edges['inv_mass'] > 0)
    seed *= .5 / np.maximum(hits[:, edges['endpoints']].max(axis=-1), 1)
    distance = list(ref.distance(dict(edges, position=state['position'], velocity=state['velocity']), seed))[-1]
    result = ref.exchange(dict(fields, predicted_position=distance['position']))
    previous = np.zeros((count, 2, 3), np.float32)
    slots = np.full((count, 2), -1, np.int32)
    records = []
    for row, identity in enumerate(fields['link_id']):
        nodes = fields['node_id'][fields['bindings'][row]]
        parts = [np.full(count, identity), fields['generation'][:, row], np.full(count, fields['rigid_id'][0])]
        columns = []
        for index in np.argsort(nodes):
            parts.append(np.full(count, nodes[index]))
        for index, part in enumerate(parts):
            columns.extend([(part >> shift) & 65535 for shift in range(0, 64, 16)])
            if index >= 3:
                columns.append(fields['weights'][:, row, np.argsort(nodes)[index - 3]])
        key = np.column_stack([*columns, fields['local_anchor'][:, row], fields['compliance'][:, row]])
        records.append(np.column_stack([key, result['solved'][:, row], result['multiplier'][:, row]]))
        for old in range(2):
            record = before['old'][:, old]
            keep = (record[:, :-4] == key).all(1) & (record[:, -4] == 1) & result['solved'][:, row]
            slots[keep, row] = old
            previous[keep, row] = record[keep, -3:]
    return distance, claims, seed, result, slots, previous, np.stack(records, axis=1)


def _check(errors, enabled, edges, fields, state, before, after):
    distance, claims, seed, result, slots, previous, records = _expected(edges, fields, state, before)
    for name, value in after.items():
        assert value[~enabled].tobytes() == before[name][~enabled].tobytes(), name

    def check(name, target, exact=False):
        actual = after[name].reshape(target.shape)[enabled]
        if exact:
            assert actual.tobytes() == target[enabled].astype(actual.dtype).tobytes(), name
        else:
            errors.check(name, actual, target[enabled])

    check('distance_claimed_slot', claims, True)
    check('distance_initial_multiplier', seed)
    check('distance_old_multiplier', distance['multiplier'])
    check('distance_old_valid', distance['valid'], True)
    check('distance_predicted_position', distance['predicted_position'])
    check('distance_projected_position', distance['position'])
    for key in ('rest_length', 'compliance', 'endpoints', 'timestep'):
        name = 'distance_old_' + key
        check(name, np.broadcast_to(edges[key], after[name].shape if key in ('endpoints', 'timestep')
                                    else edges[key].shape), True)
    ids = after['distance_old_constraint_id']
    np.testing.assert_array_equal(ids[enabled, :, 0], np.broadcast_to(edges['constraint_id'], ids.shape[:2])[enabled])
    assert not ids[enabled, :, 1:].any()
    check('claimed_slot', slots, True)
    check('previous_multiplier', previous, True)
    check('active', fields['constraint_valid'], True)
    check('solved', result['solved'], True)
    check('old', records)
    np.testing.assert_array_equal(after['old'][enabled, :, :-3], records[enabled, :, :-3])
    np.testing.assert_array_equal(after['old'][enabled, :, -3:], after['multiplier'][enabled])
    for name in ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega', 'material_anchor', 'rigid_anchor',
                 'multiplier'):
        check(name, result[name])
    fixed = enabled[:, None] & (fields['inv_mass'] == 0)
    assert after['position'][fixed].tobytes() == state['position'][fixed].tobytes()
    assert not after['velocity'][fixed].any()
    locked = enabled & (fields['body_inv_mass'][:, 0] == 0)
    for key in ('xpos', 'xquat'):
        assert after[key][locked].tobytes() == state[key][locked].tobytes()
    for key in ('omega', 'body_velocity'):
        assert not after[key][locked].any()
    solved = enabled[:, None] & result['solved']
    for index in range(fields['iterations']):
        for name in ('response', 'delta_multiplier', 'correction', 'translation', 'rotation'):
            check(f'{name}_{index}', result[name][:, index])
        check(f'multiplier_{index}', result['multiplier_history'][:, index])
        check(f'no_response_{index}', ~result['solved'], True)
        delta = after[f'delta_multiplier_{index}']
        assert not delta[enabled[:, None] & ~result['solved']].any()
        if solved.any():
            errors.solve(result['system'][:, index][solved], result['rhs'][:, index][solved],
                         delta[solved], result['delta_multiplier'][:, index][solved])
    data = {key: fields[key][enabled] for key in ('position', 'inv_mass', 'body_inv_mass', 'predicted_xquat',
                                                  'xquat', 'local_anchor', 'weights', 'predicted_xpos', 'xpos',
                                                  'inv_inertia')}
    data.update(timestep=fields['timestep'], iterations=fields['iterations'], bindings=fields['bindings'],
                predicted_position=distance['position'][enabled])
    motion = SimpleNamespace(**{key: after[key][enabled] for key in ('position', 'velocity', 'body_velocity', 'omega')})
    for key in ('delta_multiplier', 'rotation'):
        setattr(motion, key, np.stack([after[f'{key}_{index}'][enabled] for index in range(fields['iterations'])], 1))
    _balance(data, motion, {key: result[key][enabled] for key in ('impulse', 'angular_impulse')}, errors)


def _trajectory(errors, enabled, edges, body, independent, previous, before, after):
    fields = _body_input(body, independent, independent['position'])
    history = dict(before, distance_old_multiplier=previous)
    distance, _, _, result, *_ = _expected(edges, fields, independent, history)
    previous[enabled, :, 0] = distance['multiplier'][enabled]
    for name, values in independent.items():
        values[enabled] = result[name][enabled]
        errors.measure('trajectory', after[name] - values, 1 + abs(values), enforce=False)


@pytest.mark.simulator
def test_model_isolation():
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident

    count = 7
    current, ports, _ = _frame(*next(_scene(count, np.float32, False)))
    base = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))

    def bind_model():
        runner = resident.build(current.plan, ports.spec)
        model = step_extension.with_extensions(base, runner.extension)
        initial = runner.inputs(current, ports, np.ones(count, bool), initial=True)
        batch = launcher.bind_batch(model, loader.make_data(model, count, np.float32), **initial)
        return runner, model, batch

    runner, _, batch = bind_model()
    other, other_model, other_batch = bind_model()
    assert runner.extension == other.extension
    for name in runner.plan.inputs:
        assert not np.shares_memory(getattr(batch, name), getattr(other_batch, name)), name
    with pytest.raises(ValueError, match='wrong resident model'):
        runner.program(other_model)
    with pytest.raises(ValueError, match='wrong resident model'):
        runner.run(other_batch, pytest.fail)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['shared', 'fixed', 'mixed', 'reorder', 'warm', 'generation', 'paused', 'tail',
                                  'reconnect', 'material'])
def test_resident(level, case, programs, tmp_path_factory):
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    count = {'shared': 1, 'tail': 129}.get(case, 7)
    state, edges, body = next(_scene(count, np.float32, 'mixed' if case == 'fixed' else False))
    edges['iterations'] = body['iterations'] = 2
    for key in ('endpoints', 'constraint_id'):
        edges[key] = edges[key][:2]
    for key in ('rest_length', 'compliance', 'constraint_valid'):
        edges[key] = edges[key][:, :2].copy()
    body['link_id'] += 2**42
    if case == 'mixed':
        edges['valid'][1::3, 2] = False
        state['position'][1::3, 2] = 0
    independent = {name: value.astype(float) for name, value in state.items()}
    previous = np.zeros((count, 2, 1))
    errors = Errors(np.float32)
    base = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    batch = None
    frames = 1 if case in ('shared', 'fixed', 'mixed', 'tail') else 3 if case in ('warm', 'paused', 'reconnect') else 2
    for index in range(frames):
        enabled = np.ones(count, bool)
        if case in ('mixed', 'tail'):
            body['constraint_valid'][::3, 1] = False
            edges['constraint_valid'][1::3, 0] = False
            enabled[2::5] = False
        if index == 1 and case == 'paused':
            enabled[::2] = False
        if case == 'reconnect':
            body['constraint_valid'][::2, 0] = index != 1
            edges['constraint_valid'][::2, 1] = index != 1
        if index and case == 'generation':
            body['generation'][::2, 1] += 2**40
        if index and case == 'material':
            body['local_anchor'][::2, 0, 1] += .125
            edges['rest_length'][1::2, 0] += .125
        if index and case == 'reorder':
            edges['endpoints'] = edges['endpoints'][::-1, ::-1]
            edges['constraint_id'] = edges['constraint_id'][::-1]
            for key in ('rest_length', 'compliance', 'constraint_valid'):
                edges[key] = edges[key][:, ::-1]
            for key in ('bindings', 'link_id', 'body_id'):
                body[key] = body[key][::-1]
            for key in ('weights', 'local_anchor', 'generation', 'constraint_valid', 'compliance'):
                body[key] = body[key][:, ::-1]
            body['bindings'] = body['bindings'][:, ::-1]
            body['weights'] = body['weights'][:, :, ::-1]
        if index and case == 'warm':
            edges['timestep'] = body['timestep'] = np.float32(.625 if index == 1 else .375)
            edges['compliance'] *= np.float32(1.25)
        current, ports, fields = _frame(state, edges, body)
        if batch is None:
            runner = resident.build(current.plan, ports.spec)
            model = step_extension.with_extensions(base, runner.extension)
            program = runner.program(model)
            assert program.commits == runner.plan.outputs
            assert len(set(program.commits.values())) == len(program.commits)
            assert [leaf.path for leaf in program.steps[:6]] == [
                'distance', 'initialize', 'sweep_0', 'sweep_1', 'recover', 'snapshot']
            assert program.steps[2].kernel is program.steps[3].kernel
            with pytest.raises(ValueError, match='wrong resident model'):
                runner.program(base)
            assert not step_extension.declarations(base)
            assert not layout.table(base).keys() & runner.plan.inputs.keys()
            initial = runner.inputs(current, ports, enabled, initial=True)
            batch = launcher.bind_batch(model, loader.make_data(model, count, np.float32), **initial)
            for name in runner.plan.outputs.keys() - initial.keys():
                getattr(batch, name)[~enabled] = 17
                if name[3:] in independent:
                    independent[name[3:]][~enabled] = 17
        else:
            if case == 'reorder':
                runner = runner.with_distance(edges['endpoints'])
            refresh = runner.inputs(current, ports, enabled)
            assert not refresh.keys() & runner.plan.outputs.keys()
            for name, value in refresh.items():
                getattr(batch, name)[:] = value

        before = _snapshot(runner, batch)
        if level == 'nki':
            with _testing.simulator_only():
                runner.simulate(batch)
        else:
            def launch(leaf, *args, topology=current.plan):
                static = topology if leaf.segment == 'pbd_frame_history' else None
                key = (leaf.segment, leaf.shapes, leaf.dtypes, static)
                folder = programs.get(key) or tmp_path_factory.mktemp(leaf.segment)
                assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
                return _launch(programs, key, leaf, args, folder)

            runner.run(batch, launch)
        after = _snapshot(runner, batch)
        active_edges = edges['constraint_valid'] & edges['valid'][:, edges['endpoints']].all(-1)
        active_links = body['constraint_valid'] & body['valid'][:, body['bindings']].all(-1)
        expected_edges = dict(edges, constraint_valid=active_edges)
        _check(errors, enabled, expected_edges, dict(fields, constraint_valid=active_links), state, before, after)
        _trajectory(errors, enabled, expected_edges, dict(body, constraint_valid=active_links), independent, previous,
                    before, after)
        state = {name: after[name] for name in state}
