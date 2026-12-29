"""Replay the resident SSA edges, with independent histories on the reference path.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.cloth.core.cloth_full_step.reference import _membrane
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance
from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as numpy_ref
from neuron_sim.runtime import launcher, step_extension
from neuron_sim.sim import Sim
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.support.cases import cloth_attachment_reference

LIMIT = 16 * np.finfo(np.float32).eps
SEAM = dict(stiffness=1.5, damping=0., strength=.5, rate=.25, dt=cloth_attachment_reference.DT)


@pytest.fixture(scope='module')
def setup():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as joint

    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
    mesh = cloth.bind(points, points / 8, cloth_attachment_reference.FACES, .5, 1, 6,
                      seam_sides=cloth_attachment_reference.SIDES, coordinate=cloth_attachment_reference.COORDINATE)
    model = state.bind(mesh)
    declaration = joint.extension(model, 2, 3)
    exchange = ports.extension(model, 2, 3, segment=joint.BINDING.segment)
    assert declaration.state[:len(exchange.state)] == exchange.state
    base = step_extension.with_extensions(Sim('<mujoco/>')._model, declaration)
    plan = joint.build(model, 2, 3)
    program = joint.program(base, plan)
    return model, base, program


def _execute(program, data, launch):
    results = {name: np.empty_like(getattr(data, name)) for name in program.commits}
    for start in range(0, data.nenv, 128):
        rows = np.arange(start, start + 128)
        valid = min(128, data.nenv - start)
        rows[valid:] = 0
        values = {name: getattr(data, name)[rows] for name in program.specs.keys() - program.slots.keys()}
        for leaf in program.steps:
            kernel = leaf.kernel
            args = [np.ascontiguousarray(values[leaf.inputs[name]], dtype=dtype).reshape(shape)
                    for name, shape, dtype in zip(kernel.input_names or kernel.reads, kernel.shapes,
                                                  kernel.dtypes, strict=True)]
            outputs = launch(kernel, *args)
            for name, value in zip(kernel.output_names or kernel.writes, outputs, strict=True):
                key = leaf.outputs[name]
                spec = program.specs[key]
                assert value.dtype == spec.dtype and value.nbytes == spec.size
                values[key] = value.reshape(128, *spec.shape)
        for name, key in program.commits.items():
            results[name][start:start + valid] = values[key][:valid]
    return data.replace(**results)


def _check(actual, expected, names, *, trajectory=False):
    worst = (0., '', 0.)
    for name in names:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype != np.float32:
            equal(got, want, strict=True, err_msg=name)
        else:
            error = abs(got.astype(float) - want)
            ratio = error / (LIMIT * (1 + abs(want.astype(float))))
            assert ratio.max() <= 1, (name, ratio.max(), error.max())
            worst = max(worst, (float(ratio.max()), name, float(error.max())))


def _reference(model, data, snapshot, seam):
    position, velocity = data.cloth_position, data.cloth_velocity
    stitch = advance(position, velocity, data.cloth_seam_edges[0], cloth_attachment_reference.COORDINATE,
                     damage=data.cloth_seam_damage, active=data.cloth_seam_active, **seam)
    active = data.cloth_seam_active & ~stitch.failed
    current = snapshot.replace(position=position, velocity=velocity, seam_active=active)
    inputs = dict(ports.inputs(data), seam_active=active)
    loads, internal, _ = cloth_attachment_reference.reference(current, inputs)
    independent = internal * (1 - stitch.damage[:, :, None])
    assert np.all(abs(independent - stitch.node_force) <= LIMIT * (1 + abs(independent)))
    direct = numpy_ref.run(**inputs)
    for name, value in loads.items():
        if name == 'active_id':
            equal(value, direct.active_id)
        else:
            assert np.all(abs(value - getattr(direct, name)) <= LIMIT * (1 + abs(value)))
    faces = data.cloth_faces[0]
    corners = _membrane(model.reference[cloth_attachment_reference.FACES[data.cloth_face_id[0]]],
                        position[:, faces], 1., 1.)
    bend = np.zeros_like(data.cloth_bending_force)
    motion = cloth_node_step(faces, corners, data.cloth_hinges[0], bend,
                             stitch.node_force + loads['node_force'].astype(np.float32), data.cloth_mass,
                             position, velocity, data.cloth_fixed, position, cloth_attachment_reference.DT, .125)
    result = dict(cloth_seam_active=active, cloth_seam_damage=stitch.damage, cloth_point_force=stitch.point_force,
                  cloth_external_force=stitch.node_force, cloth_triangle_force=corners, cloth_bending_force=bend,
                  cloth_rest_angle=data.cloth_rest_angle)
    result.update({'cloth_' + name: value for name, value in motion._asdict().items()})
    result.update({'exchange_' + name: value for name, value in loads.items()})
    for name, value in result.items():
        old = getattr(data, name)
        updated = old.copy()
        updated[data.cloth_enabled] = value[data.cloth_enabled]
        result[name] = updated
    return data.replace(**result)


def _boundary(snapshot, inputs):
    rigid = dict(env_id=snapshot.env_id, **{name: inputs[name] for name in ('xpos', 'xquat', 'body_velocity', 'omega')})
    links = dict(env_id=snapshot.env_id, **{name: inputs[name] for name in numpy_ref.BINDING.reads[12:]})
    return rigid, links


def _event(data, broken, changes, case):
    active = data.cloth_seam_active & ~(broken & data.cloth_enabled)[:, None]
    if case == 'reclose':
        active = np.ones_like(active)
    if case == 'rebind':
        order = np.roll(np.arange(data.cloth_position.shape[1]), 2)
        changes = dict(changes, **{name: getattr(data, name)[:, order] for name in
                                  ('cloth_position', 'cloth_velocity', 'cloth_mass', 'cloth_fixed')})
    return data.replace(**changes, cloth_seam_active=active)


def _faults(program, before, expected, launch):
    def corrupt(kernel, *args):
        inputs = dict(zip(kernel.input_names or kernel.reads, args, strict=True))
        if kernel.segment == 'cloth_history':
            inputs['seam_damage'] = np.zeros_like(inputs['seam_damage'])
        if kernel.segment == 'resident_cloth_commit':
            inputs['new_exchange_active_id'] = inputs['exchange_active_id']
            inputs['new_exchange_body_force'] = 2 * inputs['new_exchange_body_force']
        return launch(kernel, *inputs.values())

    wrong = _execute(program, before, corrupt)
    for name in ('exchange_active_id', 'exchange_body_force', 'cloth_seam_damage'):
        with pytest.raises(AssertionError, match=name):
            _check(wrong, expected, (name,))


@pytest.mark.simulator
@pytest.mark.parametrize('case,size', [('seam', 1), ('detach', 7), ('both', 7), ('fixed', 7), ('shared', 1),
                                       ('rebind', 7), ('damage', 7), ('disabled', 7), ('mixed', 129),
                                       ('reclose', 7), ('empty', 1), ('face', 7)])
def test_two_frames(setup, launch, case, size):
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as joint

    model, base, program = setup
    frames = cloth_attachment_reference.trajectory(size, np.float32, False)
    snapshot, inputs = next(frames)
    snapshot = model.data_class(**vars(snapshot))
    snapshot.seam_damage.fill(.25)
    if case == 'reclose':
        snapshot.seam_active.fill(False)
    if case in ('fixed', 'mixed'):
        snapshot.fixed[::2, 0] = True
    seam = dict(SEAM, rate=128.) if case == 'damage' else SEAM
    bound = entry.bind(model, dt=cloth_attachment_reference.DT, damping=.125, seam=seam)
    initial = ports.pack(model, snapshot, *_boundary(snapshot, inputs))
    actual = launcher.bind_batch(base, Sim('<mujoco/>', nenv=size)._data, **initial, **joint.parameters(bound, size))
    actual.exchange_active_id.fill(222)
    actual.exchange_body_force.fill(-12)
    actual.cloth_reaction.fill(5)
    actual.cloth_total_force.fill(-3)
    if case in ('disabled', 'mixed'):
        actual.cloth_enabled[1::5] = False
    expected = actual
    for tick in range(2):
        if tick:
            _, inputs = next(frames)
            released = np.full(size, case in ('detach', 'both'))
            broken = np.full(size, case in ('seam', 'both'))
            if case in ('mixed', 'disabled'):
                released = np.arange(size) % 3 != 0
                broken = np.arange(size) % 3 != 1
            inputs['active'][:, 0] = ~released
            if case == 'empty':
                inputs['active'].fill(False)
            if case == 'face':
                inputs['face_active'][::2, 1] = False
            if case == 'rebind':
                snapshot = cloth_attachment_reference._reorder(snapshot)
                inputs['attachment_id'][:, 0] = 2**24 + 1
                inputs['attachment_face'][:, 0] = 1
                inputs['body'][:, 0] = 1
            if case == 'shared':
                inputs['body'][:] = 0
            boundary = ports.pack(model, snapshot, *_boundary(snapshot, inputs), face_active=inputs['face_active'])
            changes = {name: boundary[name] for name in ports.READS if name.startswith('exchange_')}
            if case == 'rebind':
                for name in ('cloth_node_id', 'cloth_face_id', 'cloth_faces', 'cloth_seam_edges'):
                    changes[name] = boundary[name]
            actual, expected = (_event(data, broken, changes, case) for data in (actual, expected))
        before = actual
        actual = _execute(program, actual, launch)
        replay = _reference(model, before, snapshot, seam)
        _check(actual, replay, program.commits)
        expected = _reference(model, expected, snapshot, seam) if tick else replay
        if tick:
            _check(actual, expected, program.commits, trajectory=True)
        for name in program.commits:
            equal(getattr(actual, name)[~actual.cloth_enabled], getattr(before, name)[~actual.cloth_enabled])
        equal(actual.cloth_position[actual.cloth_fixed], before.cloth_position[actual.cloth_fixed])
        if case == 'damage':
            assert not actual.cloth_seam_active.any()
            equal(actual.exchange_active_id[:, 2], -1)
        if tick and case == 'detach':
            assert actual.cloth_seam_active.all() and (actual.cloth_seam_damage > 0).all()
            equal(actual.exchange_active_id[:, 0], -1)
            _faults(program, before, replay, launch)
        if tick and case == 'empty':
            equal(actual.exchange_active_id, -1)
            for name in ports.WRITES[1:]:
                equal(getattr(actual, name), 0.)
        if tick and case == 'reclose':
            equal(actual.exchange_active_id[:, 2], 72)
            assert (actual.cloth_seam_damage >= .25).all()
        if tick and case == 'seam':
            equal(actual.exchange_active_id[:, 0], 41)
            equal(actual.exchange_active_id[:, 2], -1)
