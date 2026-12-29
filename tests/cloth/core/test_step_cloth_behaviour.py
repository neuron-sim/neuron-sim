"""Exercise the public rigid + cloth schedule with both leaf executors."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.runtime import launcher, step_extension
from neuron_sim.cloth.core import step_cloth
from neuron_sim.cloth.core.cloth_step_entry import reference as entry_reference
from neuron_sim.sim import Sim
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.cloth.core.test_cloth_step_entry import AIR, DT, LIMIT, MODULI, PLAIN, _mixed_reference, _plain_reference
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled

pytestmark = pytest.mark.simulator

XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''
SEGMENT = entry_reference.BINDING.segment


def leaves(model):
    """The kernels the simulator launches for one cloth step of ``model``, per batch of 128 environments: the
    leaves of the resident cloth program (``cloth_step_entry.build``)."""
    return [name for name, present in (('cloth_faces', model.nface), ('cloth_history', model.nhinge or model.nseam),
                                       ('cloth_sums', model.nface), ('cloth_nodes', True)) if present]


def _run(model, initial, launch, steps, **parameters):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    sim = Sim(XML, initial.nenv, 'sim')
    velocity = np.arange(1, initial.nenv + 1, dtype=np.float32)[:, None] / 8
    sim.write(qvel=velocity)
    step_cloth.enable(sim, model, initial, **parameters)
    sim.forward()
    assert SEGMENT not in [record['segment'] for record in launcher.last_run()['steps']]
    sim.step(0)
    frames = [initial]
    for name, value in step_extension.read_state(sim).items():
        equal(value, getattr(initial, name), strict=True)
    original = _conv.Kernel.simulate_batch
    calls = []
    names = leaves(model)
    batches = (initial.nenv + 127) // 128

    def execute(program, *args):
        if program.segment not in names:
            return original(program, *args)
        calls.append(program.segment)
        with patch.object(_conv.Kernel, 'simulate_batch', original):
            return launch(program, *args)

    elapsed = 0
    for count in steps:
        with patch.object(_conv.Kernel, 'simulate_batch', execute), simulator_only():
            sim.step(count)
        elapsed += count
        records = launcher.last_run()['steps']
        indices = [index for index, record in enumerate(records) if record['segment'] == SEGMENT]
        assert len(indices) == count and indices[-1] == len(records) - 1
        for index in indices:
            assert records[index - 1]['segment'] == 'integrate_euler'
            assert records[index]['kernel_module'] == ops.label('cloth_step_entry', 'kernel')
            assert [leaf['kernel'] for leaf in records[index]['steps']] == [
                name for name in names for _ in range(batches)]
        assert len(calls) == elapsed * batches * len(names)
        rigid = sim.read('time', 'qpos', 'qvel')
        equal(rigid['time'], DT * elapsed)
        equal(rigid['qpos'], velocity * DT * elapsed)
        equal(rigid['qvel'], velocity)
        frames.append(model.data_class(initial.nenv, np.float32, **step_extension.read_state(sim)))
    return model, frames


def _compare(actual, expected, *, trajectory=False):
    worst = (0., '', 0.)
    for name in state.STATE + state.SCRATCH:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        if name not in (*state.SCRATCH, 'position', 'velocity', 'rest_angle', 'seam_damage') or not value.size:
            if not trajectory:
                equal(value, target, strict=True, err_msg=name)
            continue
        error = abs(value.astype(float) - target)
        ratio = error / (LIMIT * (1 + abs(target.astype(float))))
        if not trajectory:
            assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, (float(ratio.max()), name, float(error.max())))
    if not trajectory:
        equal(actual.position[expected.fixed], expected.position[expected.fixed], strict=True)
        equal(actual.velocity[expected.fixed], expected.velocity[expected.fixed], strict=True)
        equal(actual.reaction[~expected.fixed], 0.)
        equal(actual.bending_force[~expected.active], 0.)
        equal(actual.point_force[~expected.seam_active], 0.)


@pytest.fixture(scope='module')
def strip(launch):
    model = state.bind(binding(np.float32))
    ids = np.arange(129)
    initial = shuffled(model.binding, ids, masks(ids + 1), 341)
    initial.position[-1, 0, 1] += .125
    initial.velocity[-1, 1, 2] -= .25
    return _run(model, state.pack(model, initial), launch, [1, 1], damping=.125, crease=CREASE, seam=SEAM,
                **AIR, **MODULI)


@pytest.fixture(scope='module')
def panel(launch):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
    model = state.bind(cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2], [1, 0, 3]]), 1., 2., 4,
                                  fixed=[True, False, True, False]))
    initial = cloth.create(model.binding, np.arange(7))
    initial.position[:, 1, 0] += np.arange(1, 8) / 32
    initial.position[:, 3, 2] = np.linspace(-.5, .5, 7)
    initial.velocity[:, :, 1] = [.5, -.25, .375, .75]
    return _run(model, state.pack(model, initial), launch, [1, 1, 1], **PLAIN)


@pytest.mark.parametrize('scene', ['strip', 'panel'])
def test_continuous(request, scene, launch):
    model, frames = request.getfixturevalue(scene)
    reference = _mixed_reference if scene == 'strip' else _plain_reference
    independent = frames[0]
    for before, after in zip(frames[:-1], frames[1:], strict=True):
        _compare(after, reference(model, before))
        independent = reference(model, independent)
        _compare(after, independent, trajectory=True)


def test_shared_nodes(panel):
    _, frames = panel
    for before, after in zip(frames[:-1], frames[1:], strict=True):
        assert after.triangle_force[:, 0, 1].any() and after.triangle_force[:, 1, 0].any()
        assert after.bending_force.any()
        assert (after.position[:, 1] != before.position[:, 1]).any()
        shared = (after.triangle_force[:, 0, 1] + after.triangle_force[:, 1, 0]
                  + after.bending_force[:, 0, 1] - PLAIN['damping'] * before.velocity[:, 1])
        assert (abs(after.total_force[:, 1] - shared) <= LIMIT * (1 + abs(shared))).all()


def test_fixed_ends(panel):
    _, frames = panel
    fixed = frames[0].fixed
    for frame in frames[1:]:
        equal(frame.position[fixed], frames[0].position[fixed], strict=True)
        equal(frame.velocity[fixed], 0.)
        equal(frame.reaction[fixed], -frame.total_force[fixed], strict=True)
        equal(frame.reaction[~fixed], 0.)
        assert frame.reaction.any()


def test_deformation_not_initial(panel):
    model, (initial, first, second, _) = panel
    stale = _plain_reference(model, first.replace(position=initial.position))
    expected = _plain_reference(model, first)
    _compare(second, expected)
    with pytest.raises(AssertionError, match='triangle_force'):
        _compare(second.replace(triangle_force=stale.triangle_force), expected)


def test_seam_failure(strip):
    _, (initial, first, second) = strip
    failed = initial.seam_active & ~first.seam_active
    assert failed.any() and first.seam_active.any()
    equal(first.seam_damage[failed], 1.)
    equal(second.seam_active[failed], False)
    equal(second.seam_damage[~first.seam_active], first.seam_damage[~first.seam_active], strict=True)
    equal(second.point_force[~first.seam_active], 0.)


def test_crease_handoff(strip):
    model, (initial, first, second) = strip
    assert (first.rest_angle != initial.rest_angle).any()
    equal(second.rest_angle[~initial.active], initial.rest_angle[~initial.active], strict=True)
    equal(second.bending_force[~initial.active], 0.)
    stale = _mixed_reference(model, first.replace(rest_angle=initial.rest_angle))
    with pytest.raises(AssertionError, match='bending_force'):
        _compare(second.replace(bending_force=stale.bending_force), _mixed_reference(model, first))


def test_dynamic_slots(strip):
    model, frames = strip
    initial = frames[0]
    assert initial.count.min() == 6 and initial.count.max() == model.nnode
    assert np.unique(initial.faces, axis=0).shape[0] > 1
    spare = np.arange(model.nnode) >= initial.count[:, None]
    for frame in frames[1:]:
        for name in state.IDENTITY:
            equal(getattr(frame, name), getattr(initial, name), strict=True)
        equal(frame.position[spare], initial.position[spare], strict=True)
        equal(frame.velocity[spare], initial.velocity[spare], strict=True)
        equal(frame.total_force[spare], 0.)


def test_tail_batch(strip):
    model, frames = strip

    def tail(data):
        arrays = {name: getattr(data, name)[-1:] for name in state.STATE + state.SCRATCH}
        return model.data_class(1, data.dtype, **arrays)

    for before, after in zip(frames[:-1], frames[1:], strict=True):
        _compare(tail(after), _mixed_reference(model, tail(before)))


def test_no_faces_multistep(launch):
    points = np.eye(3, dtype=np.float32)
    model = state.bind(cloth.bind(points, points / 8, np.empty((0, 3), int), 1., 1., 3))
    initial = state.pack(model, cloth.create(model.binding, [17]))
    _, (_, result) = _run(model, initial, launch, [3])
    _compare(result, initial.replace(position=initial.position + 3 * DT * initial.velocity))
    equal(result.total_force, 0.)
    assert not result.triangle_force.size and not result.seam_active.size


def test_disabled(launch):
    from tests.support.kernel_contract_checks import simulator_only

    sim = Sim(XML, 1, 'sim')
    sim.write(qvel=np.array([[.125]], np.float32))
    with simulator_only():
        sim.step(2)
    assert not step_extension.read_state(sim)
    assert SEGMENT not in [record['segment'] for record in launcher.last_run()['steps']]
    equal(sim.read('qpos')['qpos'], 2 * DT * .125)
