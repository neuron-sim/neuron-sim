"""Run the resident handle swaps with NKI or compiled BIR as the execution backend.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.cloth.core.cloth_full_step.reference import _membrane
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from tests.cloth.core.test_step_cloth_behaviour import _compare
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.cloth.core.test_cloth_step_entry import AIR, DT, LIMIT, MODULI, PLAIN, _mixed_reference, _plain_reference
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled

FACE_FIELDS = tuple(key for key in state.STATE if 'face' in state.AXES[key])


class _Tensor:
    def __init__(self, ref, shape, dtype, name):
        self.tensor_ref = ref
        self.shape, self.dtype = shape, dtype
        self.array = ref.view(dtype).reshape(shape)

    @classmethod
    def from_numpy(cls, array, name, core_id):
        return cls(array.copy(), array.shape, array.dtype, name)

    def numpy(self):
        return self.array.copy()


class _Session:
    def __init__(self, launch):
        self.launch = launch

    def allocate_tensor(self, size, core_id, name):
        return np.full(size, 255, np.uint8)

    def execute(self, kernel, inputs, outputs):
        args = [inputs[key].view(dtype).reshape(shape) for key, dtype, shape in
                zip(kernel.input_names, kernel.dtypes, kernel.shapes, strict=True)]
        values = self.launch(kernel, *args)
        for name, value in zip(kernel.writes, values, strict=True):
            outputs[name].view(value.dtype).reshape(value.shape)[:] = value


def _compile(step, specs):
    return (SimpleNamespace(model_ref=step.kernel), {key: key for key in step.inputs},
            {key: key for key in step.outputs})


def _run(plan, initial, launch, controls, *, swap_faces=False):
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan

    session = _Session(launch)
    runtime = SimpleNamespace(NrtpyTensor=_Tensor)
    frames = [initial]
    with patch.object(_device, '_runtime', return_value=(runtime, session)), patch.object(
            _resident_plan, '_compile', _compile):
        bound = plan.upload(initial, controls[0])
        data = bound.data
        alternate = {}
        if swap_faces:
            for name in FACE_FIELDS:
                alternate[name] = [_Tensor.from_numpy(tensor.array[:, ::-1].copy(), name, 0)
                                   for tensor in data.tensors[name]]
        for frame, control in enumerate(controls):
            if frame == 1:
                data.tensors.update(alternate)
            if frame and not np.array_equal(control, controls[frame - 1]):
                for tensor in data.tensors['face_live']:
                    tensor.array[:] = control
            old = dict(data.tensors)
            with patch.object(_device, '_upload_batch', side_effect=AssertionError('unexpected upload')), patch.object(
                    _Tensor, 'numpy', side_effect=AssertionError('unexpected download')):
                launches = bound.run()
            assert [(item['path'], item['batch']) for item in launches] == [
                (stage, index) for stage in ('faces', 'history', 'sums', 'nodes') for index in range(bound.batches)]
            for name in old:
                assert (data.tensors[name] is not old[name]) == (name in plan.program.commits)
            fields = {key: _device.read_field(data, key) for key in state.STATE + state.SCRATCH}
            frames.append(plan.model.data_class(initial.nenv, np.float32, **fields))
    return frames


@pytest.fixture(scope='module')
def panel_plan():
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
    model = state.bind(cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2], [1, 0, 3]]), 1., 2., 4,
                                  fixed=[True, False, True, False]))
    return cloth_resident.build(entry.bind(model, dt=DT, **PLAIN))


def _panel(plan, size):
    initial = cloth.create(plan.model.binding, np.arange(size))
    initial.position[:, 1, 0] += np.arange(1, size + 1) / 32
    initial.position[:, 3, 2] = np.linspace(-.5, .5, size)
    initial.velocity[:, :, 1] = [.5, -.25, .375, .75]
    return state.pack(plan.model, initial)


@pytest.fixture(scope='module')
def panel(panel_plan, launch):
    return _run(panel_plan, _panel(panel_plan, 7), launch, [True] * 3)


@pytest.fixture(scope='module')
def strip(launch):
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    model = state.bind(binding(np.float32))
    plan = cloth_resident.build(entry.bind(model, dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI))
    ids = np.arange(129)
    initial = shuffled(model.binding, ids, masks(ids + 1), 341)
    initial.position[-1, 0, 1] += .125
    initial.velocity[-1, 1, 2] -= .25
    return plan, _run(plan, state.pack(model, initial), launch, [True] * 2)


def _replay(model, frames, reference):
    independent = frames[0]
    for before, after in zip(frames[:-1], frames[1:], strict=True):
        _compare(after, reference(model, before))
        independent = reference(model, independent)
        _compare(after, independent, trajectory=True)


@pytest.mark.simulator
def test_panel(panel, panel_plan):
    _replay(panel_plan.model, panel, _plain_reference)


@pytest.mark.simulator
def test_strip(strip):
    plan, frames = strip
    _replay(plan.model, frames, _mixed_reference)


@pytest.mark.simulator
def test_shared(panel):
    for before, after in zip(panel[:-1], panel[1:], strict=True):
        left, right = after.triangle_force[:, 0, 1], after.triangle_force[:, 1, 0]
        assert left.any() and right.any()
        expected = left + right + after.bending_force[:, 0, 1] - PLAIN['damping'] * before.velocity[:, 1]
        assert (abs(after.total_force[:, 1] - expected) <= LIMIT * (1 + abs(expected))).all()


@pytest.mark.simulator
def test_fixed(panel):
    fixed = panel[0].fixed
    for frame in panel[1:]:
        equal(frame.position[fixed], panel[0].position[fixed], strict=True)
        equal(frame.velocity[fixed], 0.)
        equal(frame.reaction[fixed], -frame.total_force[fixed], strict=True)
        assert frame.reaction.any()


@pytest.mark.simulator
def test_seam(strip):
    _, (initial, first, second) = strip
    failed = initial.seam_active & ~first.seam_active
    assert failed.any() and first.seam_active.any()
    equal(first.seam_damage[failed], 1.)
    equal(second.seam_active[failed], False)
    for frame in (first, second):
        equal(frame.point_force[failed], 0.)
    equal(second.seam_damage[~first.seam_active], first.seam_damage[~first.seam_active])


@pytest.mark.simulator
def test_crease(strip):
    _, (initial, first, second) = strip
    assert (first.rest_angle != initial.rest_angle).any()
    assert initial.active.any() and (~initial.active).any()
    equal(second.rest_angle[~initial.active], initial.rest_angle[~initial.active])
    equal(second.bending_force[~initial.active], 0.)


@pytest.mark.simulator
def test_tail(strip, launch):
    plan, frames = strip
    single = plan.model.data_class(1, np.float32, **{key: getattr(frames[0], key)[-1:]
                                                    for key in state.STATE + state.SCRATCH})
    isolated = _run(plan, single, launch, [True] * 2)
    for whole, last in zip(frames[1:], isolated[1:], strict=True):
        for name in state.STATE + state.SCRATCH:
            equal(getattr(whole, name)[-1:], getattr(last, name), strict=True)


@pytest.mark.simulator
def test_resident_face_slots(panel_plan, launch):
    initial, first, second = _run(panel_plan, _panel(panel_plan, 7), launch, [True, True], swap_faces=True)
    reordered = first.replace(**{key: getattr(first, key)[:, ::-1] for key in FACE_FIELDS})
    equal(first.faces, initial.faces)
    expected = _plain_reference(panel_plan.model, reordered)
    _compare(second, expected)
    stale = _plain_reference(panel_plan.model, first)
    with pytest.raises(AssertionError, match='triangle_force'):
        _compare(second.replace(triangle_force=stale.triangle_force), expected)


@pytest.mark.simulator
@pytest.mark.parametrize('live', [[True, False], [False, True], [False, False]])
def test_pause(panel_plan, launch, live):
    model = panel_plan.model
    initial, paused, resumed = _run(panel_plan, _panel(panel_plan, 1), launch, [live, True])
    faces = initial.faces[0]
    corners = _membrane(model.reference[faces], initial.position[:, faces], PLAIN['lame_lambda'], PLAIN['lame_mu'])
    corners[:, ~np.asarray(live)] = 0.
    bend = np.zeros_like(initial.bending_force)
    motion = cloth_node_step(faces, corners, initial.hinges[0], bend, initial.external_force, initial.mass,
                             initial.position, initial.velocity, initial.fixed, initial.position, DT, PLAIN['damping'])
    _compare(paused, initial.replace(**motion._asdict(), triangle_force=corners, bending_force=bend))
    equal(paused.triangle_force[:, ~np.asarray(live)], 0.)
    equal(paused.rest_angle, initial.rest_angle, strict=True)
    _compare(resumed, _plain_reference(model, paused))
    assert resumed.triangle_force[:, ~np.asarray(live)].any()


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['rest_angle', 'seam_damage', 'seam_active'])
def test_stale_history(strip, field):
    plan, (initial, first, second) = strip
    stale = first.replace(**{field: getattr(initial, field)})
    if field == 'seam_active':
        stale = stale.replace(seam_damage=initial.seam_damage)
    wrong = _mixed_reference(plan.model, stale)
    with pytest.raises(AssertionError):
        _compare(second, wrong)


@pytest.mark.simulator
def test_build_by_name_from_a_sim_model():
    """The model of a Sim with cloth attached builds the public resident plan of its cloth advance, the root
    that ``ns.ops.run('cloth_resident', model, data, device='trainium')`` runs."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from neuron_sim.runtime import resident_plan
    from tests.cloth.wiring.case import attached, panel as panel_case

    sim = attached(*panel_case())
    root = cloth_resident.build(sim._model)
    expected = entry.build_resident(sim._model)
    assert isinstance(root, resident_plan.Plan)
    assert root.inputs == expected.inputs and root.outputs == expected.outputs
    assert [stage.name for stage in root.steps] == [stage.name for stage in expected.steps]


def _run_applied(plan, initial, applied, launch):
    """One step of ``plan`` (built with ``applied=True``) from ``initial`` with ``cloth_applied_force`` ``applied``,
    through the resident handles as ``_run`` takes them; returns the stepped frame and the committed accumulator."""
    from neuron_sim.cloth.core.cloth_resident import APPLIED
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan

    runtime = SimpleNamespace(NrtpyTensor=_Tensor)
    with patch.object(_device, '_runtime', return_value=(runtime, _Session(launch))), patch.object(
            _resident_plan, '_compile', _compile):
        bound = plan.upload(initial, True, applied)
        old = dict(bound.data.tensors)
        bound.run()
        data = bound.data
        assert all((data.tensors[name] is not old[name]) == (name in plan.program.commits) for name in old)
        fields = {key: _device.read_field(data, key) for key in state.STATE + state.SCRATCH}
        return plan.model.data_class(initial.nenv, np.float32, **fields), _device.read_field(data, APPLIED)


def _wired_reference(material, initial, applied):
    """The wired host step of devices "cpu" and "simulator" for a cloth that keeps ``cloth_applied_force`` and
    selects no step variant (``cloth_step_entry.reference.run`` with that field the only step field)."""
    from types import MappingProxyType

    from neuron_sim.cloth.core.cloth_step_entry import reference as entry_reference
    from neuron_sim.cloth.wiring import _glue
    from neuron_sim.types import make_data_class

    names = state.STATE + state.SCRATCH
    wired = make_data_class((*names, _glue.APPLIED))
    data = wired(initial.nenv, np.float32, **{name: getattr(initial, name) for name in names},
                 cloth_applied_force=np.array(applied, np.float32))
    empty = MappingProxyType({})
    config = _glue.Config(empty, empty, None, empty, (_glue.APPLIED,), DT)
    model = SimpleNamespace(stat={entry_reference.BINDING.segment: material, _glue.CONFIG_KEY: config})
    result = entry_reference.run(model, data)
    stepped = material[0].data_class(initial.nenv, np.float32, **{name: getattr(result, name) for name in names})
    return stepped, getattr(result, _glue.APPLIED)


def _forces(initial, seed):
    """An added force on every node slot, the empty ones too (which the step must leave out)."""
    return np.random.default_rng(seed).uniform(-2, 2, initial.position.shape).astype(np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('scene', ['panel', 'strip'])
def test_applied_force(scene, launch):
    """The resident program with ``cloth_applied_force`` (the trainium form of a cloth with a load term) steps as
    the wired host step of the cpu and simulator devices: the force is added to the external force of the live node
    slots and the accumulator is committed as zero."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from neuron_sim.cloth.core.cloth_step_entry import host

    if scene == 'panel':
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
        model = state.bind(cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2], [1, 0, 3]]), 1., 2., 4,
                                      fixed=[True, False, True, False]))
        material = dict(dt=DT, **PLAIN)
        plan = cloth_resident.build(entry.bind(model, **material), applied=True)
        initial = _panel(plan, 7)
    else:
        model = state.bind(binding(np.float32))
        material = dict(dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)
        plan = cloth_resident.build(entry.bind(model, **material), applied=True)
        ids = np.arange(129)
        initial = state.pack(model, shuffled(model.binding, ids, masks(ids + 1), 341))
    applied = _forces(initial, 7)
    assert (initial.count < initial.position.shape[1]).any() or scene == 'panel'
    actual, committed = _run_applied(plan, initial, applied, launch)
    expected, zeroed = _wired_reference(host.bind_material(model, **material), initial, applied)
    _compare(actual, expected)
    equal(committed, 0.)
    equal(zeroed, 0.)
    unloaded, _ = _wired_reference(host.bind_material(model, **material), initial, np.zeros_like(applied))
    moving = ~initial.fixed & (np.arange(initial.position.shape[1]) < initial.count[:, None])
    assert not np.array_equal(actual.position[moving], unloaded.position[moving])


@pytest.mark.simulator
def test_applied_force_only_when_asked():
    """A program built without ``applied`` (every cloth that keeps no added force) is the plain cloth program: the
    same leaves, the same SBUF per leaf and no ``cloth_applied_force`` port. With it, only the nodes leaf grows, and
    it still fits a partition."""
    from neuron_sim.cloth.core import cloth_resident
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from neuron_sim.runtime import conv as _conv

    model = state.bind(binding(np.float32))
    bound = entry.bind(model, dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI)
    plain, applied = cloth_resident.build(bound), cloth_resident.build(bound, applied=True)
    assert plain.binding == cloth_resident.BINDING and 'cloth_applied_force' not in plain.program.specs
    assert applied.program.commits['cloth_applied_force'] == 'next_cloth_applied_force'
    sizes = {leaf.path: leaf.kernel.sbuf_peak for leaf in plain.program.steps}
    grown = {leaf.path: leaf.kernel.sbuf_peak for leaf in applied.program.steps}
    assert grown.keys() == sizes.keys()
    assert all(grown[path] == sizes[path] for path in sizes if path != 'nodes')
    assert sizes['nodes'] < grown['nodes'] <= _conv.CAPACITY
    with pytest.raises(ValueError, match='applied=True'):
        plain.upload(state.pack(model, cloth.create(model.binding, np.arange(2))), True, np.zeros((2, 1, 3)))
