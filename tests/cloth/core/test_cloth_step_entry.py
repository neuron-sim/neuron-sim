"""Replay the cloth step's leaves (the resident cloth program's faces, history and nodes kernels, launched on host
arrays) against the full-step and batch-state references over two frames.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.cloth.loads.cloth_aero_load.reference import cloth_aero_load
from neuron_sim.cloth.core.cloth_full_step.reference import _membrane, cloth_full_step
from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from tests.cloth.core.test_cloth_batch_state import launch as launch
from tests.cloth.core.test_cloth_batch_state import CREASE, SEAM, binding, masks, shuffled

LIMIT = 16 * np.finfo(np.float32).eps
DT = .03125
AIR = dict(wind=[.25, -.125, .5], density=.75, normal_coeff=.625, tangent_coeff=.25)
PLAIN = dict(lame_lambda=1., lame_mu=1.25, bending_stiffness=.75, damping=.125,
             wind=[0., 0., 0.], density=0., normal_coeff=1., tangent_coeff=0.)
MODULI = dict(lame_lambda=[.5, 1., .75, .375], lame_mu=[1., .75, .5, .625])


@pytest.fixture(scope='module')
def plain():
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
    base = cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2], [1, 0, 3]]), 1., 2., 4,
                      fixed=[True, False, True, False])
    model = state.bind(base)
    return model, entry.build(entry.bind(model, dt=DT, **PLAIN))


@pytest.fixture(scope='module')
def strip():
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    model = state.bind(binding(np.float32))
    return model, entry.build(entry.bind(model, dt=DT, damping=.125, crease=CREASE, seam=SEAM, **AIR, **MODULI))


def _check(got, want):
    worst = (0., '', 0.)
    for name in state.STATE + state.SCRATCH:
        actual, expected = getattr(got, name), getattr(want, name)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if name not in (*state.SCRATCH, 'position', 'velocity', 'rest_angle', 'seam_damage') or not expected.size:
            equal(actual, expected, strict=True, err_msg=name)
            continue
        error = abs(actual.astype(float) - expected)
        ratio = error / (LIMIT * (1 + abs(expected.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, actual[index], expected[index], ratio[index])
        worst = max(worst, (float(ratio.max()), name, float(error.max())))
    equal(got.position[want.fixed], want.position[want.fixed], strict=True)
    equal(got.velocity[want.fixed], want.velocity[want.fixed], strict=True)
    equal(got.reaction[~want.fixed], 0.)
    equal(got.bending_force[~want.active], 0.)
    equal(got.point_force[~want.seam_active], 0.)


def _plain_reference(model, data):
    faces, hinges = data.faces[0], data.hinges[0]
    step = cloth_full_step(model.reference, faces, hinges, data.position, data.velocity, data.mass, data.fixed,
                           DT, rest_angle=data.rest_angle, **PLAIN)
    corners = _membrane(model.reference[faces], data.position[:, faces], PLAIN['lame_lambda'], PLAIN['lame_mu'])
    bend = cloth_hinge_bending(data.position, hinges, data.rest_angle, PLAIN['bending_stiffness'])
    return data.replace(**step._asdict(), triangle_force=corners, bending_force=bend.force)


def _mixed_reference(model, data):
    updated, bend, seam = cloth.loads(model.binding, state.unpack(model, data), crease=CREASE, seam=SEAM)
    result = state.pack(model, updated)
    result.bending_force[:] = bend.force
    result.point_force[:] = seam.point_force
    for row, count in enumerate(data.count):
        live = (slice(row, row + 1), slice(None, count))
        position, velocity = data.position[live], data.velocity[live]
        faces, order = data.faces[row], data.face_id[row]
        reference = model.reference[model.binding.initial.faces[order]]
        params = {name: np.asarray(value, np.float32)[order] for name, value in MODULI.items()}
        corners = _membrane(reference, position[:, faces], **params)
        external = cloth_aero_load(position, velocity, faces, **AIR).node_force + seam.node_force[live]
        step = cloth_node_step(faces, corners, data.hinges[row], bend.force[row:row + 1], external,
                               data.mass[live], position, velocity, data.fixed[live], position, DT, .125)
        result.triangle_force[row] = corners[0]
        result.external_force[live] = external
        for name, value in step._asdict().items():
            getattr(result, name)[live] = value
    return result


def _advance(plan, data, launch):
    for name in state.SCRATCH:
        getattr(data, name).fill(np.nan)
    before = data.position.copy()
    result = plan.run(data, launch)
    equal(data.position, before)
    for name in state.SCRATCH:
        assert np.isnan(getattr(data, name)).all()
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['rest', 'stretch', 'fold', 'shared', 'fixed', 'stale'])
def test_elastic(plain, launch, case):
    model, plan = plain
    size = 1 if case == 'rest' else 7
    initial = cloth.create(model.binding, np.arange(size))
    if case in ('stretch', 'shared', 'stale'):
        initial.position[:, 1, 0] += np.arange(1, size + 1) / 32
    if case in ('fold', 'shared'):
        initial.position[:, 3, 2] = np.linspace(-.5, .5, size)
    if case in ('fixed', 'stale'):
        initial.velocity[:, :, 1] = [.5, -.25, .375, .75]
    got, want = (state.pack(model, initial) for _ in range(2))
    for frame in range(2):
        previous = got
        got = _advance(plan, got, launch)
        want = _plain_reference(model, want)
        _check(got, want)
        if case == 'rest':
            equal(got.total_force, 0.)
        if case == 'stale' and frame:
            wrong = plan.run(previous.replace(position=initial.position), launch)
            with pytest.raises(AssertionError, match='triangle_force'):
                _check(got.replace(triangle_force=wrong.triangle_force), want)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['intact', 'split', 'mixed', 'history', 'failed', 'spare', 'tail'])
def test_topology(strip, launch, case):
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry

    model, plan = strip
    size = {'intact': 1, 'tail': 129}.get(case, 7)
    ids = np.arange(size)
    cuts = masks(ids + 1)
    if case in ('intact', 'history'):
        cuts.fill(False)
    if case == 'split':
        cuts.fill(True)
    initial = shuffled(model.binding, ids, cuts, 341)
    if case == 'failed':
        initial.seam_damage[:] = 1.
        initial.seam_active[:] = False
    if case == 'spare':
        for row, count in enumerate(initial.count):
            initial.position[row, count:] = 19.
            initial.velocity[row, count:] = -5.
    if case == 'tail':
        initial.position[-1, 0, 1] += .125
        initial.velocity[-1, 1, 2] -= .25
    got, want = (state.pack(model, initial) for _ in range(2))
    for frame in range(2):
        old = got
        got = _advance(plan, got, launch)
        want = _mixed_reference(model, want)
        _check(got, want)
        equal(got.rest_angle[~old.active], old.rest_angle[~old.active])
        equal(got.seam_damage[~old.seam_active], old.seam_damage[~old.seam_active])
        if case == 'history':
            if not frame:
                assert (old.seam_active & ~got.seam_active).any()
                assert (old.rest_angle != got.rest_angle).any()
            else:
                wrong = plan.run(old.replace(rest_angle=np.roll(old.rest_angle, 1, axis=1)), launch)
                with pytest.raises(AssertionError, match='rest_angle'):
                    _check(got.replace(rest_angle=wrong.rest_angle), want)
        if case == 'tail':
            single = model.data_class(1, np.float32, **{name: getattr(old, name)[-1:]
                                                       for name in state.STATE + state.SCRATCH})
            isolated = plan.run(single, launch)
            for name in entry.BINDING.writes:
                equal(getattr(got, name)[-1:], getattr(isolated, name), strict=True)


@pytest.mark.simulator
def test_nki_dispatch():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from tests.support.kernel_contract_checks import simulator_only

    points = np.eye(3, dtype=np.float32)
    model = state.bind(cloth.bind(points, points / 8, np.array([[0, 1, 2]]), 1., 1., 3))
    data = state.pack(model, cloth.create(model.binding, [7]))
    bound = entry.bind(model)
    with simulator_only():
        result, info = _conv.run_segment(bound, data, entry.BINDING.segment)
    # the simulator launches the kernels of the trainium program: one triangle, no hinge, so no history leaf
    assert [step['kernel'] for step in info['steps']] == ['cloth_faces', 'cloth_sums', 'cloth_nodes']
    assert (result.position != data.position).any()
