"""The resident cloth-rigid program on trainium holds a row whose body pose is not finite, and puts no load on the
bodies of a row whose load is not finite.

The leaves of ``cloth_rigid_resident.build_resident`` run one launch each in the NKI simulator. A batch of 128
rows holds a finite row 0, rows with a NaN or an Inf in one input, and copies of row 0 after them. Every row is
one environment, so a finite row must give the same bits whatever its neighbours hold.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.runtime import step_extension
from neuron_sim.sim import Sim
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import DT, XML, _case

pytestmark = pytest.mark.simulator

ROWS = 128


@pytest.fixture(scope='module')
def leaves():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_step as step

    mesh, frames = _case(1, True)
    snapshot, links = frames[0]
    model = Sim(XML, 1)._model
    item, _ = step.resident_extension(mesh, snapshot, links, nbody=model.nbody, dt=DT, seam=dict(stiffness=1.5),
                                      lame_lambda=0., lame_mu=0., bending_stiffness=0.)
    model = step_extension.with_extensions(model, *step._items(item))
    plan = resident.build_resident(model)
    stages = {stage.name: stage for stage in plan.steps}
    assert list(stages) == ['boundary', 'cloth', 'project']
    assert stages['cloth'].inputs['cloth_enabled'] == 'stepping'
    assert stages['project'].inputs['cloth_enabled'] == 'stepping'
    assert stages['project'].inputs['body_finite'] == 'body_finite'
    return model, stages['boundary'].target, stages['project'].target


def _run(kernel, values):
    from tests.support.kernel_contract_checks import simulator_only

    args = [np.ascontiguousarray(values[name], dtype).reshape(shape)
            for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
    with simulator_only():
        outputs = kernel.simulate_batch(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return {name: np.asarray(value).reshape(ROWS, -1) for name, value in zip(kernel.writes, outputs, strict=True)}


def _inputs(kernel, seed):
    """Finite inputs for every port of ``kernel``: one random row repeated over the batch."""
    rng = np.random.default_rng(seed)
    values = {}
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        width = int(np.prod(shape[1:]))
        if np.dtype(dtype) == np.int32:
            row = rng.integers(0, 2, width)
        else:
            row = rng.uniform(-1, 1, width)
        values[name] = np.tile(row.astype(dtype), (ROWS, 1))
    return values


def _bits(value):
    return np.asarray(value).view(np.uint32)


def test_boundary_holds_a_row_whose_body_pose_is_not_finite(leaves):
    _, boundary, _ = leaves
    clean = _inputs(boundary, 0)
    clean['cloth_enabled'][:] = 1
    clean['cloth_seam_active'][:] = 1
    clean['cloth_seam_command'][:] = 0
    clean['cloth_seam_command'][:, 0] = -1
    poisoned = {name: value.copy() for name, value in clean.items()}
    poisoned['xipos'][1, 0] = np.nan
    poisoned['cdof'][2, -1] = np.inf
    poisoned['xquat'][3, 1] = -np.inf
    poisoned['cvel'][4, 2] = np.nan
    poisoned['subtree_com'][5, 4] = np.inf
    poisoned['cloth_enabled'][6] = 0
    held = np.zeros(ROWS, bool)
    held[1:6] = True
    expected = clean | _run(boundary, clean)
    actual = _run(boundary, poisoned)
    equal(actual['body_finite'][:, 0], np.where(held, 0., 1.))
    equal(actual['stepping'][:, 0], np.where(held | (np.arange(ROWS) == 6), 0, 1))
    # a held row takes no seam command; the other rows release every commanded seam
    equal(actual['commanded'][held], poisoned['cloth_seam_active'][held])
    equal(actual['commanded'][~held][:, 1:], 0)
    equal(actual['commanded'][:, 0], 1)
    # the rigid frame ports show the row's own bodies, the non-finite value included
    equal(_bits(actual['exchange_xpos']), _bits(poisoned['xipos']))
    equal(_bits(actual['exchange_xquat']), _bits(poisoned['xquat']))
    for name, value in actual.items():
        if name != 'stepping':
            equal(_bits(value[~held]), _bits(expected[name][~held]), err_msg=name)


def _projection(model, values, row, dt):
    """Generalized load of one row, as the host step computes it on cpu (``coupling_wrench_merge`` and
    ``coupling_generalized_load``): each live link's reaction ``-exchange_point_force`` at
    ``exchange_target_position`` over the step, merged per body about ``xipos`` and projected onto each body's
    degrees of freedom about the root's ``subtree_com``."""
    nbody = model.nbody
    xipos = values['xipos'][row].reshape(nbody, 3).astype(float)
    com = values['subtree_com'][row].reshape(nbody, 3).astype(float)[model.body_rootid]
    cdof = values['cdof'][row].reshape(model.nv, 6).astype(float)
    point = values['exchange_target_position'][row].reshape(-1, 3).astype(float)
    reaction = -values['exchange_point_force'][row].reshape(-1, 3).astype(float)
    live = (values['exchange_active'][row] >= 1) & (values['exchange_active_id'][row] >= 0)
    force, moment = np.zeros((nbody, 3)), np.zeros((nbody, 3))
    for link in np.flatnonzero(live):
        body = values['exchange_body'][row, link]
        force[body] += reaction[link] * dt
        moment[body] += np.cross(point[link] - xipos[body], reaction[link] * dt)
    moment += np.cross(xipos - com, force)
    total = np.zeros(model.nv)
    for body, dof in zip(*np.nonzero(body_dof_mask(model)), strict=True):
        total[dof] += cdof[dof, :3] @ moment[body] + cdof[dof, 3:] @ force[body]
    return total / dt


def _links(values):
    """Every link live: link 0 on body 1, link 1 on body 2 and link 2 on the world body 0, which has no degree of
    freedom."""
    links = values['exchange_body'].shape[1]
    assert links == 3
    values['exchange_active'][:] = 1
    values['exchange_active_id'][:] = np.arange(links) + 7
    values['exchange_body'][:] = [1, 2, 0]


def test_project_clears_held_rows_and_non_finite_loads(leaves):
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports

    model, _, project = leaves
    clean = _inputs(project, 1)
    clean['cloth_enabled'][:] = 1
    clean['body_finite'][:] = 1.
    _links(clean)
    poisoned = {name: value.copy() for name, value in clean.items()}
    # row 1 held (pose not finite): the boundary stage gives stepping 0 and body_finite 0
    poisoned['cloth_enabled'][1] = 0
    poisoned['body_finite'][1] = 0.
    poisoned['exchange_point_force'][1, 0] = np.nan
    # rows 2 and 3: a non-finite load (NaN, Inf) on a link to a body with a degree of freedom puts no load on the
    # bodies; row 4 is disabled with a finite pose
    poisoned['exchange_point_force'][2, 1] = np.nan
    poisoned['exchange_target_position'][3, 4] = np.inf
    poisoned['cloth_enabled'][4] = 0
    # row 5: a NaN on a link to the world body reaches no degree of freedom and leaves the load unchanged
    poisoned['exchange_point_force'][5, 7] = np.nan
    baseline = _run(project, clean)
    actual = _run(project, poisoned)
    quiet = np.zeros(ROWS, bool)
    quiet[1:5] = True
    equal(actual['qfrc_coupling'][quiet], 0.)
    equal(_bits(actual['qfrc_coupling'][~quiet]), _bits(baseline['qfrc_coupling'][~quiet]))
    assert np.abs(baseline['qfrc_coupling'][0]).max() > 0
    assert_allclose(baseline['qfrc_coupling'][0], _projection(model, clean, 0, DT), rtol=1e-5, atol=1e-6)
    for name in ports.WRITES:
        if name == 'exchange_active_id':
            equal(actual[name][1], -1)
        else:
            equal(actual[name][1], 0.)
        # every other row passes the cloth stage's exchange through unchanged, a non-finite value included
        rows = np.arange(ROWS) != 1
        equal(_bits(actual[name][rows]), _bits(poisoned[name][rows]), err_msg=name)


def test_project_puts_no_load_from_every_non_finite_row(leaves):
    _, _, project = leaves
    values = _inputs(project, 2)
    values['cloth_enabled'][:] = 1
    values['body_finite'][:] = 1.
    _links(values)
    # links 0 and 1 tie bodies 1 and 2, the bodies with a degree of freedom
    values['exchange_point_force'][::2, 0] = np.nan
    values['exchange_target_position'][1::2, 4] = -np.inf
    actual = _run(project, values)
    equal(actual['qfrc_coupling'], 0.)
