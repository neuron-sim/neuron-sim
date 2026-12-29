"""A restored cable steps with the controls of the Sim it is restored into, on every device.

A saved state holds each row's bound frame, its commit and the batch controls the frame was bound with, but not the
controls the cable keeps on the host (``Options(controls=...)`` and those given to ``write``). So the first step
after ``Sim.set_state``, ``Sim.restore`` or ``Sim.fork`` binds the restored rows with the restoring Sim's controls,
whatever point the state was saved at: after a step with no write since, between a write and the next step, or
before the first step. On trainium the saved states of the first two points are the same bytes (a write with no
change binds the frame the resident program would step anyway), so the rule cannot depend on that point.

``scenario`` saves a Sim with the controls of the step entry cases, restores the state into a Sim whose controls
are ``OTHER`` and steps once; ``expected`` is the step the saved Sim takes from the same point with ``OTHER``. The
simulator gives it bit for bit; the resident program of trainium (launches in the NKI simulator,
tests/support/simulated_trainium.py) gives the simulator's commit within the cable bound (``check``).
tests/chip/cable/test_solver_restore_controls.py runs the trainium cases on a NeuronCore.

``step_cable.enable``, the lower-level route, binds the same way: ``sim.step`` reaches its frame owner, so a step
that no ``prepare`` preceded goes on from the last commit on every device.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.core.test_cable_resident_steps import check
from tests.cable.core.test_step_cable_behaviour import XML
from tests.cable.test_solver_reset_fork import COUNT, attached

# Controls other than those of the step entry cases (stiffness 0.125, speed -0.125).
OTHER = dict(stiffness=np.float32(4.0), speed=np.float32(-0.625))
POINTS = ('stepped', 'written', 'first')
ROUTES = ('set_state', 'restore', 'fork')


def other(device):
    """A Sim with the Options of ``attached`` whose cable controls are ``OTHER``: it stepped once and bound its next
    frame with them (a Sim that never stepped cannot write)."""
    sim = attached(device)
    sim.step()
    sim.solver('cable').write(**OTHER)
    return sim


def saved(device, point):
    """A Sim with the controls of the step entry cases, at ``point``: ``'stepped'`` one step and no write since,
    ``'written'`` one step and a write, ``'first'`` before its first step."""
    sim = attached(device)
    if point != 'first':
        sim.step()
    if point == 'written':
        sim.solver('cable').write()
    return sim


def scenario(device, point, route, tmp_path):
    """The committed snapshot after one step of a Sim whose controls are ``OTHER``, from the state of
    ``saved(device, point)`` put back by ``route``."""
    source = saved(device, point)
    sim = other(device)
    path = tmp_path / f'{device}-{point}-{route}.bin'
    if route == 'set_state':
        sim.set_state(source.get_state())
    elif route == 'restore':
        source.save(path)
        sim.restore(path)
    else:
        source.save(path)
        sim = sim.fork(path)
    sim.step()
    return sim.solver('cable').committed()


def expected(device, point):
    """The step ``saved(device, point)`` takes from its point with the controls ``OTHER``."""
    if point == 'first':
        target, controls = cases.inputs(COUNT, 0, None)
        from neuron_sim.sim import Sim

        sim = Sim(XML, COUNT, device)
        sim.attach(ns.cable.Options(target, cases.MATERIALS, controls | OTHER))
    else:
        sim = attached(device)
        sim.step()
        sim.solver('cable').write(**OTHER)
    sim.step()
    return sim.solver('cable').committed()


def same(actual, wanted):
    for name, value in wanted.items():
        equal(actual[name], value, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('point', POINTS)
def test_restored_rows_step_with_this_sims_controls(point, route, tmp_path):
    """On the simulator the first step after the restore uses the restoring Sim's controls, bit for bit, and they
    matter: the step with the saved controls is not that one."""
    actual = scenario('sim', point, route, tmp_path)
    same(actual, expected('sim', point))
    kept = saved('sim', point)
    kept.step()
    before = kept.solver('cable').committed()['position']
    assert not np.array_equal(np.nan_to_num(actual['position']), np.nan_to_num(before))


@pytest.mark.simulator
@pytest.mark.parametrize('point', POINTS)
def test_restored_rows_on_trainium_as_on_the_simulator(point, tmp_path):
    """The resident program of trainium (launches in the NKI simulator) steps a state put back by ``set_state``
    with the restoring Sim's controls, as the simulator does; before the fix it stepped a state saved after a step
    with the saved controls."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        actual = scenario('trn', point, 'set_state', tmp_path)
    check(([actual], [0]), ([scenario('sim', point, 'set_state', tmp_path)], [0]))


@pytest.mark.simulator
def test_fork_on_trainium_as_on_the_simulator(tmp_path):
    """A fork of a state saved after a step binds the branch with the controls of the Sim it was made from, on
    trainium (launches in the NKI simulator) as on the simulator."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        actual = scenario('trn', 'stepped', 'fork', tmp_path)
    check(([actual], [0]), ([expected('sim', 'stepped')], [0]))


@pytest.mark.simulator
def test_restore_of_some_rows():
    """``selected`` rows are bound with this Sim's controls; the others go on as they would have."""
    source = saved('sim', 'stepped')
    sim = other('sim')
    sim.step()                                          # every row of sim has a commit, bound with OTHER
    selected = np.array([True, False, True])
    reference = other('sim')
    reference.step()
    reference.step()                                    # row 1 of sim goes on so
    sim.set_state(source.get_state(), selected=selected)
    sim.step()
    actual, kept = sim.solver('cable').committed(), reference.solver('cable').committed()
    restored = expected('sim', 'stepped')
    for name, value in actual.items():
        equal(value[1], kept[name][1], err_msg=name)
        equal(value[selected], restored[name][selected], err_msg=name)


def low_level(device, steps, bind):
    """``steps`` steps of a cable enabled with ``step_cable.enable``, with ``cable.prepare()`` before each later step
    when ``bind``; the snapshot after each."""
    from neuron_sim.cable.core import step_cable
    from neuron_sim.sim import Sim

    sim = Sim(XML, COUNT, device)
    target, controls = cases.inputs(COUNT, 0, None)
    cable = step_cable.enable(sim, target, cases.MATERIALS, **controls)
    snapshots = []
    for step in range(steps):
        if bind and step:
            cable.prepare()
        sim.step()
        snapshots.append(cable.read())
    return snapshots


@pytest.mark.simulator
def test_enable_steps_without_prepare():
    """``sim.step`` reaches the frame owner of ``step_cable.enable``: steps with no ``prepare`` in between go on
    from the last commit, as with ``prepare()`` before every step, bit for bit, and the cable moves; ``sim.step(n)``
    gives the same."""
    from neuron_sim.cable.core import step_cable
    from neuron_sim.sim import Sim

    unbound = low_level('sim', 4, bind=False)
    for got, want in zip(unbound, low_level('sim', 4, bind=True), strict=True):
        same(got, want)
    assert not np.array_equal(unbound[0]['position'], unbound[-1]['position'])
    sim = Sim(XML, COUNT, 'sim')
    target, controls = cases.inputs(COUNT, 0, None)
    cable = step_cable.enable(sim, target, cases.MATERIALS, **controls)
    sim.step(4)
    same(cable.read(), unbound[-1])


@pytest.mark.simulator
def test_enable_steps_without_prepare_on_trainium():
    """The lower-level owner on trainium (launches in the NKI simulator) gives the simulator's steps without
    ``prepare``."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        actual = low_level('trn', 3, bind=False)
    check((actual, [0] * 3), (low_level('sim', 3, bind=False), [0] * 3))
