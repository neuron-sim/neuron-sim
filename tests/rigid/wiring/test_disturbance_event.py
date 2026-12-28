"""disturbance_event as a load term of the rigid step, and the checks every rigid load term of this folder shares."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops, rigid
from neuron_sim.rigid.solver import OPERATORS
from neuron_sim.rigid.wiring import term_state
from neuron_sim.runtime import attach
from neuron_sim.sim import Sim

NENV = 2
MODEL = 'pendula'
EVENT = dict(start=np.array([0, 0]), stop=np.array([4, 4]), body_id=np.array([1, 2]),
             local_pos=np.array([[.1, 0, 0], [0, .2, 0]], np.float32),
             force=np.array([[0, 0, 2], [1, 0, 0]], np.float32),
             torque=np.array([[0, .5, 0], [0, 0, 0]], np.float32))
POSES = ('xpos', 'xquat', 'xmat', 'xipos', 'ximat', 'cvel', 'subtree_com')


def rows(value, dtype=None):
    """One copy of a table per environment."""
    array = np.asarray(value) if dtype is None else np.asarray(value, dtype)
    return np.ascontiguousarray(np.broadcast_to(array, (NENV, *array.shape)))


def term_sim(name, constants, device='reference'):
    """A Sim on ``device`` with one rigid load term switched on, after a forward, with a user load on body 1."""
    sim = Sim(ns.asset(MODEL), NENV, device)
    sim.attach(rigid.Options(terms=(ops.Use(name, **constants),)))
    sim.forward()
    seed = np.zeros_like(sim.read('xfrc_applied')['xfrc_applied'])
    seed[:, 1, 2] = .5
    sim.write(xfrc_applied=seed)
    return sim


def entry_state(sim):
    """The fields a load term reads at the start of a step."""
    return sim.read('time', 'xpos', 'xquat', 'xipos', 'xfrc_applied', 'xmat', 'ximat', 'cvel', 'subtree_com')


def start_state(sim):
    """The fields a load term reads, for the state ``sim`` steps from next: a forward pass of a second Sim
    on the same positions, velocities and time; ``xfrc_applied`` is that of ``sim``."""
    probe = Sim(ns.asset(MODEL), NENV, 'reference')
    probe.write(**sim.read('qpos', 'qvel', 'time'))
    probe.forward()
    state = entry_state(probe)
    state['xfrc_applied'] = sim.read('xfrc_applied')['xfrc_applied']
    return state


def event_load(state, dt):
    """The load ``disturbance_event`` adds with the ``EVENT`` table, from the operator's reference."""
    step = np.rint(state['time'] / np.float32(dt)).astype(np.int64)
    _, _, history = ops.reference('disturbance_event')(
        step, rows(EVENT['start']), rows(EVENT['stop']), rows(EVENT['body_id']), rows(EVENT['local_pos']),
        rows(EVENT['force']), rows(EVENT['torque']), state['xpos'], state['xquat'], state['xipos'],
        state['xfrc_applied'])
    return history.disturbance


def check_load_term(name, constants, load_of):
    """Check one load term against its operator on the entry state, and the step it loads against a
    step with the same load written by hand.

    ``load_of(state, dt)`` calls the operator on the entry state and returns the ``(nenv, nbody, 6)``
    load it adds to ``xfrc_applied``. Returns the Sim after one direct call of the term.
    """
    sim = term_sim(name, constants)
    state = entry_state(sim)
    load = load_of(state, sim._model.opt.timestep)
    assert load.shape == state['xfrc_applied'].shape and load.dtype == state['xfrc_applied'].dtype
    assert np.any(load != 0)
    attach.call(sim, 'rigid', name, OPERATORS[name], constants)
    assert_array_equal(sim.read('xfrc_applied')['xfrc_applied'], state['xfrc_applied'] + load)

    loaded = term_sim(name, constants)
    loaded.step()
    written = Sim(ns.asset(MODEL), NENV, 'reference')
    written.forward()
    written.write(xfrc_applied=state['xfrc_applied'] + load)
    written.step()
    unloaded = Sim(ns.asset(MODEL), NENV, 'reference')
    unloaded.forward()
    unloaded.write(xfrc_applied=state['xfrc_applied'])
    unloaded.step()
    actual, expected, other = (item.read('qpos', 'qvel') for item in (loaded, written, unloaded))
    for field in ('qpos', 'qvel'):
        assert_array_equal(actual[field], expected[field], err_msg=field)
    assert not np.array_equal(actual['qvel'], other['qvel'])
    return sim


def check_term_on_simulator(name, constants, fields, kernel=None, steps=1):
    """``steps`` steps with the term switched on, on device ``"simulator"``: the term's history ``fields`` and the
    stepped state match the same steps on ``"cpu"``.

    ``kernel`` is ``(glue module, reference function name)`` for a term whose operator has only a port-level
    kernel: then the simulator steps build its kernel once and never call that NumPy reference, and the cpu steps
    call the reference every step and build nothing."""
    from unittest import mock

    def counting(device):
        if kernel is None:
            return mock.MagicMock(), mock.MagicMock()
        kernel[0]._kernel.cache_clear()
        built, reference = ops.locate(name, 'kernel'), ops.locate(name, 'reference')
        return (mock.patch.object(built, 'build', wraps=built.build),
                mock.patch.object(reference, kernel[1], wraps=getattr(reference, kernel[1])))

    on_device, on_host = term_sim(name, constants, 'sim'), term_sim(name, constants)
    for sim, device in ((on_device, 'sim'), (on_host, 'reference')):
        build, numpy = counting(device)
        with build as built, numpy as called:
            sim.step(steps)
        if kernel is not None:
            counts = built.call_count, called.call_count
            assert counts == ((1, 0) if device == 'sim' else (0, steps)), (name, device, counts)
    names = [f'{name}_{field}' for field in fields]
    actual, expected = on_device.solver('rigid').read(*names), on_host.solver('rigid').read(*names)
    assert np.any(expected[f'{name}_load'] != 0)
    for field in names:
        assert_allclose(actual[field], expected[field], rtol=1e-5, atol=1e-5, err_msg=field)
    actual, expected = on_device.read('qpos', 'qvel'), on_host.read('qpos', 'qvel')
    for field in ('qpos', 'qvel'):
        assert_allclose(actual[field], expected[field], rtol=1e-4, atol=1e-4, err_msg=field)


def test_disturbance_event_term():
    constants = EVENT
    sim = check_load_term('disturbance_event', constants, event_load)
    total = sim.read('xfrc_applied')['xfrc_applied']
    history = sim.solver('rigid').read('disturbance_event_user', 'disturbance_event_load')
    assert_array_equal(history['disturbance_event_user'] + history['disturbance_event_load'], total)
    attach.call(sim, 'rigid', 'disturbance_event', OPERATORS['disturbance_event'], constants)
    assert_array_equal(sim.read('xfrc_applied')['xfrc_applied'], total)

    user = history['disturbance_event_user'].copy()
    user[:, 3, 0] = 1
    sim.write(xfrc_applied=total + user - history['disturbance_event_user'])
    attach.call(sim, 'rigid', 'disturbance_event', OPERATORS['disturbance_event'], constants)
    assert_allclose(sim.solver('rigid').read('disturbance_event_user')['disturbance_event_user'], user, atol=1e-6)

    sim.solver('rigid').reset([0])
    assert not np.any(sim.solver('rigid').read('disturbance_event_load', env_ids=[0])['disturbance_event_load'])


@pytest.mark.simulator
def test_disturbance_event_term_on_simulator():
    """On a simulator Sim the term builds the operator's kernel once and launches it every step, never the NumPy
    reference; three steps, the history carried, match cpu (check_term_on_simulator's bounds), and the added load
    is the reference's on the same entry state within 16 float32 eps of 1 + |value|, the bound of the kernel test
    (tests/rigid/loads/test_disturbance_event.py, _compare)."""
    from neuron_sim.rigid.wiring import disturbance_event as glue

    check_term_on_simulator('disturbance_event', EVENT, ('user', 'load'), kernel=(glue, 'disturbance_event'), steps=3)
    sim = term_sim('disturbance_event', EVENT, 'sim')
    state = entry_state(sim)
    attach.call(sim, 'rigid', 'disturbance_event', OPERATORS['disturbance_event'], EVENT)
    load = sim.solver('rigid').read('disturbance_event_load')['disturbance_event_load']
    expected = event_load(state, sim._model.opt.timestep)
    assert np.any(expected != 0) and load.dtype == np.float32
    ratio = np.abs(load.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1, float(ratio.max())


def test_load_terms_read_the_state_the_step_starts_from():
    for name in term_state.TERM_STATE:
        reads = OPERATORS[name].reads
        assert reads['sim'] == 'sim', name
        assert not {f'data.{field}' for field in POSES} & set(reads.values()), name


def test_load_term_on_consecutive_steps():
    """Every step's load comes from the poses of the state that step starts from, not the stored ones."""
    sim = term_sim('disturbance_event', EVENT)
    seed = sim.read('xfrc_applied')['xfrc_applied']
    by_hand = Sim(ns.asset(MODEL), NENV, 'reference')
    by_hand.forward()
    dt = sim._model.opt.timestep
    for step in range(3):
        state = start_state(by_hand)
        load = event_load(state, dt)
        if step:
            stored = {**entry_state(by_hand), 'xfrc_applied': state['xfrc_applied']}
            assert not np.array_equal(event_load(stored, dt), load)
        by_hand.write(xfrc_applied=seed + load)
        by_hand.step()
        sim.step()
        actual, expected = sim.read('qpos', 'qvel'), by_hand.read('qpos', 'qvel')
        for field in ('qpos', 'qvel'):
            assert_allclose(actual[field], expected[field], rtol=1e-6, atol=1e-6, err_msg=f'{field} step {step}')


def test_load_term_after_reset_without_forward():
    """After a reset the stored poses are zero; the term still loads the step with the poses it starts from."""
    sim = term_sim('disturbance_event', EVENT)
    sim.step(3)
    sim.solver('rigid').reset()
    assert not np.any(sim.read('xquat')['xquat'])
    sim.step()
    by_hand = Sim(ns.asset(MODEL), NENV, 'reference')
    load = event_load(start_state(by_hand), sim._model.opt.timestep)
    assert np.any(load != 0)
    by_hand.write(xfrc_applied=load)
    by_hand.step()
    actual, expected = sim.read('qpos', 'qvel'), by_hand.read('qpos', 'qvel')
    for field in ('qpos', 'qvel'):
        assert_allclose(actual[field], expected[field], rtol=1e-6, atol=1e-6, err_msg=field)


def test_step_index_is_a_carried_counter():
    """The step index counts the steps since attach or reset; the simulation time does not move it."""
    sim = term_sim('disturbance_event', EVENT)
    solver = sim.solver('rigid')
    counter = solver.read('disturbance_event_step')['disturbance_event_step']
    assert counter.dtype == np.uint64
    assert_array_equal(counter, np.zeros(NENV, np.uint64))
    sim.step(2)
    assert_array_equal(solver.read('disturbance_event_step')['disturbance_event_step'], np.full(NENV, 2, np.uint64))
    # A time far past the event window: an index from rint(time / timestep) would end the events here.
    time = sim.read('time')['time']
    sim.write(time=np.full_like(time, 1000.))
    sim.step()
    assert np.any(solver.read('disturbance_event_load')['disturbance_event_load'] != 0)
    sim.step(2)
    assert_array_equal(solver.read('disturbance_event_step')['disturbance_event_step'], np.full(NENV, 5, np.uint64))
    assert not np.any(solver.read('disturbance_event_load')['disturbance_event_load'])
    sim.reset()
    assert_array_equal(solver.read('disturbance_event_step')['disturbance_event_step'], np.zeros(NENV, np.uint64))


def test_a_term_named_twice_is_refused():
    """Two copies of one load term would share one history and both run every step: attach refuses them."""
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    second = dict(EVENT, start=np.array([5, 5]), stop=np.array([8, 8]))
    with pytest.raises(ValueError, match='disturbance_event is named twice'):
        sim.attach(rigid.Options(terms=(ops.Use('disturbance_event', **EVENT),
                                        ops.Use('disturbance_event', **second))))
