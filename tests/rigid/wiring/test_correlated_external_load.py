"""correlated_external_load as a load term of the rigid step."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.errors import OptionsError
from neuron_sim.rigid.solver import OPERATORS
from neuron_sim.runtime import attach
from tests.rigid.wiring.test_disturbance_event import NENV, check_load_term, rows, start_state, term_sim

CONSTANTS = dict(tau=.1, group_id=np.array([0, 0, 1]), coefficient=np.array([.5, -1, 0], np.float32),
                 scale=np.array([1, 2, .5], np.float32), body_id=np.array([1, 2, 3]),
                 direction=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], np.float32),
                 local_pos=np.array([[.1, 0, 0], [0, 0, 0], [0, .2, 0]], np.float32),
                 local=np.array([False, True, False]), seed=7, channel=3)


def _samples(counts, dtype=np.float32, episodes=None):
    ids = np.arange(NENV, dtype=np.uint32)
    episodes = np.zeros(NENV, np.uint32) if episodes is None else episodes
    _, unit, counts = ops.reference('env_random_stream')(CONSTANTS['seed'], ids, episodes,
                                                         CONSTANTS['channel'], counts, size=2 + 3, dtype=dtype)
    return (unit - dtype(0.5)) * dtype(math.sqrt(12)), counts


def test_correlated_external_load_term():
    expected = {}

    def load_of(state, dt, episodes=None):
        samples, counts = _samples(np.zeros(NENV, np.uint64), episodes=episodes)
        load, history = ops.reference('correlated_external_load')(
            samples[:, :2], samples[:, 2:], np.full(NENV, dt, np.float32), np.full(NENV, .1, np.float32),
            rows(CONSTANTS['group_id']), rows(CONSTANTS['coefficient']), rows(CONSTANTS['scale']),
            rows(CONSTANTS['body_id']), rows(CONSTANTS['direction']), rows(CONSTANTS['local_pos']),
            rows(CONSTANTS['local']), state['xpos'], state['xquat'], state['xipos'])
        if episodes is None:
            expected.update(common=history.common, independent=history.independent, count=counts, load=load)
        return load

    sim = check_load_term('correlated_external_load', CONSTANTS, load_of)
    solver = sim.solver('rigid')
    for field, value in expected.items():
        assert_array_equal(solver.read(f'correlated_external_load_{field}')[f'correlated_external_load_{field}'], value)
    seed = sim.read('xfrc_applied')['xfrc_applied'] - expected['load']
    attach.call(sim, 'rigid', 'correlated_external_load', OPERATORS['correlated_external_load'], CONSTANTS)
    assert_array_equal(solver.read('correlated_external_load_count')['correlated_external_load_count'],
                       np.full(NENV, 10, np.uint64))
    load = solver.read('correlated_external_load_load')['correlated_external_load_load']
    assert not np.array_equal(load, expected['load'])
    assert_allclose(sim.read('xfrc_applied')['xfrc_applied'], seed + load, atol=1e-6)

    first = expected['load']
    assert_array_equal(solver.read('correlated_external_load_episode')['correlated_external_load_episode'],
                       np.zeros(NENV, np.uint32))
    solver.reset([0])
    after = solver.read('correlated_external_load_episode', 'correlated_external_load_count')
    assert_array_equal(after['correlated_external_load_episode'], np.array([1, 0], np.uint32))
    assert after['correlated_external_load_count'][0] == 0
    state = start_state(sim)
    attach.call(sim, 'rigid', 'correlated_external_load', OPERATORS['correlated_external_load'], CONSTANTS)
    renewed = load_of(state, sim._model.opt.timestep, episodes=np.array([1, 0], np.uint32))
    load = solver.read('correlated_external_load_load')['correlated_external_load_load']
    assert_array_equal(load[0], renewed[0])
    assert not np.array_equal(load[0], first[0])


def test_plain_reset_repeats_the_attach_episode():
    """A plain sim.reset puts the term history back to its attach values, episode number included, so the
    term draws its attach-episode loads again; only the solver reset starts a new episode."""
    names = tuple(f'correlated_external_load_{field}' for field in ('episode', 'count', 'load'))
    sim = term_sim('correlated_external_load', CONSTANTS)
    solver = sim.solver('rigid')
    attach.call(sim, 'rigid', 'correlated_external_load', OPERATORS['correlated_external_load'], CONSTANTS)
    first = solver.read(names[2])[names[2]].copy()
    solver.reset([0])
    assert_array_equal(solver.read(names[0])[names[0]], np.array([1, 0], np.uint32))
    sim.reset([0])
    after = solver.read(*names)
    assert_array_equal(after[names[0]], np.zeros(NENV, np.uint32))
    assert after[names[1]][0] == 0
    attach.call(sim, 'rigid', 'correlated_external_load', OPERATORS['correlated_external_load'], CONSTANTS)
    again = solver.read(names[2])[names[2]]
    assert_allclose(again[0], first[0], rtol=1e-6, atol=1e-7)


def test_configure_refuses_a_new_slot_or_group_count():
    """The term history is sized at attach by the slot and group counts; sim.configure refuses a change of
    either with an OptionsError naming the constant, and keeps the constants in force. A new value with the
    same counts is accepted."""
    sim = term_sim('correlated_external_load', CONSTANTS)

    def constants():
        return next(term[3] for term in sim._terms if term[1] == 'correlated_external_load')

    with pytest.raises(OptionsError, match='group_id gives 3 groups, attached with 2'):
        sim.configure('correlated_external_load', group_id=np.array([0, 1, 2]))
    four = dict(group_id=np.array([0, 0, 1, 1]), coefficient=np.array([.5, -1, 0, 0], np.float32),
                scale=np.ones(4, np.float32), body_id=np.array([1, 2, 3, 1]),
                direction=np.tile(np.array([1, 0, 0], np.float32), (4, 1)), local_pos=np.zeros((4, 3), np.float32),
                local=np.zeros(4, bool))
    with pytest.raises(OptionsError, match='body_id gives 4 slots, attached with 3'):
        sim.configure('correlated_external_load', **four)
    assert_array_equal(constants()['body_id'], CONSTANTS['body_id'])
    assert_array_equal(constants()['group_id'], CONSTANTS['group_id'])

    sim.configure('correlated_external_load', body_id=np.array([3, 2, 1]), group_id=np.array([1, 0, 0]))
    assert_array_equal(constants()['body_id'], np.array([3, 2, 1]))


@pytest.mark.simulator
def test_correlated_external_load_term_on_simulator():
    """On the simulator the term runs the kernel entry with the kernel's own ``LoadHistory``: the reference
    function and the reference's container are never used, and the load and history match the cpu term within
    16 float32 eps of 1 + |value|, the bound of the operator's simulator tests (tests/rigid/loads)."""
    from unittest import mock

    kernel = ops.locate('correlated_external_load', 'kernel')
    reference = ops.locate('correlated_external_load', 'reference')
    fields = ('load', 'common', 'independent')
    results = {}
    for device in ('sim', 'reference'):
        sim = term_sim('correlated_external_load', CONSTANTS, device)
        with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
              mock.patch.object(reference, 'correlated_external_load',
                                wraps=reference.correlated_external_load) as numpy,
              mock.patch.object(reference, 'LoadHistory', wraps=reference.LoadHistory) as history):
            attach.call(sim, 'rigid', 'correlated_external_load', OPERATORS['correlated_external_load'], CONSTANTS)
        counts = build.call_count, numpy.call_count, history.call_count
        # on cpu the wiring builds the reference's container and the reference returns another one
        assert counts == ((1, 0, 0) if device == 'sim' else (0, 1, 2)), (device, counts)
        solver = sim.solver('rigid')
        results[device] = {field: solver.read(f'correlated_external_load_{field}')[f'correlated_external_load_{field}']
                           for field in fields}
        results[device]['xfrc_applied'] = sim.read('xfrc_applied')['xfrc_applied']
    for field, expected in results['reference'].items():
        expected = expected.astype(float)
        ratio = np.abs(results['sim'][field] - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
        assert ratio.max() <= 1, (field, float(ratio.max()))
    assert np.any(results['reference']['load'] != 0)
