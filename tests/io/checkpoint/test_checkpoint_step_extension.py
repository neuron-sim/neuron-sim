"""The model digest of a checkpoint describes static configuration objects, not where they sit in memory.

A file saved from one Sim restores into a Sim built anew from the same model and the same Options.
"""

import threading
from contextlib import contextmanager
from copy import deepcopy
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.archive.archive_restore_transaction import model_digest
from neuron_sim.io.checkpoint import checkpoint_step_extension as checkpoint
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Clutches, Options
from tests.solver.pgs.test_pgs_solve import MIXED, scene

QPOS = np.array([[-.5, .25], [.1, -.2]])
QVEL = np.array([[-1., 1.5], [.5, 0.]])
CLUTCH = ('pgs_clutch_impulse', 'pgs_clutch_connected', 'pgs_clutch_engagement')


def _options(ratio=2.):
    return Options(method='pgs', clutches=Clutches([[0, 1]], ratio=ratio, torque_limit=3., engagement=.75))


def _built(source, ratio=2.):
    """A Sim built from ``source`` with its own model object and its own clutch hooks."""
    return Sim(source, len(QPOS), 'reference', np.float64, options=(_options(ratio),))


def test_restore_into_a_new_sim_with_pgs_clutches(tmp_path):
    source, _ = scene(MIXED)
    saved = _built(source)
    saved.reset(qpos=QPOS, qvel=QVEL)
    saved.step(3)
    path = tmp_path / 'state.bin'
    saved.save(path)

    fresh = _built(source)
    assert fresh._model is not saved._model
    fresh.restore(path)
    for name, value in saved.read('time', 'qpos', 'qvel', 'qacc_warmstart').items():
        assert_array_equal(fresh.read(name)[name], value)
    for name, value in saved.solver('solver').read(*CLUTCH).items():
        assert_array_equal(fresh.solver('solver').read(name)[name], value)
    saved.step()
    fresh.step()
    assert_array_equal(fresh.read('qpos')['qpos'], saved.read('qpos')['qpos'])


def test_restored_rows_keep_the_constraint_row_keys_of_a_reset(tmp_path):
    """The row keys are not in the file and no step writes them: restore, set_state and fork give the reset value.

    MIXED has a joint limit and a friction-loss row, which the PGS step reads by their stored keys.
    """
    source, _ = scene(MIXED)
    saved = _built(source)
    saved.reset(qpos=QPOS, qvel=QVEL)
    keys = saved.read('efc_type', 'efc_id')
    saved.step(3)
    path = tmp_path / 'state.bin'
    saved.save(path)

    restored = _built(source)
    restored.restore(path)
    some = _built(source)
    some.reset(qpos=QPOS[::-1], qvel=QVEL[::-1])
    some.restore(path, selected=np.array([False, True]))
    snapshot = _built(source)
    snapshot.set_state(saved.get_state())
    forked = _built(source).fork(path)
    saved.step()
    for sim in (restored, some, snapshot, forked):
        for name, value in keys.items():
            assert_array_equal(sim.read(name)[name], value)
        sim.step()
    for sim in (restored, snapshot, forked):
        assert_array_equal(sim.read('qpos')['qpos'], saved.read('qpos')['qpos'])
    assert_array_equal(some.read('qpos')['qpos'][1], saved.read('qpos')['qpos'][1])


def test_digest_is_the_same_for_equal_options_and_differs_for_others():
    source, _ = scene(MIXED)
    first, second, other = (_built(source, ratio) for ratio in (2., 2., 1.5))
    digest = model_digest(checkpoint._contract(first)[0])
    assert digest == model_digest(checkpoint._contract(second)[0])
    assert digest != model_digest(checkpoint._contract(other)[0])


def test_a_file_with_other_options_is_refused(tmp_path):
    source, _ = scene(MIXED)
    path = tmp_path / 'state.bin'
    _built(source).save(path)
    with pytest.raises(ValueError, match='incompatible archive header'):
        _built(source, ratio=1.5).restore(path)


def _step(model, data, *, beta):
    return model, data, beta


def test_stable_describes_values_not_addresses():
    hooks = (('inserts', 'pgs_clutch', partial(_step, beta=np.array([.5]))),)
    print_ = checkpoint._stable('hooks', hooks)
    assert print_.shape == (32,) and print_.dtype == np.uint8
    assert_array_equal(checkpoint._stable('hooks', deepcopy(hooks)), print_)
    changed = (('inserts', 'pgs_clutch', partial(_step, beta=np.array([.25]))),)
    assert not np.array_equal(checkpoint._stable('hooks', changed), print_)
    # Numbers, text and numeric arrays keep their own bytes, so earlier digests do not change.
    for value in (1.5, np.arange(3), 'pgs', ('a', 'b'), (1, 2)):
        assert checkpoint._stable('plain', value) is None
    # A ragged nesting is described instead of failing in numpy.
    assert checkpoint._stable('ragged', ((1, 2), (3,))).shape == (32,)


def test_a_value_with_no_stable_description_is_refused():
    with pytest.raises(ValueError, match="static configuration 'lock' cannot be saved"):
        checkpoint._stable('lock', (threading.Lock(),))
    loop = {}
    loop['self'] = loop
    with pytest.raises(ValueError, match='refers to itself'):
        checkpoint._stable('loop', loop)


SLIDER = '''<mujoco><option gravity="0 0 0" timestep=".002"/><worldbody><body>
  <joint type="slide" axis="0 1 0"/><geom size=".1" mass="1"/>
</body></worldbody></mujoco>'''
# 'simulated-trn': the trainium code with its launches in the NKI simulator (tests/support/simulated_trainium.py).
DEVICES = ['reference', pytest.param('sim', marks=pytest.mark.simulator),
           pytest.param('simulated-trn', marks=pytest.mark.simulator), pytest.param('trn', marks=pytest.mark.chip)]


@contextmanager
def _device(name):
    """Yield the device to build Sims on; 'simulated-trn' is trainium inside ``simulated_trainium.trainium()``."""
    if name != 'simulated-trn':
        yield name
        return
    from tests.support.simulated_trainium import trainium

    with trainium():
        yield 'trn'


def _pushed(fy, device='reference', *, given=tuple):
    """A slider pushed along y by ``fy`` newtons for ten steps by a ``disturbance_event`` term built from ``given``."""
    import neuron_sim as ns

    push = ns.ops.Use('disturbance_event', start=given((0,)), stop=given((10,)), body_id=given((1,)),
                      local_pos=given(((0., 0., 0.),)), force=given(((0., fy, 0.),)), torque=given(((0., 0., 0.),)))
    return ns.Sim(SLIDER, nenv=2, device=device, options=[ns.rigid.Options(terms=[push])])


def _state(sim):
    return sim.read('time', 'qpos', 'qvel', 'xfrc_applied')


@pytest.mark.parametrize('device', DEVICES)
def test_equal_terms_built_apart_replay_the_same(device):
    """Equal term constants, given as tuples in one Sim and as arrays in the other: the snapshots are equal, the
    restore is accepted and both Sims step the same, bit for bit."""
    with _device(device) as device:
        source, target = _pushed(1., device), _pushed(1., device, given=np.asarray)
        assert source.get_state().to_bytes() == target.get_state().to_bytes()
        source.step(2)
        target.set_state(source.get_state())
        for sim in (source, target):
            sim.step()
        for name, value in _state(source).items():
            assert_array_equal(_state(target)[name], value, strict=True)


@pytest.mark.parametrize('device', DEVICES)
def test_opposite_term_forces_are_refused(device):
    """A snapshot of a Sim pushed the other way is refused before any row changes: the state guide's rule that
    a restore needs the same attached Options covers the constants of the terms."""
    from neuron_sim.errors import StateError

    with _device(device) as device:
        source, target = _pushed(1., device), _pushed(-1., device)
        state = source.get_state()
        assert state.to_bytes() != target.get_state().to_bytes()
        target.step()
        before = _state(target)
        with pytest.raises(StateError, match='constants of term disturbance_event differ'):
            target.set_state(state)
        for name, value in _state(target).items():
            assert_array_equal(value, before[name], strict=True)
        target.step()
        assert (target.read('qvel')['qvel'][:, 0] < 0).all()


def test_configure_counts_in_the_check(tmp_path):
    """The record holds the effective constants: those of attach with every configure() applied."""
    from neuron_sim.errors import StateError

    source = _pushed(1.)
    source.configure('disturbance_event', force=((0., -1., 0.),))
    path = tmp_path / 'state.bin'
    source.save(path)
    with pytest.raises(StateError, match='constants of term disturbance_event differ'):
        _pushed(1.).restore(path)
    _pushed(-1.).restore(path)
    reconfigured = _pushed(2.)
    reconfigured.configure('disturbance_event', force=[[0, -1, 0]])
    reconfigured.restore(path)
    branch = source.fork(path)
    for sim in (source, reconfigured, branch):
        sim.step()
    for sim in (reconfigured, branch):
        assert_array_equal(sim.read('qvel')['qvel'], source.read('qvel')['qvel'], strict=True)


def test_other_terms_are_refused(tmp_path):
    from neuron_sim.errors import StateError

    plain = Sim(SLIDER, 2, 'reference')
    pushed = _pushed(1.)
    with pytest.raises(StateError, match=r'saved disturbance_event \(before\), this Sim none'):
        plain.set_state(pushed.get_state())
    with pytest.raises(StateError, match=r'saved none, this Sim disturbance_event \(before\)'):
        pushed.set_state(plain.get_state())
