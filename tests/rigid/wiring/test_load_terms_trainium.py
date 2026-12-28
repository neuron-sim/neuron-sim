"""The rigid load terms on device "trainium".

A load term runs on the host before each step and computes its load from the bodies as the coming step starts.
On trainium it takes them from ``launcher.kinematics``, which runs the kinematics, centre-of-mass and com_vel
passes of the step on the resident batch into scratch storage (the poses the batch holds after a step are those
that step started from, one step behind, zero before the first step). ``compare`` steps a Sim with one term on a
device next to the same Sim on cpu, each step from the state of cpu: after every step the term's history and the
stepped state are those of cpu, the body loads within 16 float32 eps of their magnitude (``wrenches``) and the rest
within the bounds of the simulator tests of this folder (``check_term_on_simulator``). No forward runs before the
first step, so the first load is taken from the state alone. ``noninertial_frame_load`` also runs next to body
records (``body_override`` with doubled masses and moved centres of mass), which the term and the centre-of-mass
pass read from the resident batch on trainium, on the free and hinged bodies of
``tests/runtime/test_resident_kinematics.py`` (the pendula have gravity compensation, which trainium refuses next to
body records).

The simulator test runs ``compare`` on ``tests.support.simulated_trainium`` (the trainium code with its launches
in the NKI simulator); ``tests/chip/rigid/test_load_terms_resident.py`` runs it on a NeuronCore.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops, rigid
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.rigid.wiring import term_state
from neuron_sim.sim import Sim
from tests.rigid.wiring import (test_body_drag_view, test_correlated_external_load, test_disturbance_envelope,
                                test_impulse_envelope, test_noninertial_frame_load, test_spatial_load_regions)
from tests.rigid.wiring.test_disturbance_event import EVENT, MODEL, NENV

CASES = {
    'body_drag_view': test_body_drag_view.CONSTANTS,
    'correlated_external_load': test_correlated_external_load.CONSTANTS,
    'disturbance_envelope': test_disturbance_envelope._constants(knots=None, values=None),
    'disturbance_event': EVENT,
    'impulse_envelope': test_impulse_envelope.CONSTANTS,
    'noninertial_frame_load': test_noninertial_frame_load.CONSTANTS,
    'spatial_load_regions': test_spatial_load_regions.CONSTANTS,
}
STEPS = 3


def build(name, device, records=False):
    """A Sim on ``device`` with the term ``name`` switched on and a user load on body 1; no forward has run. With
    ``records`` the model is the one of ``test_resident_kinematics``, moving, with body records."""
    from tests.runtime import test_resident_kinematics as bodies

    if not records:
        sim = Sim(ns.asset(MODEL), NENV, device)
        sim.attach(rigid.Options(terms=(ops.Use(name, **CASES[name]),)))
    else:
        sim = Sim(bodies.XML, NENV, device)
        given = bodies.records(NENV)
        given['body_mass'] = 2 * model_overrides(sim._model, NENV, np.float32, ('body_mass',))['body_mass']
        sim.attach(rigid.Options(terms=(ops.Use(name, **CASES[name]),), body_override=given))
        sim.write(**bodies.state(NENV, 0))
    seed = np.zeros_like(sim.read('xfrc_applied')['xfrc_applied'])
    seed[:, 1, 2] = .5
    sim.write(xfrc_applied=seed)
    return sim


def history(sim, name):
    """The history fields of the term ``name`` on ``sim``."""
    rigid = sim.solver('rigid')
    return rigid.read(*(field for field in rigid.fields if field.startswith(f'{name}_')))


def wrenches(actual, expected, message):
    """Body loads ``(..., nbody, 6)``: each force and each torque within 16 float32 eps of 1 + its magnitude.

    A component of a load is a sum of terms as large as the load, so its rounding scales with the load's magnitude,
    not its own: in the third step of noninertial_frame_load on the pendula a force (-0.0247, 7.54, 43.0) is
    1.1e-5 apart in its first component on the simulator, 2.1 eps of 1 + |force| (93 eps of 1 + |component|)."""
    for half in (slice(0, 3), slice(3, 6)):
        value = np.asarray(expected[..., half], np.float64)
        error = np.linalg.norm(actual[..., half] - value, axis=-1)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.linalg.norm(value, axis=-1))
        assert (error <= bound).all(), (message, float((error / bound).max()))


def compare(name, device, records=False):
    """``STEPS`` steps of the term ``name`` on ``device`` and on cpu (``records``: see ``build``): after every step
    the term's body loads and ``xfrc_applied`` within the bound of ``wrenches``, its other history within 1e-5 and
    ``qpos`` and ``qvel`` within 1e-4 (relative and absolute, the bounds of ``check_term_on_simulator``); some step
    loads the bodies.

    Every step after the first starts on ``device`` from the state of cpu: its ``qpos``, ``qvel``, ``time``,
    ``xfrc_applied`` and the term's history are written into the Sim on ``device``. The kernels of the rigid step
    round apart from NumPy within float32, and that grows along a trajectory, so each step is compared from the same
    state. The write leaves the stored poses behind the state, as a step does: the term has to take the bodies from
    the state itself."""
    on_device, on_host = build(name, device, records), build(name, 'cpu', records)
    nbody = on_host._model.nbody
    loaded = False
    for step in range(STEPS):
        if step:
            on_device.write(**on_host.read('qpos', 'qvel', 'time', 'xfrc_applied'))
            on_device.solver('rigid').write(**history(on_host, name))
        on_device.step()
        on_host.step()
        actual, expected = history(on_device, name), history(on_host, name)
        actual['xfrc_applied'], expected['xfrc_applied'] = (sim.read('xfrc_applied')['xfrc_applied']
                                                            for sim in (on_device, on_host))
        for field, value in expected.items():
            if value.dtype.kind in 'ub':
                np.testing.assert_array_equal(actual[field], value, err_msg=f'{step} {field}')
            elif value.shape[-2:] == (nbody, 6):
                wrenches(actual[field], value, f'{step} {field}')
            else:
                assert_allclose(actual[field], value, rtol=1e-5, atol=1e-5, err_msg=f'{step} {field}')
        loaded |= bool(np.any(expected[f'{name}_load'] != 0))
        actual, expected = on_device.read('qpos', 'qvel'), on_host.read('qpos', 'qvel')
        for field in actual:
            assert_allclose(actual[field], expected[field], rtol=1e-4, atol=1e-4, err_msg=f'{step} {field}')
    assert loaded


def test_every_load_term_has_a_case():
    assert set(CASES) == set(term_state.TERM_STATE)


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_load_term_attaches_on_trainium(name):
    """Attaching a load term on a trainium Sim declares its history; nothing refuses it."""
    from tests.support.simulated_trainium import trainium

    with trainium():
        sim = build(name, 'trainium')
        assert f'{name}_load' in sim.solver('rigid').fields


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_load_term_on_simulated_trainium(name):
    from tests.support.simulated_trainium import trainium

    with trainium():
        compare(name, 'trainium')


@pytest.mark.simulator
def test_load_term_with_body_records_on_simulated_trainium():
    """Next to body records, as on cpu; and the trainium path gives the simulator's results bit for bit over the
    same steps (the same kernels and host code, the body poses taken in scratch storage instead of a copy)."""
    from tests.support.simulated_trainium import trainium

    name = 'noninertial_frame_load'
    with trainium() as runtime:
        compare(name, 'trainium', records=True)
        sims = [build(name, 'trainium', True), build(name, 'sim', True)]
        for step in range(STEPS):
            for sim in sims:
                sim.step()
            (actual, mine), (expected, theirs) = ((history(sim, name), sim.read('qpos', 'qvel', 'xfrc_applied'))
                                                  for sim in sims)
            for field, value in {**expected, **theirs}.items():
                np.testing.assert_array_equal({**actual, **mine}[field], value, err_msg=f'{step} {field}')
    assert 'body_override_com_pos' in runtime.executed
