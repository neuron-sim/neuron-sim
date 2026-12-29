"""The terms of joined links on a NeuronCore, with the joined topics resident on the device.

Each scene of tests/coupling/wiring/test_joined_trainium.py is built on device "trainium": the joined topics are
placed in device memory, the term reads their state from the resident batch, launches its kernels on the core and
writes the state back, and the resident programs step from what it wrote. ``compare`` runs the call of the row and
the coupled steps next to the same scene on cpu (the simulator for the scenes with a cable, which has no cpu step),
every written field within 16 float32 eps of 1 + |value|, the bound of the simulator tests (with ``compare``'s
propagated bounds for the velocities made from positions and for the body load). The scenes with cloth
step the resident cloth program that takes ``cloth_applied_force``, the cable scenes with node temperatures carry
``cable_node_temperature`` in the resident cable batch, and pbd_fem_interface launches the kernel of its start stage
inside the trainium step. rigid_fem_cable_joint and rigid_cloth_cable_joint take the bodies from the kinematics
passes of the step run on the resident batch into scratch storage; their scenes take twenty coupled steps, and
``follow`` runs them over ``FOLLOW`` coupled steps with a moving body. Every run binds the next cable frame after
each step, as ``Scene.step`` does (``advance``).

First run on a NeuronCore on 2026-12-29 (trn2): fem_pbd_binding, rigid_fem_cable_joint and sph_cable_load were
then over the single-value bound by cancellation, and take the propagated bounds of ``compare`` (the derivations
and the chip numbers are at ``SCENES``); sph_cloth_cable_step blew up at the cable model's timestep on every device
and now steps at ``STEADY``.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cloth.wiring import case as cloth_case
from tests.cloth.wiring.test_cloth_mass_load import LOAD
from tests.coupling.wiring.test_joined_trainium import BODY_TERMS, FOLLOW, SCENES, compare, follow, heated_cable
from tests.cable.core.test_step_cable_behaviour import XML as CABLE_XML
from tests.coupling.wiring.test_cloth_pbd_heat import NENV as THREE

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', sorted(SCENES))
def test_joined_term_on_trainium(name):
    compare(SCENES[name], 'trn')


@pytest.mark.parametrize('name', BODY_TERMS)
def test_body_term_follows_the_bodies_on_trainium(name):
    """The two terms that take the bodies as the coming step starts (from the kinematics passes of the step, run on
    the resident batch into scratch storage) over ``FOLLOW`` coupled steps with a moving body, each Sim stepping on
    its own (``follow``): every field the row writes within the kernel bound of the simulator's."""
    follow(name, 'trainium', FOLLOW[name])


def _cloth_steps(device, steps=2):
    """The cloth panel with a mass load (gravity and a traction) on ``device``: ``steps`` steps, the positions,
    velocities and the added-force accumulator after each."""
    from neuron_sim.sim import Sim

    model, snapshot = cloth_case.panel(THREE)
    sim = Sim(cloth_case.XML, THREE, device)
    sim.attach(ns.cloth.Options(model, snapshot, terms=(ops.Use('cloth_mass_load', **LOAD),)))
    frames = []
    for _ in range(steps):
        sim.step()
        frames.append(sim.solver('cloth').read('position', 'velocity', 'cloth_applied_force'))
    return frames


def test_cloth_load_term_steps_on_trainium_as_on_cpu():
    """A cloth load term on trainium: the host term adds its force to ``cloth_applied_force`` in the resident batch
    and the resident cloth program adds it to the step and zeroes it, as the wired host step of cpu does. The first
    step is compared within the cloth kernel bound (16 float32 eps of 1 + |value|); every step leaves the
    accumulator zero."""
    frames, expected = _cloth_steps('trainium'), _cloth_steps('cpu')[0]
    for frame in frames:
        np.testing.assert_array_equal(frame['cloth_applied_force'], 0.)
    for name in ('position', 'velocity'):
        value = expected[name].astype(np.float64)
        error = np.abs(frames[0][name] - value) / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
        assert error.max() <= 1, (name, float(error.max()))


def test_cable_heat_on_trainium_as_on_the_simulator():
    """The cable keeping node temperatures (cable_heat) on trainium: the resident batch carries
    ``cable_node_temperature`` and the term advances it as on the simulator."""
    from neuron_sim.sim import Sim

    results = []
    for device in ('trainium', 'sim'):
        sim = Sim(CABLE_XML, THREE, device)
        sim.attach(heated_cable())
        for _ in range(2):
            sim.step()
            sim.solver('cable').write()
        results.append(sim.solver('cable').read('cable_node_temperature')['cable_node_temperature'])
    actual, expected = results
    value = expected.astype(np.float64)
    error = np.abs(actual - value) / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
    assert error.max() <= 1, float(error.max())
