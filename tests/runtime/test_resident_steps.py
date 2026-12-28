"""The resident programs of trainium over twenty steps, next to the simulator.

On trainium the step state of a deformable topic stays in device memory between steps: its resident program reads
what the last step committed. ``trajectory`` steps one topic alone (the unit scenes of the joined-link tests) on
trainium code whose launches run in the NKI simulator (tests/support/simulated_trainium.py) and on the simulator,
and after every step its state, ``qpos`` and ``time`` are the simulator's within 16 float32 eps of 1 + |value|, the
kernel bound of those tests. The cable, which binds a frame after each step, has its own test
(tests/cable/core/test_cable_resident_steps.py).

The plain cloth, FEM, SPH, MPM and PBD steps give the simulator's values bit for bit. A cloth that keeps a term steps
with the wired host step on the simulator and with the resident program that takes ``cloth_applied_force`` on
trainium; those agree within 0.03 of the bound after twenty steps.
"""

import numpy as np
import pytest

STEPS = 20


def _scenes():
    """{name: (model, nenv, Options factory, topic, fields)}."""
    import neuron_sim as ns
    from tests.cloth.wiring import case as cloth_case
    from tests.coupling.wiring import test_joined_trainium as joined

    def cloth():
        model, snapshot = cloth_case.panel(joined.THREE)
        return ns.cloth.Options(model, snapshot)

    return {
        'cloth': (cloth_case.XML, joined.THREE, cloth, 'cloth', ('position', 'velocity')),
        'cloth_with_term': (cloth_case.XML, joined.THREE, lambda: joined.cloth_options(joined.ZERO_LOAD), 'cloth',
                            ('position', 'velocity', 'cloth_applied_force', 'cloth_temperature')),
        'fem': (joined.FEM_XML, joined.NENV, joined.fem_options, 'fem', ('position', 'velocity')),
        'sph': (cloth_case.XML, joined.THREE, lambda: joined.sph_options(joined.THREE), 'sph', ('pos', 'vel')),
        'mpm': (joined.MPM_XML, joined.NENV, joined.mpm_options, 'mpm', ('particle_position', 'particle_velocity')),
        'pbd': (cloth_case.XML, joined.THREE, lambda: joined.pbd_options(joined.THREE), 'pbd', ('position', 'velocity')),
    }


NAMES = ('cloth', 'cloth_with_term', 'fem', 'sph', 'mpm', 'pbd')


def trajectory(name, device, steps=STEPS):
    """The fields of scene ``name`` with ``qpos`` and ``time`` after each of ``steps`` steps on ``device``."""
    from neuron_sim.sim import Sim

    xml, nenv, options, topic, fields = _scenes()[name]
    sim = Sim(xml, nenv, device)
    sim.attach(options())
    frames = []
    for _ in range(steps):
        sim.step()
        values = {key: np.array(value, copy=True) for key, value in sim.solver(topic).read(*fields).items()}
        frames.append(values | sim.read('qpos', 'time'))
    return frames


def check(actual, expected):
    """Every step of ``actual`` within 16 float32 eps of 1 + |value| of ``expected``; the state moved."""
    for step, (got, want) in enumerate(zip(actual, expected, strict=True), 1):
        for key, value in want.items():
            assert got[key].shape == value.shape, (step, key)
            value = np.asarray(value, np.float64)
            assert np.isfinite(value).all() and np.isfinite(got[key]).all(), (step, key)
            error = np.abs(got[key] - value) / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
            assert error.max() <= 1, (step, key, float(error.max()))
    first, last = expected[0], expected[-1]
    assert any(not np.array_equal(first[key], last[key]) for key in first if key not in ('qpos', 'time'))


@pytest.mark.simulator
@pytest.mark.parametrize('name', NAMES)
def test_resident_program_steps_as_on_the_simulator(name):
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        actual = trajectory(name, 'trn')
    check(actual, trajectory(name, 'sim'))
    assert runtime.executed
