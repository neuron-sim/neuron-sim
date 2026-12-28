"""The sleep before terms on a trainium Sim, and what the trainium step still refuses, with its reason.

The terms of ``Sleep(supports=..., contacts=..., targets=..., gravity=True)`` run on the host before each step;
they read and write the sleep fields through the solver handle (``sim.read`` / ``sim.write`` of the resident
batch on trainium) and launch their kernels on the Sim's device. The step only carries their state, so the plain
sleep advance (its resident program on trainium) runs with the extra fields as carried state. Each scenario is
the term's simulator test (``tests/solver/wiring/test_<term>.py``) run on a trainium Sim whose launches run in
the NKI simulator (``tests.support.simulated_trainium``): the term's kernel builds and launches, its NumPy
reference never runs, the sleep advance runs as the resident ``step_sleep`` launch, and the fields agree with
the cpu Sim within the kernel tests' bound. Not a chip run: the chip test is tests/chip/solver/test_sleep_terms_trainium.py.

The variants whose hooks run inside a stage of the step (PGS, TGS and NoSlip variants, sleep decision, wake and
joint hooks, ``Sleep(source="noslip")``) and the in-step sensor operators stay refused on trainium at attach:
the launcher runs each stage of a trainium step as a resident program and has no host stage.
"""

from importlib import import_module

import numpy as np
import pytest

from neuron_sim.sim import Sim
from neuron_sim.solver.solver import DistancePairs, Options, Sleep, SleepEnergyLimits
from tests.solver.wiring import _sleep_device

TERMS = ('sleep_gravity_change', 'sleep_moving_frame', 'island_impulse_wake', 'sleep_support_loss',
         'sleep_constraint_target')


def on_trainium(monkeypatch):
    """Make ``_sleep_device.check`` run its device side on ``"trn"``; the results stay under ``"sim"`` for the
    simulator tests' own assertions."""
    check = _sleep_device.check

    def trn(names, make, act, read):
        results = check(names, make, act, read, device='trn')
        return {'sim': results['trn'], 'reference': results['reference']}

    monkeypatch.setattr(_sleep_device, 'check', trn)


@pytest.mark.simulator
@pytest.mark.parametrize('term', TERMS)
def test_sleep_term_on_simulated_trainium(term, monkeypatch):
    from tests.support.simulated_trainium import trainium

    on_trainium(monkeypatch)
    with trainium() as runtime:
        getattr(import_module(f'tests.solver.wiring.test_{term}'), f'test_{term}_on_simulator')()
    assert 'step_sleep' in runtime.executed and runtime.operators >= 1, (runtime.executed, runtime.operators)


XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><geom type="plane" size="4 4 1"/>
    <body pos="0 0 .19"><freejoint/><geom type="box" size=".2 .2 .2" mass="2"/></body>
  </worldbody></mujoco>'''
SLIDE = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><body pos="0 0 1"><joint type="slide" axis="1 0 0" frictionloss="2"/><geom size=".1" mass="1"/></body>
  </worldbody></mujoco>'''
STAGE = ('runs inside the step, in the host form of its stage .* on device "trainium" each stage of the step is a '
         'resident program on the device batch and the launcher has no host stage')
REFUSED = {
    'pgs_contact': (XML, dict(method='pgs', pgs_contact='anisotropic')),
    'noslip': (XML, dict(noslip_iterations=2, noslip='sweep')),
    'tgs_friction': (XML, dict(method='tgs', tgs_friction='stick')),
    'joint_loss': (SLIDE, dict(method='tgs', joint_loss=True)),
    'distance_pairs': (XML, dict(method='tgs', distance_pairs=DistancePairs(
        bodies=[[0, 1]], anchors=np.zeros((1, 2, 3)), lower=0, upper=1))),
}


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(REFUSED))
def test_in_step_solver_variants_are_refused_on_trainium(name):
    """A variant whose hooks run inside a stage of the step is refused when it attaches to a trainium Sim, with
    the precise reason (no host stage in the trainium step, no resident program of the stage with it)."""
    from tests.support.simulated_trainium import trainium

    source, options = REFUSED[name]
    with trainium(), pytest.raises(NotImplementedError, match=STAGE):
        Sim(source, 1, 'trn', options=(Options(**options),))


@pytest.mark.simulator
def test_sleep_hooks_and_sensor_terms_are_refused_on_trainium():
    """A sleep decision hook runs inside the sleep advance and the in-step sensor operators inside the host stage
    sensor_terms: both stay refused on trainium, with the reason."""
    from neuron_sim import sensors
    from tests.solver.sleep.test_step_sleep_behaviour import PARAMS
    from tests.solver.sleep.test_step_sleep_behaviour import XML as SLEEP
    from tests.support.simulated_trainium import trainium

    with trainium():
        with pytest.raises(NotImplementedError, match=STAGE):
            Sim(SLEEP, 1, 'trn', options=(Options(sleep=Sleep(nbody=3, decision='island_energy',
                                                               energy=SleepEnergyLimits(1.), **PARAMS)),))
        with pytest.raises(NotImplementedError, match='run inside the step, in the host stage sensor_terms'):
            Sim(SLEEP, 1, 'trn', options=(sensors.Options(observation_noise=dict(
                noise_scale=0, drift_scale=0, retention=1, bounds=(-1, 1))),))
