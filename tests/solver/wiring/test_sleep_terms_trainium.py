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
joint hooks, ``Sleep(source="noslip")``) run on trainium as a host stage of the resident step:
tests/solver/wiring/test_variants_trainium.py.
"""

from importlib import import_module

import pytest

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
    assert not runtime.recompiled(), f'{term}: compiled again after the first step {runtime.recompiled()}'
