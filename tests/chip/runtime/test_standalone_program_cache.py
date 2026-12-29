"""The standalone program cache on a NeuronCore (tests/runtime/test_standalone_program_cache.py).

A host stage's operator that rebuilds its kernel on every call (``drive_slew.run``) launches the program compiled for
the first build: one compile however many launches, and the cached program gives the bits of a fresh compile of the
same kernel. Replayed as a host stage of a trainium step (the ``drive_slew`` wiring test, as
tests/chip/actuation/test_on_trainium.py does), each Sim compiles only in its first step.

Written before a chip run: verified on the simulated trainium runtime only.
"""

import numpy as np
import pytest

from tests.runtime.test_standalone_program_cache import _slew

pytestmark = pytest.mark.chip


def _counting(monkeypatch):
    from neuron_sim.runtime import device, executor

    counts = {}
    compile_ = device._compile

    def counted(kernel):
        counts[kernel.segment] = counts.get(kernel.segment, 0) + 1
        return compile_(kernel)

    monkeypatch.setattr(device, '_compile', counted)
    monkeypatch.setattr(executor, '_COMPILED', {})
    return counts


def test_a_rebuilt_kernel_runs_the_first_program_with_the_bits_of_a_fresh_compile(monkeypatch):
    from neuron_sim.actuation.drives.drive_slew import kernel as slew
    from neuron_sim.runtime import executor

    counts = _counting(monkeypatch)
    with executor.using('trn') as scope:
        cached = [slew.run(*_slew(4, seed)) for seed in range(3)]
    assert scope.launches == 3 and counts == {'drive_slew': 1}, (scope.launches, counts)
    monkeypatch.setattr(executor, '_COMPILED', {})
    with executor.using('trn'):
        fresh = slew.run(*_slew(4, 2))
    assert counts == {'drive_slew': 2}, counts
    for name in fresh._fields:
        np.testing.assert_array_equal(getattr(cached[2], name), getattr(fresh, name), strict=True)


def test_a_host_stage_step_compiles_nothing_after_the_first(monkeypatch):
    from neuron_sim.sim import Sim
    from tests.actuation.wiring import device_routing
    from tests.actuation.wiring.test_on_trainium import CASES

    counts = _counting(monkeypatch)
    steps, step = {}, Sim.step

    def counted(self, *args, **kwargs):
        before = sum(counts.values())
        result = step(self, *args, **kwargs)
        steps.setdefault(id(self), []).append(sum(counts.values()) - before)
        return result

    monkeypatch.setattr(Sim, 'step', counted)
    trn = device_routing.replay('drive_slew', CASES['drive_slew'], 'trn', 2)
    assert 'drive_slew' in trn.launches and counts.get('drive_slew') == 1, (trn.launches, counts)
    assert steps and all(len(made) > 1 and made[0] and not any(made[1:]) for made in steps.values()), steps
