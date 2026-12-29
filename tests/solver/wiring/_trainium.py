"""Replay a solver variant's simulator test on a trainium Sim whose launches run in the NKI simulator.

A PGS, TGS or NoSlip variant, a sleep decision, wake or joint hook and ``Sleep(source="noslip")`` put a host stage
into the step: the stage's host form (the reference solve or sleep step with the variant's hooks) runs at its place
in the step and the hooks launch their operators' kernels on the Sim's device. On ``"trainium"`` that stage is a
host stage of the resident step (``plan.Implementation.host_trainium``): its ports are copied off the resident batch,
the host form runs, and what it writes goes back before the next launch.

:func:`check` proves that for one variant from its own simulator test (``'module::function'``), which compares the
simulator with cpu within that test's bounds and checks where the operators ran (kernel built, NumPy reference never
called on the simulator):

1. The test runs as written (on the simulator), every Sim it makes on the simulator with an in-step host stage
   recorded after each step (:data:`FIELDS`, and every field of the solver and sensors handles), then stepped
   :data:`STEPS` more times.
2. The test runs again inside ``tests.support.simulated_trainium``, every Sim it makes on the simulator with an
   in-step host stage made on ``"trainium"`` instead (helper Sims without one stay on the simulator). The test's
   own checks pass there: its cpu bounds and its routing (the hooks' kernels build and launch on the NeuronCore,
   their NumPy references never run). Every record equals the simulator's bit for bit (NaN equal to NaN), over the
   test's steps and the :data:`STEPS` more: both runs launch the same kernels on the same float32 inputs and the
   host stage computes on the same values, so a field read off or written into the resident batch wrongly, or at
   the wrong place in the step, shows as a difference. Each trainium step runs the variant's stage as
   ``execution="host"`` and every other stage as a resident launch (``"chip"``).

The in-step sensor operators (``sensor_terms``) are replayed the same way (tests/sensors/wiring/
test_sensor_terms_trainium.py). Not a chip run: :func:`check_chip` is the chip form, run by
``tests/chip/solver/test_variants_trainium.py`` and ``tests/chip/sensors/test_sensor_terms_trainium.py``.
"""

import contextlib
import importlib
from unittest import mock

import numpy as np

STEPS = 2
FIELDS = ('qpos', 'qvel', 'qacc', 'qfrc_constraint', 'efc_force', 'sensordata', 'time')
STAGES = frozenset(('pgs_solve', 'step_tgs', 'step_noslip', 'step_sleep', 'sensor_terms'))


def _function(test):
    module, name = test.split('::')
    return getattr(importlib.import_module(module), name)


def hosted(sim):
    """The segments of ``sim``'s step that are in-step host stages (``Implementation.host_trainium``)."""
    from neuron_sim.runtime import plan

    return {item.binding.segment for item in plan.declarations(sim._model)
            if getattr(getattr(item, 'implementation', None), 'host_trainium', False)} & STAGES


class Recorder:
    """Records of every replayed Sim after each step, and the route (segment, execution) of each step."""

    def __init__(self):
        self.sims, self.records, self.routes = [], [], []

    def snapshot(self, sim):
        record = {}
        for field in FIELDS:
            with contextlib.suppress(ValueError, KeyError):
                record.update(sim.read(field))
        for topic in ('solver', 'sensors'):
            with contextlib.suppress(KeyError, ValueError, NotImplementedError, AttributeError):
                record.update({f'{topic}.{name}': value for name, value in sim.solver(topic).read().items()})
        self.records.append({name: np.array(value) for name, value in record.items()})
        run = sim.last_run() or {}
        self.routes.append((sim._device, tuple((step['segment'], step['execution']) for step in run.get('steps', ()))))


@contextlib.contextmanager
def _patched(recorder, device):
    from neuron_sim.sim import Sim

    init, step = Sim.__init__, Sim.step

    def sim_init(self, source, nenv=1, made='cpu', *args, **kwargs):
        init(self, source, nenv, made, *args, **kwargs)
        if self._device == 'sim' and hosted(self):
            if device == 'trn':
                init(self, source, nenv, 'trn', *args, **kwargs)
            recorder.sims.append(self)

    def sim_step(self, *args, **kwargs):
        result = step(self, *args, **kwargs)
        if self in recorder.sims:
            recorder.snapshot(self)
        return result

    with mock.patch.object(Sim, '__init__', sim_init), mock.patch.object(Sim, 'step', sim_step):
        yield


def replay(test, device, steps=STEPS, **arguments):
    """Run ``test`` (with ``arguments``) with every Sim it makes on the simulator with an in-step host stage made on
    ``device``; then step each of them ``steps`` more times. Returns the :class:`Recorder` (``own``: the number of the
    test's records)."""
    recorder = Recorder()
    with _patched(recorder, device):
        _function(test)(**arguments)
        recorder.own = len(recorder.records)
        for sim in list(recorder.sims):
            for _ in range(steps):
                sim.step()
    return recorder


def same(actual, expected, message):
    """Records with the same keys and values, bit for bit (NaN equal to NaN), dtypes and shapes included."""
    assert len(actual) == len(expected), (message, len(actual), len(expected))
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.keys() == want.keys(), (message, index, got.keys() ^ want.keys())
        for key, value in want.items():
            np.testing.assert_array_equal(got[key], value, err_msg=f'{message}: record {index}, {key}', strict=True)


def _routed(trn):
    """Every trainium step ran an in-step host stage on the host and every other stage as a resident launch."""
    for made, route in trn.routes:
        assert made == 'trn', made
        host = {segment for segment, execution in route if execution == 'host'}
        assert host and host <= STAGES, route
        assert all(execution in ('host', 'chip') for _, execution in route), route


def check(test, steps=STEPS, *, kernels=True, **arguments):
    """:func:`replay` ``test`` on the simulator and on simulated trainium; the records agree bit for bit and every
    trainium step runs the variant's stage on the host and the rest of the step as resident launches. With
    ``kernels`` the hooks launched at least one standalone kernel on the NeuronCore (``False`` for a variant whose
    hook has no kernel). Returns ``(sim, trn)`` recorders."""
    from tests.support.simulated_trainium import trainium

    sim = replay(test, 'sim', steps, **arguments)
    assert sim.records, f'{test} steps no Sim with an in-step host stage'
    with trainium() as runtime:
        trn = replay(test, 'trn', steps, **arguments)
    assert trn.own == sim.own, (trn.own, sim.own)
    assert runtime.operators >= 1 if kernels else runtime.operators == 0, runtime.operators
    assert not runtime.recompiled(), f'{test}: compiled again after the first step {runtime.recompiled()}'
    _routed(trn)
    same(trn.records, sim.records, f'{test}: trainium against the simulator')
    return sim, trn


def check_chip(test, steps=STEPS, **arguments):
    """:func:`check` on a NeuronCore: the test's own checks pass with the variant's Sims on the chip, and the records
    match the simulator's within ``tests.actuation.wiring.device_routing.bound`` (rtol 1e-4, atol 1e-5 of each
    environment's row, the bound of the PGS and actuation simulator tests against cpu): the chip and the NKI
    simulator round alike only to a bound."""
    from tests.actuation.wiring.device_routing import close

    sim = replay(test, 'sim', steps, **arguments)
    trn = replay(test, 'trn', steps, **arguments)
    assert trn.own == sim.own and len(trn.records) == len(sim.records), (trn.own, sim.own)
    _routed(trn)
    close(trn.records, sim.records, f'{test}: trainium against the simulator')
    return sim, trn
