"""Replay an actuation wiring test with every Sim on the simulator, and check that the step ran one operator's kernel.

An operator of the drive chain (``Options(drive=...)``, ``Options(inserts=...)``) or a PD law (``Options(pd_law=...)``)
runs on the host between the simulator's kernels. Its wiring calls ``ops.run(name, ..., device=device)`` with the
Sim's device, so on the simulator the operator's own kernel runs there and its NumPy reference does not.

:func:`check` proves that for one operator. It runs the operator's own cpu wiring test twice, once as written and once
with every Sim the test makes on the simulator, and records the Sim fields and the actuation solver state after every
``Sim.step``. The test's own checks compare with the NumPy reference bit for bit, so they are not asked to pass on the
simulator (an ``AssertionError`` of the test ends that run; the steps recorded before it are compared); any other error
is raised. On the simulator, inside the steps:

- the operator's NumPy reference (its ``reference.py``) is never entered;
- a kernel of the operator is launched (a launch whose kernel segment is the operator's);
- on cpu no kernel of the operator is launched.

Each record of the simulator run then matches the cpu run's: integer and boolean fields equal, real fields within
``ATOL + RTOL * max |value|`` of each environment's row (:func:`bound`), with ``RTOL`` and ``ATOL`` the bound of the
actuation step on the simulator against the cpu step (``tests/actuation/wiring/test_implicit_pd_ball.py``).
"""

import contextlib
import importlib
import sys
from pathlib import Path
from unittest import mock

import numpy as np

RTOL, ATOL = 1e-4, 1e-5
FIELDS = ('ctrl', 'act', 'act_dot', 'qpos', 'qvel', 'actuator_force', 'qfrc_actuator')


def bound(expected):
    """``ATOL + RTOL * max |expected|`` over each environment's row of a field, broadcast to the field.

    The simulator's float32 sums differ from the reference's in the last bits of their largest terms, so an entry that
    cancels to near zero (an off-diagonal of the inverse inertia) carries the error of the row's scale, not its own.
    """
    expected = np.asarray(expected, dtype=np.float64)
    if expected.ndim < 2 or not expected.size:
        return ATOL + RTOL * np.abs(expected).max(initial=0)
    scale = np.abs(expected).reshape(len(expected), -1).max(axis=1, initial=0)
    return np.broadcast_to((ATOL + RTOL * scale).reshape(-1, *(1,) * (expected.ndim - 1)), expected.shape)


def _function(test):
    module, name = test.split('::')
    return getattr(importlib.import_module(module), name)


def _reference_files(name):
    """The files of ``name``'s NumPy reference: its reference.py, or the module of a single-file unit."""
    from neuron_sim import ops

    module = ops.locate(name, 'reference')
    return {str(Path(module.__file__).resolve())}


class _Recorder:
    def __init__(self, name):
        self.name, self.records, self.stepping = name, [], 0
        self.reference_calls, self.launches = 0, []
        self.files = _reference_files(name)
        self.sims, self.routes = [], []
        # per record: the index in ``sims`` of the Sim that stepped; the test's own AssertionError that ended it early
        self.stepped, self.ended = [], None

    def profile(self, frame, event, arg):
        if self.stepping and event == 'call' and frame.f_code.co_filename in self.files:
            self.reference_calls += 1

    def snapshot(self, sim):
        record = {}
        for field in FIELDS:
            with contextlib.suppress(ValueError):
                record.update(sim.read(field))
        with contextlib.suppress(KeyError, ValueError, AttributeError):
            record.update({f'actuation.{key}': value for key, value in sim.solver('actuation').read().items()})
        self.records.append(record)
        self.stepped.append(next(index for index, made in enumerate(self.sims) if made is sim))
        run = sim.last_run()
        self.routes.append(tuple((step['segment'], step['execution']) for step in (run or {}).get('steps', ())))


@contextlib.contextmanager
def _patched(recorder, device):
    from neuron_sim.runtime import executor
    from neuron_sim.sim import Sim

    init, step, launch, attach = Sim.__init__, Sim.step, executor.launch, Sim.attach
    # On "trn" a Sim is made on the simulator and moved to trainium when it attaches a chain or a host PD law: the
    # tests' helper Sims (the state the step's actuation sees, the joint inertia) read the host batch.
    made = 'sim' if device == 'trn' else device

    def sim_init(self, source, nenv=1, _device='cpu', *args, **kwargs):
        kwargs.pop('device', None)
        init(self, source, nenv, made, *args, **kwargs)
        self._replayed = (source, nenv, args, kwargs)
        recorder.sims.append(self)

    def sim_attach(self, *options, **kwargs):
        if device == 'trn' and self._device != 'trn' and any(_hosted(option) for option in options):
            source, nenv, args, extra = self._replayed
            init(self, source, nenv, 'trn', *args, **extra)
        return attach(self, *options, **kwargs)

    def sim_step(self, *args, **kwargs):
        recorder.stepping += 1
        try:
            step(self, *args, **kwargs)
        finally:
            recorder.stepping -= 1
        recorder.snapshot(self)

    def counted(kernel, *args):
        if recorder.stepping:
            recorder.launches.append(getattr(kernel, 'segment', None))
        return launch(kernel, *args)

    old = sys.getprofile()
    sys.setprofile(recorder.profile)
    try:
        with (mock.patch.object(Sim, '__init__', sim_init), mock.patch.object(Sim, 'step', sim_step),
              mock.patch.object(Sim, 'attach', sim_attach), mock.patch.object(executor, 'launch', counted)):
            yield
    finally:
        sys.setprofile(old)


def _hosted(options):
    """True for actuation ``Options`` that select a drive chain or a PD law without a device build."""
    from neuron_sim import actuation
    from neuron_sim.actuation.wiring import pd_law

    if not isinstance(options, actuation.Options):
        return False
    law = options._pd_law()
    return bool(options._law() or options._inserts()) or (law is not None and not pd_law.has_device_build(law[1]))


def _chained(sim):
    """True when ``sim`` steps a drive chain or a PD law (the host stage of the actuation topic)."""
    from neuron_sim.actuation.wiring import chain, pd_law

    return chain.declared(sim._model) is not None or pd_law.declared(sim._model) is not None


def replay(name, test, device, steps=0, follow=None, **arguments):
    """Run ``test`` (``'module::function'``) with every Sim on ``device``; return the recorder of ``name``.

    ``steps``: afterwards step every Sim the test made with a drive chain or a PD law ``steps`` more times, in the
    order the test made them, recording each step as the test's own (``len(recorder.own)`` records are the test's).

    ``follow``: the recorder of a replay of the same test on another device. When the test's own exact checks end
    this run early (``recorder.ended``), the Sims it stepped after that point in ``follow`` are stepped here in the
    same order, so that both runs make the same steps and their records line up one for one. On a NeuronCore the
    test's bit-for-bit checks against the NumPy reference can stop it after its first step where the simulator runs
    all of them (its transcendental functions round apart from the host's in the last bits), and the steps it then
    skips are the ones its checks are there for.
    """
    recorder = _Recorder(name)
    with _patched(recorder, device):
        try:
            _function(test)(**arguments)
        except AssertionError as error:
            if device == 'reference':
                raise
            recorder.ended = f'after {len(recorder.records)} step records: {error}'
            if follow is not None:
                for index in follow.stepped[len(recorder.records):follow.own]:
                    if index >= len(recorder.sims):
                        break
                    recorder.sims[index].step()
        recorder.own = len(recorder.records)
        for sim in [sim for sim in recorder.sims if _chained(sim)]:
            for _ in range(steps):
                sim.step()
    return recorder


def check(name, test, segments=None, **arguments):
    """On the simulator ``test``'s steps run ``name``'s kernel and never its reference, and match cpu.

    ``segments`` are the kernel segments that count as the operator's launch (default: ``name``).
    """
    segments = set(segments or (name,))
    cpu = replay(name, test, 'reference', **arguments)
    sim = replay(name, test, 'sim', **arguments)
    assert cpu.records, f'{test} steps no Sim'
    assert cpu.reference_calls, f'{name}: the cpu steps of {test} do not reach the operator'
    assert not segments & set(cpu.launches), (name, cpu.launches)
    assert sim.reference_calls == 0, f'{name}: the simulator steps called the NumPy reference {sim.reference_calls}x'
    assert segments & set(sim.launches), f'{name}: no kernel of the operator launched; launched {set(sim.launches)}'
    # the test's own exact checks may end the simulator run early: its steps up to there are compared
    assert 0 < len(sim.records) <= len(cpu.records), (len(sim.records), len(cpu.records))
    close(sim.records, cpu.records, name)
    return cpu, sim


def close(actual, expected, name):
    """Each record of ``actual`` against the same record of ``expected``: integers equal, floats within
    :func:`bound` (the shorter list sets the count)."""
    for index, (got_record, want_record) in enumerate(zip(actual, expected, strict=False)):
        assert got_record.keys() == want_record.keys(), (index, got_record.keys() ^ want_record.keys())
        for key, value in want_record.items():
            value, got = np.asarray(value), np.asarray(got_record[key])
            message = f'{name}: step record {index}, {key}'
            if value.dtype.kind in 'biu':
                np.testing.assert_array_equal(got, value, err_msg=message)
            else:
                assert got.shape == value.shape, (message, got.shape, value.shape)
                same = (got == value) | (np.isnan(got) & np.isnan(value))
                with np.errstate(invalid='ignore'):     # inf - inf where both hold the same infinity
                    error = np.abs(got.astype(np.float64) - value)
                over = ~same & ~(error <= bound(value))
                assert not over.any(), (f'{message}: {int(over.sum())} of {over.size} off by more than the bound; '
                                        f'first at {np.argwhere(over)[0]}: {got[over][0]} vs {value[over][0]}')


def worst(actual, expected):
    """The largest ``|actual - expected| / bound(expected)`` of each real field over the records (0 where every value
    is the same, NaN for NaN), and the number of integer entries that differ: ``{key: ratio or count}``."""
    out = {}
    for got_record, want_record in zip(actual, expected, strict=False):
        for key, value in want_record.items():
            value, got = np.asarray(value), np.asarray(got_record[key])
            if value.dtype.kind in 'biu':
                out[key] = out.get(key, 0) + int((got != value).sum())
                continue
            same = (got == value) | (np.isnan(got) & np.isnan(value))
            with np.errstate(invalid='ignore'):
                ratio = np.where(same, 0., np.abs(got.astype(np.float64) - value) / bound(value))
            out[key] = max(out.get(key, 0.), float(ratio.max(initial=0.)))
    return out


STEPS = 2


def same(actual, expected, message):
    """Records of two runs with the same keys and the same values, bit for bit (NaN equal to NaN)."""
    assert len(actual) == len(expected), (message, len(actual), len(expected))
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.keys() == want.keys(), (message, index, got.keys() ^ want.keys())
        for key, value in want.items():
            np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(value), err_msg=f'{message}: record {index}, '
                                                                                         f'{key}')


def check_trainium(name, test, segments=None, steps=STEPS, **arguments):
    """On a trainium Sim (``tests.support.simulated_trainium``) ``test``'s steps run ``name``'s kernel and never its
    reference, and give the simulator's results bit for bit, over the test's own steps and ``steps`` more.

    First :func:`check` (cpu against the simulator). Then the test runs with every Sim on ``"trainium"``, each launch
    in the NKI simulator, and on the simulator, each with ``steps`` more steps of every Sim that has a chain or a PD
    law: the trainium run calls no NumPy reference of ``name``, launches its kernel (a standalone launch on the
    NeuronCore, ``runtime.executor``), runs the chain or law as a host stage of the resident step
    (``execution="host"``), and every record equals the simulator's. Both runs launch the same kernels on the same
    float32 inputs; the trainium path reads them from the resident batch and writes the results back, so any copy
    or ordering error shows as a difference. Returns ``(cpu, sim, trn)``.
    """
    from tests.support.simulated_trainium import trainium

    segments = set(segments or (name,))
    cpu, _ = check(name, test, segments, **arguments)
    sim = replay(name, test, 'sim', steps, **arguments)
    with trainium() as runtime:
        trn = _on_trainium(name, test, segments, sim, steps, **arguments)
    assert runtime.operators >= len(trn.launches), (runtime.operators, len(trn.launches))
    assert not runtime.recompiled(), f'{name}: compiled again after the first step {runtime.recompiled()}'
    same(trn.records, sim.records, f'{name}: trainium against the simulator')
    return cpu, sim, trn


def _launches(recorder, segments):
    from collections import Counter

    return Counter(segment for segment in recorder.launches if segment in segments)


def check_chip(name, test, segments=None, steps=STEPS, **arguments):
    """:func:`check_trainium` on a NeuronCore: the same run with every launch on the chip, its records against the
    simulator's within :func:`bound` (the chip and the NKI simulator round alike only to the bound).

    The test's own bit-for-bit checks against the NumPy reference may end the chip run before the simulator's
    (``replay``'s ``follow``): the chip run then makes the simulator run's remaining steps itself, so every step the
    simulator made is compared, integers exactly."""
    segments = set(segments or (name,))
    cpu, _ = check(name, test, segments, **arguments)
    sim = replay(name, test, 'sim', steps, **arguments)
    trn = _on_trainium(name, test, segments, sim, steps, follow=sim, **arguments)
    assert len(trn.records) == len(sim.records), (len(trn.records), len(sim.records))
    close(trn.records, sim.records, f'{name}: trainium against the simulator')
    return cpu, sim, trn


def _on_trainium(name, test, segments, sim, steps, follow=None, **arguments):
    trn = replay(name, test, 'trn', steps, follow, **arguments)
    assert trn.records and trn.own == sim.own, (trn.own, sim.own, trn.ended, sim.ended)
    # the operator's kernel launches as often as on the simulator: one launch per step, no step merged or skipped
    assert _launches(trn, segments) == _launches(sim, segments), (_launches(trn, segments), _launches(sim, segments))
    assert trn.reference_calls == 0, f'{name}: the trainium steps called the NumPy reference {trn.reference_calls}x'
    assert segments & set(trn.launches), f'{name}: no kernel of the operator launched; launched {set(trn.launches)}'
    hosted = {segment for route in trn.routes for segment, execution in route if execution == 'host'}
    assert hosted & {'actuation_chain', 'actuation_pd_law'}, trn.routes[:1]
    return trn
