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


@contextlib.contextmanager
def _patched(recorder, device):
    from neuron_sim.runtime import executor
    from neuron_sim.sim import Sim

    init, step, launch = Sim.__init__, Sim.step, executor.launch

    def sim_init(self, source, nenv=1, _device='cpu', *args, **kwargs):
        kwargs.pop('device', None)
        init(self, source, nenv, device, *args, **kwargs)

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
              mock.patch.object(executor, 'launch', counted)):
            yield
    finally:
        sys.setprofile(old)


def replay(name, test, device, **arguments):
    """Run ``test`` (``'module::function'``) with every Sim on ``device``; return the recorder of ``name``."""
    recorder = _Recorder(name)
    with _patched(recorder, device):
        try:
            _function(test)(**arguments)
        except AssertionError:
            if device == 'reference':
                raise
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
    for index, (actual, expected) in enumerate(zip(sim.records, cpu.records, strict=False)):
        assert actual.keys() == expected.keys(), (index, actual.keys() ^ expected.keys())
        for key, value in expected.items():
            value, got = np.asarray(value), np.asarray(actual[key])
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
    return cpu, sim
