"""Put a non-finite value into one environment of an actuation member's inputs and check the other environments.

Environments are independent: a NaN or an Inf in one environment's inputs must not change any other environment's
result, on any device. :func:`check` proves that for one member (a drive-chain insert or law, or a PD law) by replaying
its own cpu wiring test (``tests/actuation/wiring/device_routing.py``) twice on one device, once as written and once
with environment :data:`BAD` poisoned, and comparing every record (the Sim fields of ``device_routing.FIELDS`` and the
actuation solver state after every ``Sim.step``) of the other environments bit for bit. The test's own checks are not
asked to pass (they compare with the clean NumPy reference).

Two ways to poison (``kind``):

- ``'state:<field>'``, ``'state:*'`` and ``'qvel'``: the batch field (a member state or input field by its full name,
  every float state field of the chain or law at once, or the joint velocity, as a diverged environment carries it)
  holds NaN in environment ``BAD`` before the first step of every Sim that steps a chain or a PD law. This reaches a
  member however it runs: on the host, or as a device kernel.
- ``'ctrl'`` and ``'force'``: the member's ``apply`` receives NaN in environment ``BAD`` of its ``ctrl`` or its
  candidate ``force['actuator_force']`` (a value an upstream member or law produced), every time it is called. Only
  members whose ``apply`` takes that argument and runs in the step (not a PD law with a device build on the
  simulator).

A member may refuse the batch instead (its NumPy reference raises a ``ValueError`` or an ``ArithmeticError``, which
the chain turns into its row isolation when the non-finite value is in a batch field, ``chain.bad_rows``, and raises
otherwise): :func:`check` then reports ``'raises'`` and the records before the raise are compared.
"""

import contextlib
import functools
import importlib
import inspect
from unittest import mock

import numpy as np

from tests.actuation.wiring import device_routing

BAD = 1


def _module(name):
    return importlib.import_module(f'neuron_sim.actuation.wiring.{name}')


def _declared(sim):
    """The chain or PD-law step extension of ``sim``, or None."""
    from neuron_sim.actuation.wiring import chain, pd_law

    return chain.declared(sim._model) or pd_law.declared(sim._model)


def kinds(name, test, together=False, **arguments):
    """The poison kinds of member ``name`` in its wiring test: its float state fields (each on its own, or with
    ``together`` all at once, ``'state:*'``), the joint velocity, and the ``ctrl`` / ``force`` arguments its ``apply``
    takes."""
    recorder = device_routing.replay(name, test, 'reference', **arguments)
    fields = []
    for sim in recorder.sims:
        declared = _declared(sim)
        if declared is not None:
            fields += [spec.name for spec in declared.state
                       if np.asarray(getattr(sim._data, spec.name)).dtype.kind == 'f']
    try:
        parameters = inspect.signature(_module(name).apply).parameters
    except ModuleNotFoundError:          # the chain's own standard ``actuation`` operator: no member module
        parameters = {}
    states = [f'state:{field}' for field in dict.fromkeys(fields)]
    if together and states:
        states = ['state:*']
    return (states + ['qvel']
            + [kind for kind in ('ctrl', 'force') if kind in parameters])


def _poison(value, fill=np.nan):
    value = np.array(value, copy=True)
    if value.dtype.kind == 'f' and value.ndim and len(value) > BAD:
        value[BAD] = fill
    return value


@contextlib.contextmanager
def _poisoned(name, kind, fill):
    """Poison ``kind`` while the block runs; yields a list that counts the poisonings."""
    from neuron_sim.sim import Sim

    done = []
    if kind in ('ctrl', 'force'):
        module = _module(name)
        apply = module.apply
        signature = inspect.signature(apply)

        @functools.wraps(apply)
        def poisoned(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            if kind == 'ctrl' and bound.arguments.get('ctrl') is not None:
                bound.arguments['ctrl'] = _poison(bound.arguments['ctrl'], fill)
                done.append(kind)
            if kind == 'force' and bound.arguments.get('force') is not None:
                force = dict(bound.arguments['force'])
                force['actuator_force'] = _poison(force['actuator_force'], fill)
                bound.arguments['force'] = force
                done.append(kind)
            return apply(*bound.args, **bound.kwargs)

        with mock.patch.object(module, 'apply', poisoned):
            yield done
        return
    field = kind.split(':', 1)[1] if kind.startswith('state:') else kind
    step = Sim.step

    def first_step(self, *args, **kwargs):
        declared = _declared(self)
        if declared is not None and not getattr(self, '_isolation_poisoned', False):
            self._isolation_poisoned = True
            names = [field]
            if field == '*':
                names = [spec.name for spec in declared.state
                         if np.asarray(getattr(self._data, spec.name)).dtype.kind == 'f']
            if self._adapter is not None:
                values = self.read(*names)
                self.write(**{name: _poison(values[name], fill) for name in names})
            else:
                self._data = self._data.replace(**{name: _poison(getattr(self._data, name), fill) for name in names})
            done.append(kind)
        return step(self, *args, **kwargs)

    with mock.patch.object(Sim, 'step', first_step):
        yield done


def replay(name, test, device, kind=None, fill=np.nan, **arguments):
    """The records of ``test`` on ``device``, with ``kind`` poisoned (None: as written); and the outcome:
    ``'ran'``, ``'raises'`` (the member refused, ``chain.REFUSED``) or ``'not reached'`` (nothing was poisoned)."""
    from neuron_sim.actuation.wiring import chain

    recorder = device_routing._Recorder(name)
    outcome = 'ran'
    with device_routing._patched(recorder, device), (
            _poisoned(name, kind, fill) if kind else contextlib.nullcontext([None])) as done:
        try:
            device_routing._function(test)(**arguments)
        except AssertionError:
            pass
        except chain.REFUSED:
            if kind is None:
                raise
            outcome = 'raises'
    if not done:
        outcome = 'not reached'
    return recorder.records, outcome


def leaks(clean, poisoned):
    """``[(step, field)]`` where a record of ``poisoned`` differs from ``clean`` outside environment ``BAD``."""
    found = []
    for index, (got, want) in enumerate(zip(poisoned, clean, strict=False)):
        for key, value in want.items():
            value, other = np.asarray(value), np.asarray(got.get(key))
            if other.shape != value.shape:
                found.append((index, key))
                continue
            rows = np.arange(len(value)) != BAD
            if not np.array_equal(other[rows], value[rows], equal_nan=value.dtype.kind == 'f'):
                found.append((index, key))
    return found


def check(name, test, device, kind, fill=np.nan, **arguments):
    """Poison ``kind`` of member ``name`` on ``device``; return the outcome. Raises AssertionError when another
    environment changed."""
    clean, _ = replay(name, test, device, **arguments)
    poisoned, outcome = replay(name, test, device, kind, fill, **arguments)
    found = leaks(clean, poisoned)
    assert not found, f'{name} on {device}: {kind} in environment {BAD} changed other environments at {found[:5]}'
    return outcome


def bad_row(name, test, kind, fill=np.nan, **arguments):
    """Environment ``BAD``'s last record on cpu and on the simulator with ``kind`` poisoned: ``(outcomes, fields
    that differ)``; the real fields compared within the bound of ``device_routing``, NaN where the other has NaN."""
    results = {device: replay(name, test, device, kind, fill, **arguments) for device in ('reference', 'sim')}
    (cpu, cpu_outcome), (sim, sim_outcome) = results['reference'], results['sim']
    differ = []
    if cpu and sim and len(cpu) == len(sim):
        for key, full in cpu[-1].items():
            full = np.asarray(full)
            if not full.ndim or len(full) <= BAD:
                continue
            value, got = full[BAD], np.asarray(sim[-1].get(key))[BAD]
            if value.dtype.kind in 'biu':
                same = np.array_equal(got, value)
            else:
                with np.errstate(invalid='ignore'):
                    error = np.abs(got.astype(np.float64) - value)
                limit = np.broadcast_to(device_routing.bound(full), full.shape)[BAD]
                same = bool(np.all((got == value) | (np.isnan(got) & np.isnan(value)) | (error <= limit)))
            if not same:
                differ.append(key)
    return (cpu_outcome, sim_outcome), differ


def cases():
    """Every member with a wiring test replayed on the simulator: ``{name: (test, arguments)}`` from the
    ``test_on_simulator_*`` files."""
    found = {}
    for part in ('drives', 'chain', 'pd', 'ports_a', 'ports_b', 'prepared'):
        module = importlib.import_module(f'tests.actuation.wiring.test_on_simulator_{part}')
        for name, case in getattr(module, 'CASES', {}).items():
            test, arguments = case if isinstance(case, tuple) else (case, {})
            if '::' not in test or not test.startswith('tests.'):
                test = f'tests.actuation.wiring.{test}'
            found[name] = (test, arguments)
    return found

