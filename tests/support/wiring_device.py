"""Witness for the wiring tests that run a topic's term, query, tool or link on a simulator Sim (2026-12-28 wiring
audit: the wiring called ``ops.reference`` at run time on every device).

``routed(names)`` patches the block so that it records every ``ops.run`` call of the operators ``names`` and counts
their NumPy references and kernel builds. On exit it asserts, per operator:

- the operator ran through ``ops.run`` on the Sim's device (every recorded call has ``device='sim'``);
- its default NumPy reference was never called;
- its kernel was built or launched (``build`` called, or a kernel of its unit launched: through ``nki.simulate``, or
  through ``executor.launch``, the body of ``Kernel.simulate_batch`` on every device, which on trainium runs the
  compiled program without ``nki.simulate``). A kernel the operator built once and keeps (``cloth_mass_load``) is
  built in no later block, so only its launch shows that it ran.

``agree(name, call, bound=...)`` then checks one recorded call: running the kernel again on the same arguments
gives the same result (the written field is the kernel's), and the NumPy reference on those arguments agrees with
it within ``bound`` (default 16 float32 eps of 1 + |reference|, the bound most kernel tests of the operators use;
a case passes another bound only with the operator's kernel test giving it). Integer and boolean outputs are equal.

``record(test, solvers)`` runs a cpu wiring test and returns what it did on each Sim it made (a :class:`Transcript`);
``rebuild(transcript, 'sim')`` makes that Sim again on the simulator and ``repeat(sim, calls)`` repeats its steps,
state writes, queries and tools, so a case replays the scene of the cpu test without restating it.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import fields, is_dataclass
from unittest import mock

import numpy as np

from neuron_sim import ops

EPS = float(np.finfo(np.float32).eps)


def _unit(name):
    return ops.get(name).name


class Record:
    """What a :func:`routed` block saw: ``calls[name]`` is a list of ``(args, kwargs, result)``."""

    def __init__(self, names):
        self.calls = {_unit(name): [] for name in names}
        self.numpy = {}
        self.builds = {}
        self.launches = []

    def last(self, name):
        calls = self.calls[_unit(name)]
        assert calls, f'{name}: no ops.run call'
        return calls[-1]


@contextmanager
def routed(names, device='sim'):
    """Record the ``ops.run`` calls of ``names`` in the block and check they ran their kernels on ``device``."""
    from neuron_sim.runtime import executor
    from tests.support.chip_rerun import _function_module
    from tests.support.kernel_contract_checks import launches

    names = tuple(names)
    record = Record(names)
    run = ops.run

    def launch(name, /, *args, **kwargs):
        unit = _unit(name)
        if unit in record.calls:
            args, kwargs = _copy(args), _copy(kwargs)
        result = run(name, *args, **kwargs)
        if unit in record.calls:  # copies: the glue may change its inputs or the result after the call
            record.calls[unit].append((_copy(args), _copy(kwargs), _copy(result)))
        return result

    with ExitStack() as stack:
        counters = {}
        for name in names:
            unit = _unit(name)
            operator = ops.get(name)
            reference = ops.locate(name, 'reference')
            function = operator.default_reference
            numpy = stack.enter_context(mock.patch.object(reference, function, wraps=getattr(reference, function)))
            kernel = ops.locate(name, 'kernel')
            build = (stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build))
                     if hasattr(kernel, 'build') else None)
            counters[unit] = (numpy, build, kernel.__name__.rpartition('.')[0])
        stack.enter_context(mock.patch.object(ops, 'run', launch))
        launched = stack.enter_context(launches())
        device_launch = executor.launch

        def kernel_launch(kernel, *args):
            # every Kernel.simulate_batch, on trainium too, where no nki.simulate is called
            launched.append(kernel.function)
            return device_launch(kernel, *args)

        stack.enter_context(mock.patch.object(executor, 'launch', kernel_launch))
        yield record
    record.launches = [_function_module(function) or '' for function in launched]
    for unit, (numpy, build, package) in counters.items():
        record.numpy[unit] = numpy.call_count
        record.builds[unit] = build.call_count if build is not None else 0
        calls = record.calls[unit]
        assert calls, f'{unit}: the wiring made no ops.run call'
        assert all(kwargs.get('device') == device for _, kwargs, _ in calls), \
            (unit, [kwargs.get('device') for _, kwargs, _ in calls])
        assert numpy.call_count == 0, f'{unit}: the NumPy reference ran {numpy.call_count} times on {device!r}'
        assert record.builds[unit] or any(module.startswith(package) for module in record.launches), \
            f'{unit}: no kernel was built or launched'


def _leaves(value, path=''):
    """``(path, array)`` of every array in a result: dicts, tuples, namedtuples, dataclasses and namespaces."""
    if is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            yield from _leaves(getattr(value, item.name), f'{path}.{item.name}')
    elif hasattr(value, '_fields'):
        for name in value._fields:
            yield from _leaves(getattr(value, name), f'{path}.{name}')
    elif isinstance(value, dict):
        for name in value:
            yield from _leaves(value[name], f'{path}.{name}')
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _leaves(item, f'{path}[{index}]')
    elif hasattr(value, '__dict__') and not isinstance(value, np.ndarray):
        for name, item in vars(value).items():
            yield from _leaves(item, f'{path}.{name}')
    elif value is not None:
        yield path, np.asarray(value)


def same(first, second):
    """Two results hold the same arrays, bit for bit (NaN equal to NaN)."""
    left, right = dict(_leaves(first)), dict(_leaves(second))
    assert left.keys() == right.keys(), (sorted(left), sorted(right))
    for path, value in left.items():
        np.testing.assert_array_equal(value, right[path], err_msg=path)


def agree(name, call, bound=16 * EPS, skip=(), scale=None, reference=None):
    """The recorded ``call`` of ``name`` is the kernel's result, and the NumPy reference agrees with it.

    ``bound`` is relative to 1 + |reference| (or 1 + ``scale[path]`` for a path given there); ``skip`` names
    result paths that are not compared with the reference (each with its reason in the caller). ``reference``,
    for an operator whose kernel entry takes other arguments than its reference, is ``f(args, kwargs)`` that
    calls the reference on the inputs of the recorded kernel call. Returns the largest error over the bound (at
    most 1).
    """
    args, kwargs, result = call
    kwargs = dict(kwargs)
    device = kwargs.pop('device')
    same(result, ops.run(name, *args, device=device, **kwargs))
    expected = ops.reference(name)(*args, **kwargs) if reference is None else reference(args, kwargs)
    expected = dict(_leaves(expected))
    actual = dict(_leaves(result))
    worst = 0.
    for path, value in expected.items():
        if path in skip or path not in actual:
            continue
        got = actual[path]
        assert got.shape == value.shape, (path, got.shape, value.shape)
        if value.dtype.kind in 'biu' or got.dtype.kind in 'biu':
            np.testing.assert_array_equal(got, value, err_msg=f'{name}{path}')
            continue
        want = value.astype(np.float64)
        finite = np.isfinite(want)
        np.testing.assert_array_equal(np.isfinite(got), finite, err_msg=f'{name}{path}: finite')
        size = np.abs(want) if scale is None or path not in scale else np.asarray(scale[path], np.float64)
        error = np.abs(got.astype(np.float64) - want) / (bound * (1 + size))
        ratio = float(np.max(np.where(finite, error, 0), initial=0))
        assert ratio <= 1, f'{name}{path}: {ratio:.3g} x the bound'
        worst = max(worst, ratio)
    return worst



# -- replay of a cpu wiring test on another device ------------------------------------------------------------------

class Transcript:
    """The calls a test made on one Sim, in order: ``('init', args, kwargs)``, ``('attach', options)``,
    ``('write', topic, env_ids, fields)``, ``('step', n)``, ``('query', name, arguments)``, ``('tool', name,
    arguments)``. Arrays and options are copies taken at the call. ``names`` holds the terms (``Options.terms``),
    queries and tools the Sim used."""

    def __init__(self):
        self.calls = []
        self.names = set()


def _copy(value):
    import copy

    return copy.deepcopy(value)


def record(test, solvers=None):
    """Run ``test()`` (a cpu wiring test) and return the :class:`Transcript` of every Sim it made, in order.

    ``solvers`` maps a topic to its ``Solver`` class; the ``write`` calls of those handles are recorded (the state
    a test writes between calls).
    """
    from neuron_sim.sim import Sim

    transcripts = {}
    init, attach, step, query, tool = Sim.__init__, Sim.attach, Sim.step, Sim.query, Sim.tool

    def of(sim):
        return transcripts.setdefault(id(sim), (sim, Transcript()))[1]

    def on_init(sim, *args, **kwargs):
        of(sim).calls.append(('init', _copy(args), _copy(kwargs)))
        return init(sim, *args, **kwargs)

    def on_attach(sim, *options):
        transcript = of(sim)
        transcript.calls.append(('attach', _copy(options)))
        for option in options:
            for term in getattr(option, 'terms', ()) or ():
                transcript.names.add(getattr(term, 'name', term))
        return attach(sim, *options)

    def on_step(sim, n=1):
        of(sim).calls.append(('step', n))
        return step(sim, n)

    def on_query(sim, name, /, **arguments):
        transcript = of(sim)
        transcript.calls.append(('query', name, _copy(arguments)))
        transcript.names.add(name)
        return query(sim, name, **arguments)

    def on_tool(sim, name, /, **arguments):
        transcript = of(sim)
        transcript.calls.append(('tool', name, _copy(arguments)))
        transcript.names.add(name)
        return tool(sim, name, **arguments)

    def writer(topic, write):
        def on_write(handle, env_ids=None, **fields):
            of(handle._sim).calls.append(('write', topic, _copy(env_ids), _copy(fields)))
            return write(handle, env_ids, **fields)
        return on_write

    with ExitStack() as stack:
        for name, function in (('__init__', on_init), ('attach', on_attach), ('step', on_step), ('query', on_query),
                               ('tool', on_tool)):
            stack.enter_context(mock.patch.object(Sim, name, function))
        for topic, solver in (solvers or {}).items():
            stack.enter_context(mock.patch.object(solver, 'write', writer(topic, solver.write)))
        test()
    return [transcript for _, transcript in transcripts.values()]


def single(value):
    """``value`` with every float64 array in float32: arrays, :class:`neuron_sim.types.Data` batches, dataclasses
    (options), mappings and sequences, walked; anything else unchanged. A cpu test made in float64 replays on the
    simulator, which runs float32 only."""
    import dataclasses
    from types import MappingProxyType

    from neuron_sim.types import Data

    if isinstance(value, np.ndarray):
        return value.astype(np.float32) if value.dtype == np.float64 else value
    if isinstance(value, np.float64):
        return np.float32(value)
    if isinstance(value, Data):
        arrays = {item.name: single(getattr(value, item.name)) for item in dataclasses.fields(value)
                  if item.name not in ('nenv', 'dtype')}
        return dataclasses.replace(value, dtype=np.float32, **arrays)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        copy = _copy(value)
        for item in dataclasses.fields(value):
            object.__setattr__(copy, item.name, single(getattr(value, item.name)))
        return copy
    if isinstance(value, MappingProxyType):
        return MappingProxyType({key: single(item) for key, item in value.items()})
    if isinstance(value, dict):
        return {key: single(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)) and not hasattr(value, '_fields'):
        return type(value)(single(item) for item in value)
    return value


def rebuild(transcript, device, float32=False):
    """The Sim of ``transcript`` made again on ``device`` (its ``init`` with that device, then its first
    ``attach``) and the calls that follow, for :func:`repeat`. ``float32`` makes a float64 test's Sim in float32
    (:func:`single` on its options and on the arguments of the calls that follow)."""
    from neuron_sim.sim import Sim

    calls = list(transcript.calls)
    kind, args, kwargs = calls.pop(0)
    assert kind == 'init', kind
    args, kwargs = list(_copy(args)), dict(_copy(kwargs))
    if len(args) > 2:
        args[2] = device
    else:
        kwargs['device'] = device
    if float32:
        if len(args) > 3:
            args[3] = np.float32
        else:
            kwargs['dtype'] = np.float32
        calls = [single(call) for call in calls]
    sim = Sim(*args, **kwargs)
    while calls and calls[0][0] == 'attach':
        sim.attach(*_copy(calls.pop(0)[1]))
    return sim, calls


def repeat(sim, calls):
    """Make ``calls`` (from :func:`rebuild`) on ``sim``; returns the results of its queries and tools, in order."""
    results = []
    for call in calls:
        if call[0] == 'step':
            sim.step(call[1])
        elif call[0] == 'query':
            results.append(sim.query(call[1], **_copy(call[2])))
        elif call[0] == 'tool':
            results.append(sim.tool(call[1], **_copy(call[2])))
        elif call[0] == 'write':
            sim.solver(call[1]).write(_copy(call[2]), **_copy(call[3]))
        elif call[0] == 'attach':
            sim.attach(*_copy(call[1]))
    return results
