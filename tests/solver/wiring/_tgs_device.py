"""The TGS solver variants and terms on the simulator: which operators launch their kernels, and the step's result.

``stepped_on(device, ...)`` steps a float32 Sim on ``device`` while it counts, per operator, the builds of its
kernel and the calls of its NumPy reference (through the operator's role modules, where ``ops.run``,
``ops.entry`` and ``ops.build`` find them).
"""

from contextlib import ExitStack
from unittest import mock

import numpy as np

from neuron_sim import ops
from neuron_sim.sim import Sim

EPS = np.finfo(np.float32).eps


def _split(entry):
    """``(operator, reference function)`` of a name (its default reference) or of a ``(name, function)`` pair."""
    if isinstance(entry, str):
        return entry, ops.get(entry).default_reference
    return entry


def stepped_on(device, source, options, names, *, qpos=None, qvel=None, nenv=None, steps=2, clear=()):
    """Step a float32 Sim on ``device``; return it, ``{entry: (kernel builds, reference calls)}`` and the
    ``qvel`` it started from.

    An entry of ``names`` is an operator (its default reference function) or ``(operator, function)``.
    ``clear`` holds caches (``functools.lru_cache`` functions) of built kernels to empty first, so a build is
    seen on every call of this function.
    """
    for cache in clear:
        cache.cache_clear()
    nenv = len(qpos) if nenv is None else nenv
    sim = Sim(source, nenv, device, np.float32, options=tuple(options))
    if qpos is not None:
        sim.reset(qpos=np.asarray(qpos, np.float32), qvel=np.asarray(qvel, np.float32))
    start = sim.read('qvel')['qvel'].copy()
    counters = {}
    with ExitStack() as stack:
        for entry in names:
            name, function = _split(entry)
            reference = ops.locate(name, 'reference')
            calls = stack.enter_context(mock.patch.object(reference, function, wraps=getattr(reference, function)))
            builds = None
            if device != 'reference':
                kernel = ops.locate(name, 'kernel')
                builds = stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build))
            counters[entry] = (builds, calls)
        sim.step(steps)
    counts = {entry: (0 if builds is None else builds.call_count, calls.call_count)
              for entry, (builds, calls) in counters.items()}
    return sim, counts, start


def check_device(source, options, names, *, fields=('qpos', 'qvel'), bound=16 * EPS, **kwargs):
    """Step on the simulator and on cpu and compare.

    On the simulator every entry of ``names`` builds its kernel and never calls its reference; on cpu the
    reverse. The simulator's ``fields`` are the cpu Sim's within ``bound * (1 + |value|)`` (by default 16
    float32 eps, the bound of the kernel tests of every TGS operator routed here), and the cpu steps moved
    ``qvel`` by more than that bound from its start. Returns the worst ratio of the error to the bound per field.
    """
    results, worst = {}, {}
    for device in ('sim', 'reference'):
        sim, counts, start = stepped_on(device, source, options, names, **kwargs)
        for entry, (builds, calls) in counts.items():
            if device == 'sim':
                assert builds >= 1 and calls == 0, (entry, device, builds, calls)
            else:
                assert builds == 0 and calls >= 1, (entry, device, builds, calls)
        results[device] = sim.read(*dict.fromkeys((*fields, 'qvel')))
    expected = results['reference']['qvel'].astype(np.float64)
    moved = np.abs(expected - start) / (bound * (1 + np.abs(start.astype(np.float64))))
    assert moved.max() > 1, float(moved.max())
    for field in fields:
        actual, expected = results['sim'][field], results['reference'][field].astype(np.float64)
        assert actual.dtype == np.float32 and np.isfinite(actual).all(), field
        ratio = np.abs(actual - expected) / (bound * (1 + np.abs(expected)))
        worst[field] = float(ratio.max())
        assert worst[field] <= 1, (field, worst[field])
    return worst
