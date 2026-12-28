"""Shared checks of the PGS glue that launches a port-only kernel on the Sim's device."""

from contextlib import contextmanager
from unittest import mock

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports

EPS = np.finfo(np.float32).eps


@contextmanager
def counted(name, function=None):
    """``(build, numpy)`` mocks that count the builds of the kernel of ``name`` and the calls of its NumPy
    reference ``function`` (default: the operator's name) in the block. Kernels built before are dropped,
    so the block builds every kernel it launches."""
    kernel = ops.locate(name, 'kernel')
    reference = ops.locate(name, 'reference')
    function = function or name
    _kernel_ports.BUILT.clear()
    with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
          mock.patch.object(reference, function, wraps=getattr(reference, function)) as numpy):
        yield build, numpy


@contextmanager
def launches():
    """The launches of port-only kernels by the glue in the block: ``[(build keywords, ports, outputs), ...]``,
    copies of the arrays the glue passed and got back."""
    calls = []
    original = _kernel_ports.launch

    def record(name, device, build, ports, outputs):
        result = original(name, device, build, ports, outputs)
        calls.append((dict(build), {port: np.array(value) for port, value in ports.items()},
                      {port: np.array(value) for port, value in result.items()}))
        return result

    with mock.patch.object(_kernel_ports, 'launch', record):
        yield calls


def prepared(source, qpos, qvel, options, device):
    """A float32 Sim of ``source`` on ``device`` with ``options``, reset to ``qpos`` and ``qvel``."""
    from neuron_sim.sim import Sim

    sim = Sim(source, len(qpos), device, np.float32, options=(options,))
    sim.reset(qpos=np.asarray(qpos, np.float32), qvel=np.asarray(qvel, np.float32))
    return sim


def counts(device, build, numpy):
    """On the simulator the kernel builds and the reference never runs; on cpu the reverse."""
    if device == 'sim':
        assert build.call_count >= 1 and numpy.call_count == 0, (device, build.call_count, numpy.call_count)
    else:
        assert build.call_count == 0 and numpy.call_count >= 1, (device, build.call_count, numpy.call_count)


def within(name, actual, expected, bound=16):
    """``actual`` equals ``expected`` within ``bound`` float32 eps of 1 + |expected|, the same entries finite."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite, err_msg=name)
    values = expected[finite].astype(np.float64)
    ratio = np.abs(actual[finite].astype(np.float64) - values) / (np.abs(values) + 1)
    assert not ratio.size or ratio.max() <= bound * EPS, (name, float(ratio.max() / EPS))


def routed(name, function, source, qpos, qvel, options, compare, fields=('qvel', 'qfrc_constraint'), steps=1):
    """Step ``source`` with ``options`` on the simulator and on cpu: on the simulator the glue builds and launches
    the kernel of ``name`` and never calls its NumPy reference ``function``, on cpu the reverse;
    ``compare(build keywords, ports, outputs)`` checks each launch against the reference on the same ports (and
    returns the reference's value, which must not be all zero: the operator did work), and ``fields`` of the
    states after ``steps`` steps agree between the devices."""
    from numpy.testing import assert_allclose

    final = {}
    for device in ('sim', 'reference'):
        sim = prepared(source, qpos, qvel, options, device)
        with counted(name, function) as (build, numpy), launches() as calls:
            sim.step(steps)
        counts(device, build, numpy)
        assert (len(calls) >= 1) == (device == 'sim'), (device, len(calls))
        for call in calls:
            assert np.any(np.asarray(compare(*call)) != 0)
        final[device] = sim.read(*fields)
    for field in fields:
        assert_allclose(final['sim'][field], final['reference'][field], rtol=1e-4, atol=1e-5, err_msg=field)
