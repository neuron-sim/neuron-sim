"""The sleep variants, terms and tools on the Sim's device: kernel builds, NumPy reference calls, cpu agreement.

``check(names, make, act, read)`` runs one scenario on a cpu Sim and on a simulator Sim. ``make(device)``
returns the Sim, ``act(sim)`` drives it (steps, writes, tools) and returns what the tools returned, ``read(sim,
acted)`` the arrays to compare. On the simulator every operator in ``names`` builds its kernel at least once
and never calls its NumPy reference (``run`` of its reference role); on cpu the reverse. The arrays agree
within the bound of the operators' own kernel tests (tests/solver/sleep/test_<operator>.py): float32 values
within 16 eps times 1 + |value| of the cpu Sim's, the same zeros, every integer and boolean equal.
"""

from contextlib import ExitStack, contextmanager
from unittest import mock

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports

BOUND = 16 * np.finfo(np.float32).eps


@contextmanager
def watched(names):
    """Count the kernel builds and the NumPy reference calls of the operators ``names``; yields
    ``counts()`` -> ``{name: (builds, references)}``. A name may be ``(name, builder)`` for a kernel role whose
    entry builds through another function than ``build``. Kernels cached by the port glue are dropped first."""
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(_kernel_ports.BUILT, clear=True))
        mocks = {}
        for name, builder in (item if isinstance(item, tuple) else (item, 'build') for item in names):
            kernel, reference = ops.locate(name, 'kernel'), ops.locate(name, 'reference')
            mocks[name] = (stack.enter_context(mock.patch.object(kernel, builder, wraps=getattr(kernel, builder))),
                           stack.enter_context(mock.patch.object(reference, 'run', wraps=reference.run)))
        yield lambda: {name: (build.call_count, run.call_count) for name, (build, run) in mocks.items()}


def agree(actual, expected):
    """Float32 arrays within the kernel tests' bound of the cpu values (zeros kept), the others equal."""
    for name, want in expected.items():
        got, want = np.asarray(actual[name]), np.asarray(want)
        assert got.shape == want.shape and got.dtype == want.dtype, (name, got.shape, want.shape, got.dtype)
        if want.dtype.kind == 'f':
            finite = np.isfinite(want)
            np.testing.assert_array_equal(np.isfinite(got), finite, err_msg=name)
            np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=name)
            np.testing.assert_array_equal(got[want == 0], 0, err_msg=name)
            target = want[finite].astype(np.float64)
            error = np.abs(got[finite] - target) / (BOUND * (1 + np.abs(target)))
            assert error.max(initial=0) <= 1, (name, float(error.max(initial=0)))
        else:
            np.testing.assert_array_equal(got, want, err_msg=name)


def check(names, make, act, read, *, device='sim'):
    """Run the scenario on ``device`` (``"sim"``, or ``"trn"`` inside ``tests.support.simulated_trainium``) and on
    cpu; returns ``{device: read(...)}`` once every check passed. On ``"trn"`` the operators launch as on the
    simulator: their kernels build, their NumPy references never run."""
    results = {}
    for current in (device, 'reference'):
        sim = make(current)
        with watched(names) as counts:
            acted = act(sim)
        for name, (builds, references) in counts().items():
            if current != 'reference':
                assert builds >= 1 and references == 0, (name, current, builds, references)
            else:
                assert builds == 0 and references >= 1, (name, current, builds, references)
        results[current] = {key: np.array(value) for key, value in read(sim, acted).items()}
    agree(results[device], results['reference'])
    return results
