"""Run the simulator tests of an array-level kernel entry with their launches sent to a NeuronCore.

A simulator test of an operator called by name (``kernel.run(...)``) launches through
``Kernel.simulate_batch``, which is ``runtime.executor.launch``. Inside ``executor.using('trn')`` every such
launch goes to the device instead of the NKI simulator, so the same test body, with the same inputs, the
same NumPy reference and the same tolerances, checks the kernel on Trainium::

    from tests.cable.core import test_cable_twist as simulator
    from tests.support.chip_replay_cable import on_trainium, trainium

    test_kernel_cases = on_trainium(simulator.test_kernel_cases)

``trainium`` is a module-scoped autouse fixture. Importing it into a chip test module runs every test and
fixture of the module inside ``executor.using('trn')`` (module-scoped fixtures that launch included), and
for the life of the module:

- ``nki.simulate`` no longer simulates. Every device launch passes through it, so a test that wraps
  ``nki.simulate`` to count launches (``patch.object(nki, 'simulate', wraps=nki.simulate)``) counts the
  device launches; called by anything else it fails, so nothing of the module can be computed by the
  simulator and be taken for a device result.
- ``tests.support.kernel_contract_checks.simulator_only``, the witness simulator tests wrap their launches
  in, still refuses the NumPy reference and the simulator, and requires a device launch instead.

At teardown the fixture fails if the module launched nothing.

``on_trainium`` returns a test with the arguments and ``parametrize`` marks of the original, without its
level marks (the ``tests/chip`` folder marks it ``chip``) and without the compiled values of its
``parametrize`` marks. It fails when its body launched nothing on the device; ``body=False`` is for tests
whose launches all happen in their fixtures. A fixture of the simulator module that the test requests is
imported into the chip module as well; one whose parameters switch between the simulator and the compiler
is narrowed to its simulator parameter with ``only(test, fixture, param)``.
"""

import functools
from contextlib import contextmanager

import pytest

LEVELS = frozenset({'simulator', 'compiled', 'chip'})
_ACTIVE = []


@pytest.fixture(scope='module', autouse=True)
def trainium():
    """Send every launch of the module to the device and refuse the simulator; yields the launch scope."""
    import nki
    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks as contract

    simulate, witness, device = nki.simulate, contract.simulator_only, executor._launch_on_device
    pending = {}

    def on_device(function):
        def launch(*args):
            kernel = pending.pop(id(function), None)
            assert kernel is not None, 'the NKI simulator was called inside a chip test'
            return device(kernel, args)
        return launch

    def through_simulate(kernel, args):
        pending[id(kernel.function)] = kernel
        try:
            return nki.simulate(kernel.function)(*args)
        finally:
            pending.pop(id(kernel.function), None)

    nki.simulate, executor._launch_on_device = on_device, through_simulate
    contract.simulator_only = functools.partial(_device_only, witness)
    try:
        with executor.using('trn') as scope:
            _ACTIVE.append(scope)
            try:
                yield scope
            finally:
                _ACTIVE.pop()
    finally:
        nki.simulate, executor._launch_on_device, contract.simulator_only = simulate, device, witness
    assert scope.launches > 0, 'no kernel launch of this module reached the device'


@contextmanager
def _device_only(witness, launch=True):
    """``simulator_only`` of a chip replay: the reference and the simulator are refused as before, and the
    block has to launch on the device (or, with ``launch=False``, must not launch at all)."""
    scope = _ACTIVE[-1]
    before = scope.launches
    with witness(launch=None):
        yield
    if launch:
        assert scope.launches > before, 'no kernel launch reached the device'
    else:
        assert scope.launches == before, 'a call with no kernel work launched on the device'


def on_trainium(test, body=True):
    """Return ``test`` as a chip test of a module that imports ``trainium``."""

    @functools.wraps(test)
    def chip_test(*args, **kwargs):
        assert _ACTIVE, 'a chip replay test needs the trainium fixture imported into its module'
        scope = _ACTIVE[-1]
        before = scope.launches
        test(*args, **kwargs)
        if body:
            assert scope.launches > before, f'{test.__name__}: no kernel launch reached the device'

    chip_test.pytestmark = [_simulator_values(mark) for mark in getattr(test, 'pytestmark', ())
                            if mark.name not in LEVELS]
    return chip_test


def _simulator_values(mark):
    """A ``parametrize`` mark keeps its simulator values without their level marks and loses its compiled ones."""
    if mark.name != 'parametrize':
        return mark
    names, values, *rest = mark.args
    kept = []
    for value in values:
        if isinstance(value, type(pytest.param(None))):
            levels = {item.name for item in value.marks} & LEVELS
            if levels - {'simulator'}:
                continue
            value = pytest.param(*value.values, marks=[item for item in value.marks if item.name not in LEVELS],
                                 id=value.id)
        kept.append(value)
    assert kept, f'parametrize {names!r} has no simulator value'
    return pytest.mark.parametrize(names, kept, *rest, **mark.kwargs).mark


def only(test, fixture, param):
    """Narrow a parametrized fixture of ``test`` to one of its parameters (its simulator branch)."""
    return pytest.mark.parametrize(fixture, [param], indirect=True)(test)
