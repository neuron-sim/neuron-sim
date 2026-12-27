"""Run the simulator test of a standalone kernel with every launch on the NeuronCore.

    from tests.fem.core import test_fem_deformation_gradient as simulator
    from tests.support.chip_mirror import on_chip

    test_affine = on_chip(simulator.test_affine)

The chip test keeps the simulator test's cases, NumPy reference, checks and tolerances unchanged, and its
parametrization except the arguments bound by keyword (``level='nki'`` selects the simulator branch of a test that
runs at several levels; that branch is the one sent to the device). Inside the call:

- every standalone launch goes to the NeuronCore (``executor.using('trn')``);
- the NKI simulator never runs and no reference runs inside a block the test marks with ``simulator_only``, which
  becomes :func:`device_only`: each such block must launch on the device (or, for ``launch=False``, not at all);
- the call as a whole must reach the device at least once; ``launch=False`` forbids any launch (a call with no
  work) and ``launch=None`` checks nothing for a test that only compares results a fixture computed on the device
  (``chip_fixture(..., launch=True)``).

A test whose simulator form comes from a parametrized fixture (``params=['nki', 'trn2']``) uses that fixture
through :func:`chip_fixture`, which fixes its parameter to the simulator one and runs its setup on the device too::

    advance = chip_fixture(simulator.advance, 'nki')
    test_frame = on_chip(simulator.test_frame)

A simulator test that counts ``nki.simulate`` calls cannot be mirrored this way: on the device nothing calls the
simulator. Such a test gets its own chip test.
"""

import functools
import inspect
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from tests.support import kernel_contract_checks as contract

__all__ = ['chip_fixture', 'device_only', 'on_chip']

_LEVEL_MARKS = ('simulator', 'compiled', 'chip')
_SIMULATOR_ONLY = contract.simulator_only


@contextmanager
def _on_device(launch):
    """Send every standalone launch of the block to the NeuronCore; refuse the NKI simulator; count the launches."""
    import nki

    from neuron_sim.runtime import executor

    launches = []
    device = executor._launch_on_device

    def counted(kernel, args):
        launches.append(kernel.segment)
        return device(kernel, args)

    def refused(*args, **kwargs):
        raise AssertionError('the NKI simulator ran in a chip test')

    with (executor.using('trn'), patch.object(executor, '_launch_on_device', counted),
          patch.object(nki, 'simulate', refused)):
        yield launches
    if launch:
        assert launches, 'no kernel launch reached the NeuronCore'
    elif launch is not None:
        assert not launches, f'the NeuronCore was launched for a call with no work: {launches}'


@contextmanager
def device_only(launch=True):
    """The device counterpart of ``kernel_contract_checks.simulator_only``.

    Every standalone kernel launch of the block runs on the NeuronCore. The NKI simulator may not run, nor a NumPy
    reference; with ``launch=True`` at least one launch must reach the device, with ``launch=False`` none may.
    """
    with _SIMULATOR_ONLY(launch=None), _on_device(launch) as launches:
        yield launches


def _binds(mark, bound):
    if mark.name != 'parametrize':
        return False
    names = mark.args[0]
    names = [name.strip() for name in names.split(',')] if isinstance(names, str) else list(names)
    hit = set(names) & set(bound)
    if hit and len(names) != 1:
        raise ValueError(f'cannot bind {sorted(hit)}: they are parametrized together with {names}')
    return bool(hit)


@contextmanager
def _chip(launch, scope):
    """``_on_device`` with the ``simulator_only`` blocks of the module whose globals are ``scope`` made ``device_only``."""
    replacements = [patch.object(contract, 'simulator_only', device_only)]
    if scope.get('simulator_only') is _SIMULATOR_ONLY:
        replacements.append(patch.dict(scope, simulator_only=device_only))
    with _on_device(launch) as launches:
        for replacement in replacements:
            replacement.start()
        try:
            yield launches
        finally:
            for replacement in reversed(replacements):
                replacement.stop()


class _Request:
    """A fixture request whose ``param`` is fixed."""

    def __init__(self, request, param):
        self._request = request
        self.param = param

    def __getattr__(self, name):
        return getattr(self._request, name)


_KEEP = object()


def chip_fixture(fixture, param=_KEEP, *, launch=None):
    """Return ``fixture`` with the launches of its setup on the device.

    With ``param`` its ``request.param`` is fixed to that value (the simulator parameter of a fixture that selects the
    level); without, the fixture keeps its own parameters. ``launch=True`` requires its setup to reach the device (a
    fixture that runs the kernel and hands the results to the tests), ``launch=False`` forbids it.
    """
    function = fixture._get_wrapped_function()
    marker = fixture._fixture_function_marker
    signature = inspect.signature(function)

    def chip(**kwargs):
        if 'request' in kwargs and param is not _KEEP:
            kwargs['request'] = _Request(kwargs['request'], param)
        if not inspect.isgeneratorfunction(function):
            with _chip(launch, function.__globals__):
                value = function(**kwargs)
            yield value
            return
        steps = function(**kwargs)
        with _chip(launch, function.__globals__):
            value = next(steps)
        yield value
        with _chip(None, function.__globals__):
            next(steps, None)

    chip.__signature__ = signature
    chip.__doc__ = function.__doc__
    if param is not _KEEP or marker.params is None:
        return pytest.fixture(scope=marker.scope, name=fixture.name)(chip)
    return pytest.fixture(scope=marker.scope, name=fixture.name, params=marker.params, ids=marker.ids)(chip)


def on_chip(test, *, launch=True, **bound):
    """Return a chip test that runs ``test`` with ``bound`` keyword arguments and every launch on the device."""
    signature = inspect.signature(test)
    unknown = set(bound) - set(signature.parameters)
    if unknown:
        raise TypeError(f'{test.__name__} has no parameters {sorted(unknown)}')

    @functools.wraps(test)
    def chip_test(*args, **kwargs):
        with _chip(launch, test.__globals__):
            test(*args, **kwargs, **bound)

    del chip_test.__wrapped__
    chip_test.__signature__ = signature.replace(
        parameters=[parameter for name, parameter in signature.parameters.items() if name not in bound])
    chip_test.pytestmark = [mark for mark in getattr(test, 'pytestmark', ())
                            if mark.name not in _LEVEL_MARKS and not _binds(mark, bound)]
    return chip_test
