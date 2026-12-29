"""Shared check of the PGS solve variants on the Sim's device: which of kernel and NumPy reference ran, and how close
the kernel's results are to the reference on the same inputs."""

from contextlib import ExitStack
from unittest import mock

import numpy as np

from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.solver.wiring import _kernel_ports, _pgs
from tests.solver.pgs.test_pgs_solve import FLOOR, scene
from tests.solver.wiring.test_pgs_anisotropic import BOX, QPOS, QVEL

EPS = np.finfo(np.float32).eps


def _copy(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, tuple):
        items = [_copy(item) for item in value]
        return type(value)(*items) if hasattr(value, '_fields') else tuple(items)
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    return value


def _record(calls):
    def wrap(function):
        def recorded(*args, **kwargs):
            inputs = _copy(args), _copy(kwargs)
            result = function(*args, **kwargs)
            calls.append((*inputs, result))
            return result
        return recorded
    return wrap


def _arrays(value):
    if isinstance(value, tuple):
        return [array for item in value for array in _arrays(item)]
    return [np.asarray(value)]


def compare(actual, expected, exact=()):
    """Integer and boolean outputs (and the float outputs at the indices ``exact``) equal; float outputs within
    16 float32 eps of 1 + |reference|, the bound of the operators' kernel tests."""
    actual, expected = _arrays(actual), _arrays(expected)
    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert got.shape == want.shape, (index, got.shape, want.shape)
        if want.dtype.kind != 'f' or index in exact:
            np.testing.assert_array_equal(got, want, err_msg=str(index))
            continue
        assert got.dtype == want.dtype == np.float32, (index, got.dtype, want.dtype)
        assert np.isfinite(got).all(), index
        ratio = np.abs(got.astype(np.float64) - want) / (16 * EPS * (1 + np.abs(want.astype(np.float64))))
        assert ratio.max(initial=0) <= 1, (index, float(ratio.max()))


def stepped(device, options, settings, steps):
    source, _ = scene(FLOOR + BOX, **settings)
    sim = Sim(source, len(QPOS), device, np.float32, options=(Options(method='pgs', **options),))
    sim.reset(qpos=QPOS.astype(np.float32), qvel=QVEL.astype(np.float32))
    sim.step(steps)
    return sim


def check(options, glue, names, *, settings=None, steps=2, exact=(), rows=False):
    """Step the variant on ``"sim"`` and ``"cpu"`` and check where its operators ran and what the kernels gave.

    ``glue`` is the wiring module, or a tuple of them; each one's ``solve(device, ...)`` takes the reference's
    arguments. ``names`` are the
    operators that ``solve`` runs (``ops.run`` for an entry operator, the kernel's ``build`` otherwise);
    ``rows`` adds pgs_body_response (``_pgs.contact_rows``). On ``"sim"`` every operator's kernel is built and
    none of their references runs; on ``"cpu"`` the reverse. Every call the ``"sim"`` step made is then run
    again on ``"cpu"`` with the same inputs and compared (:func:`compare`). Returns the number of calls.
    """
    names = (*names, 'pgs_body_response') if rows else tuple(names)
    modules = glue if isinstance(glue, tuple) else (glue,)
    calls = {}
    for device in ('sim', 'reference'):
        _kernel_ports.BUILT.clear()
        records, contact = {module: [] for module in modules}, []
        with ExitStack() as stack:
            builds, references = [], []
            for name in names:
                kernel, reference = ops.locate(name, 'kernel'), ops.locate(name, 'reference')
                builds.append(stack.enter_context(mock.patch.object(kernel, 'build', wraps=kernel.build)))
                references.append(stack.enter_context(
                    mock.patch.object(reference, name, wraps=getattr(reference, name))))
            for module in modules:
                stack.enter_context(mock.patch.object(module, 'solve', _record(records[module])(module.solve)))
            if rows:
                stack.enter_context(mock.patch.object(_pgs, 'contact_rows', _record(contact)(_pgs.contact_rows)))
            sim = stepped(device, options, settings or {}, steps)
            counts = [(mock_build.call_count, mock_reference.call_count)
                      for mock_build, mock_reference in zip(builds, references, strict=True)]
        for name, (built, numpy) in zip(names, counts, strict=True):
            if device == 'sim':
                assert built >= 1 and numpy == 0, (name, built, numpy)
            else:
                assert built == 0 and numpy >= 1, (name, built, numpy)
        for module in modules:
            # the glue runs on the Sim's device ("trn" when tests.solver.wiring._trainium replays this on trainium)
            assert records[module] and all(args[0] == sim._device for args, _, _ in records[module]), module.__name__
        calls[device] = sim, records, contact
    _, records, contact = calls['sim']
    for module in modules:
        for args, kwargs, result in records[module]:
            compare(result, module.solve('reference', *args[1:], **kwargs), exact)
    for args, _, result in contact:
        np.testing.assert_array_equal(result[0], _pgs.contact_rows(args[0], 'reference')[0])
    actual, expected = calls['sim'][0].read('qvel'), calls['reference'][0].read('qvel')
    np.testing.assert_allclose(actual['qvel'], expected['qvel'], rtol=1e-4, atol=1e-5)
    return sum(map(len, records.values()))
