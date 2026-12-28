"""The MPM after terms that launch their operator on the Sim's device (2026-12-28: they ran the NumPy reference on
every device).

Each case replays the scene of the term's own wiring test (``tests/mpm/wiring/test_<name>.py``, which checks the cpu
result against the reference): its ``Options`` are recorded on cpu and attached again to a Sim on the simulator.
There the term builds the operator's kernel and never calls the reference, and the field it writes is the kernel's
result on the inputs the term passed (the same call made again). Kernel and reference agree within the bounds of each
operator's kernel tests.
"""

import copy
import importlib
from unittest import mock

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import _sim

# term: (written state field, result field of the operator)
TERMS = {
    'mpm_combined_heat_boundary': ('enthalpy', 'particle_enthalpy'),
    'mpm_contact_heat_network': ('temperature', 'particle_temperature'),
    'mpm_convective_heat': ('enthalpy', 'particle_enthalpy'),
    'mpm_gap_conductance': ('temperature', 'particle_temperature'),
    'mpm_radiative_boundary': ('temperature', 'particle_temperature'),
    'mpm_source_boundary_path': ('enthalpy', 'particle_enthalpy'),
    'mpm_species_partition': ('species_fraction', 'particle_fraction'),
    'mpm_species_transport': ('species_fraction', 'particle_fraction'),
    'mpm_thermal_boundary': ('specific_energy', 'particle_energy'),
    'mpm_thermal_subcycle': ('enthalpy', 'particle_enthalpy'),
}


def _options(name):
    """The ``Options`` with the term ``name`` that its wiring test attaches (on cpu), as attached."""
    recorded = []
    attach = ns.Sim.attach

    def record(sim, options, *args, **kwargs):
        if getattr(options, 'terms', None):
            recorded.append(copy.deepcopy(options))
        return attach(sim, options, *args, **kwargs)

    module = importlib.import_module(f'tests.mpm.wiring.test_{name}')
    with mock.patch.object(ns.Sim, 'attach', record):
        getattr(module, f'test_{name}_after_term')()
    options, = recorded
    return options


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(TERMS))
def test_after_term_on_simulator(name):
    field, output = TERMS[name]
    options = _options(name)
    kernel, reference = ops.locate(name, 'kernel'), ops.locate(name, 'reference')
    calls = []
    run = ops.run

    def launch(*args, **kwargs):
        result = run(*args, **kwargs)
        if args[0] == name:
            calls.append((args, kwargs, result))
        return result

    sim = _sim(device='sim')
    sim.attach(options)
    with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
          mock.patch.object(reference, 'run', wraps=reference.run) as numpy,
          mock.patch.object(ops, 'run', launch)):
        sim.step()
    assert build.call_count >= 1 and numpy.call_count == 0, (build.call_count, numpy.call_count)
    assert calls and all(kwargs['device'] == 'sim' for _, kwargs, _ in calls)
    written = sim.solver('mpm').read()[field]
    assert np.isfinite(written).all()
    args, kwargs, result = calls[-1]
    again = getattr(run(*args, **kwargs), output)
    np.testing.assert_array_equal(getattr(result, output), again)
    if name == 'mpm_source_boundary_path':  # once per environment: the last call is the last environment
        assert len(calls) == len(written)
        np.testing.assert_array_equal(written[-1:], again)
    elif name == 'mpm_thermal_boundary':  # the term writes energy per mass: one rounding each way
        written = written * sim.solver('mpm').read()['particle_mass']
        np.testing.assert_allclose(written, again, rtol=2 * np.finfo(np.float32).eps)
    else:
        np.testing.assert_array_equal(written, again)
