"""``Options(terms=(ops.Use('mpm_heat_transfer', ...),))`` after the MPM advance."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)


def test_mpm_heat_transfer_after_term():
    values = _values()
    plain = _run(values)
    result = _run(values, terms=(ops.Use('mpm_heat_transfer', specific_heat=2, conductance=.5, boundary_power=0,
                                         fixed=False, fixed_temperature=0),),
                  added={'temperature': TEMPERATURE.copy()})
    for name, value in plain.items():
        assert_array_equal(result[name], value, err_msg=name)
    expected = ops.reference('mpm_heat_transfer')(
        result['particle_mass'], np.full_like(result['particle_mass'], 2), TEMPERATURE, result['particle_valid'],
        result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, .5, DT)
    assert np.any(expected.particle_temperature != TEMPERATURE)
    assert_array_equal(result['temperature'], expected.particle_temperature)


@pytest.mark.parametrize('name', ['mpm.mpm_heat_transfer', '_mpm_heat_transfer'])
def test_mpm_heat_transfer_other_spellings(name):
    # Every spelling ops.get accepts declares the added temperature, as the plain name does.
    constants = dict(specific_heat=2, conductance=.5, boundary_power=0, fixed=False, fixed_temperature=0)
    plain = _run(_values(), terms=(ops.Use('mpm_heat_transfer', **constants),),
                 added={'temperature': TEMPERATURE.copy()})
    spelled = _run(_values(), terms=(ops.Use(name, **constants),), added={'temperature': TEMPERATURE.copy()})
    assert spelled.keys() == plain.keys()
    for key, value in plain.items():
        assert_array_equal(spelled[key], value, err_msg=key)


def test_mpm_heat_transfer_boundary_power_and_fixed_nodes():
    fixed = np.zeros((2, 12), np.bool_)
    fixed[:, 0] = True
    term = ops.Use('mpm_heat_transfer', specific_heat=2, conductance=.5, boundary_power=1.5, fixed=fixed,
                   fixed_temperature=320)
    result = _run(_values(), terms=(term,), added={'temperature': TEMPERATURE.copy()})
    expected = ops.reference('mpm_heat_transfer')(
        result['particle_mass'], np.full_like(result['particle_mass'], 2), TEMPERATURE, result['particle_valid'],
        result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, .5, DT, boundary_power=1.5,
        fixed=fixed, fixed_temperature=320)
    assert np.any(expected.boundary_heat != 0)
    assert_array_equal(result['temperature'], expected.particle_temperature)


def test_mpm_heat_transfer_refusals():
    import neuron_sim as ns

    sim = _sim()
    with pytest.raises(ValueError, match='constants: missing'):
        sim.attach(ns.mpm.Options(state=_values(), terms=(ops.Use('mpm_heat_transfer', specific_heat=2),)))
    sim = _sim()
    with pytest.raises(ValueError, match='material_id'):
        sim.attach(ns.mpm.Options(state=_values(), terms=(ops.Use('mpm_heat_transfer', specific_heat=2,
                                                                  conductance=.5, boundary_power=0, fixed=False,
                                                                  fixed_temperature=0),),
                                  added={'material_id': np.zeros((2, 3), np.int32)}))


@pytest.mark.simulator
def test_mpm_heat_transfer_after_term_on_simulator():
    """On the simulator the term runs the kernel of mpm_heat_transfer (one build per step), never its NumPy
    reference, and writes the particle temperature the reference gives on the same stencil within 16 float32 eps
    of 1 + |value| (the bound of the operator's kernel tests); on cpu it runs the reference and builds no kernel."""
    from unittest import mock

    import neuron_sim as ns

    fixed = np.zeros((2, 12), np.bool_)
    fixed[:, 0] = True
    constants = dict(specific_heat=2, conductance=.5, boundary_power=1.5, fixed=fixed, fixed_temperature=320)
    kernel, reference = ops.locate('mpm_heat_transfer', 'kernel'), ops.locate('mpm_heat_transfer', 'reference')
    written = {}
    for device in ('sim', 'reference'):
        sim = _sim(device=device)
        sim.attach(ns.mpm.Options(state=_values(), terms=(ops.Use('mpm_heat_transfer', **constants),),
                                  added={'temperature': TEMPERATURE.copy()}))
        with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
              mock.patch.object(reference, 'run', wraps=reference.run) as numpy):
            sim.step()
        if device == 'sim':
            assert build.call_count == 1 and not numpy.called, (build.call_count, numpy.call_count)
        else:
            assert numpy.call_count == 1 and not build.called, (build.call_count, numpy.call_count)
        written[device] = result = sim.solver('mpm').read()
        expected = ops.reference('mpm_heat_transfer')(
            result['particle_mass'], np.full_like(result['particle_mass'], 2), TEMPERATURE, result['particle_valid'],
            result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, .5, DT,
            boundary_power=1.5, fixed=fixed, fixed_temperature=320).particle_temperature
        assert np.any(expected != TEMPERATURE)
        actual = result['temperature']
        error = np.abs(actual - expected.astype(np.float64)) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
        assert actual.dtype == np.float32 and np.isfinite(actual).all() and error.max() <= 1, float(error.max())
