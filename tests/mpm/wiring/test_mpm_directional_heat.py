"""``Options(terms=(ops.Use('mpm_directional_heat', ...),))`` after the MPM advance."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)
AXES = np.broadcast_to(np.array([[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]], np.float32), (2, 3, 3, 3)).copy()


def test_mpm_directional_heat_after_term():
    values = _values()
    conductivity = (2, .5, 1)
    result = _run(values, terms=(ops.Use('mpm_directional_heat', specific_heat=2, conductivity=conductivity),),
                  added={'temperature': TEMPERATURE.copy(), 'reference_axes': AXES.copy()})
    specific = np.full_like(result['particle_mass'], 2)
    grid_temperature = ops.reference('mpm_heat_transfer')(
        result['particle_mass'], specific, TEMPERATURE, result['particle_valid'], result['node_index'],
        result['weight'], result['neighbor_valid'], GRID_SHAPE, 0, np.float32(0)).grid_temperature
    expected = ops.reference('mpm_directional_heat')(
        grid_temperature, result['particle_mass'], specific, TEMPERATURE, result['particle_valid'],
        result['node_index'], result['weight'], result['weight_gradient'], result['neighbor_valid'],
        result['deformation_gradient'], result['reference_volume'], AXES, conductivity, DT)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['reference_axes'], AXES)


def _expected(result, conductivity):
    """The particle temperature of the two NumPy references on the stencil the step wrote."""
    specific = np.full_like(result['particle_mass'], 2)
    grid_temperature = ops.reference('mpm_heat_transfer')(
        result['particle_mass'], specific, TEMPERATURE, result['particle_valid'], result['node_index'],
        result['weight'], result['neighbor_valid'], GRID_SHAPE, 0, np.float32(0)).grid_temperature
    return ops.reference('mpm_directional_heat')(
        grid_temperature, result['particle_mass'], specific, TEMPERATURE, result['particle_valid'],
        result['node_index'], result['weight'], result['weight_gradient'], result['neighbor_valid'],
        result['deformation_gradient'], result['reference_volume'], AXES, conductivity, DT).particle_temperature


@pytest.mark.simulator
def test_mpm_directional_heat_after_term_on_simulator():
    """On the simulator the term runs the kernels of mpm_heat_transfer (the nodal temperature) and of
    mpm_directional_heat, one build each per step, never their NumPy references; on cpu it runs both references and
    builds no kernel. The particle temperature is the references' on the same stencil within 16 float32 eps of
    1 + |value|, the bound of both operators' kernel tests (the nodal temperature enters the step through
    differences multiplied by dt V0 det(F) grad(N) k, so its error of that bound stays within it), and the step
    moves it by more than that bound."""
    from unittest import mock

    import neuron_sim as ns

    conductivity = (2, .5, 1)
    names = ('mpm_heat_transfer', 'mpm_directional_heat')
    kernels = [ops.locate(name, 'kernel') for name in names]
    references = [ops.locate(name, 'reference') for name in names]
    bound = 16 * np.finfo(np.float32).eps
    for device in ('sim', 'reference'):
        sim = _sim(device=device)
        sim.attach(ns.mpm.Options(state=_values(), terms=(
            ops.Use('mpm_directional_heat', specific_heat=2, conductivity=conductivity),),
            added={'temperature': TEMPERATURE.copy(), 'reference_axes': AXES.copy()}))
        with (mock.patch.object(kernels[0], 'build', wraps=kernels[0].build) as heat_build,
              mock.patch.object(kernels[1], 'build', wraps=kernels[1].build) as build,
              mock.patch.object(references[0], 'run', wraps=references[0].run) as heat_numpy,
              mock.patch.object(references[1], 'run', wraps=references[1].run) as numpy):
            sim.step()
        counts = heat_build.call_count, build.call_count, heat_numpy.call_count, numpy.call_count
        assert counts == ((1, 1, 0, 0) if device == 'sim' else (0, 0, 1, 1)), (device, counts)
        result = sim.solver('mpm').read()
        expected = _expected(result, conductivity)
        moved = np.abs(expected - TEMPERATURE.astype(np.float64)) / (bound * (1 + np.abs(TEMPERATURE)))
        assert moved.max() > 1, float(moved.max())
        actual = result['temperature']
        error = np.abs(actual - expected.astype(np.float64)) / (bound * (1 + np.abs(expected)))
        assert actual.dtype == np.float32 and np.isfinite(actual).all() and error.max() <= 1, float(error.max())
        assert_array_equal(result['reference_axes'], AXES)
