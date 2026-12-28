"""``Options(transfer='mpm_affine_transfer')``: APIC deposit and gather around the elastic stages."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from tests.mpm.wiring.test_advance import DT, _active, _elastic_force, _run, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
GRAVITY = np.array([0, 0, -1], np.float32)


def test_mpm_affine_transfer_slots():
    values = _values()
    result = _run(values, transfer='mpm_affine_transfer')
    active = _active(result)
    scatter = ops.reference('mpm_affine_transfer', 'particle_to_grid')
    fit = ops.reference('mpm_affine_transfer', 'grid_to_particle')
    mass, momentum = np.zeros((2, 12), np.float32), np.zeros((2, 12, 3), np.float32)
    geometry = [(*_thermal.geometry(values['grid_position'], GRID_SHAPE, row), GRID_SHAPE) for row in range(2)]
    for row in range(2):
        rows = slice(row, row + 1)
        grid_mass, grid_momentum = scatter(values['particle_position'][rows], values['particle_mass'][rows],
                                           values['particle_velocity'][rows], values['affine'][rows], active[rows],
                                           *geometry[row])
        mass[row], momentum[row] = grid_mass[0], grid_momentum[0]
    assert_array_equal(result['grid_momentum'], momentum)
    free = ops.reference('mpm_grid_update')(mass, momentum, _elastic_force(values, result) + values['external_force'],
                                            GRAVITY, DT)
    assert_array_equal(result['grid_velocity'], free)
    velocity, affine = np.zeros((2, 3, 3), np.float32), np.zeros((2, 3, 3, 3), np.float32)
    for row in range(2):
        rows = slice(row, row + 1)
        recovered, slope = fit(values['particle_position'][rows], mass[rows], free[rows], active[rows], *geometry[row])
        velocity[row], affine[row] = recovered[0], slope[0]
    assert_array_equal(result['particle_velocity_new'], velocity)
    assert_array_equal(result['affine'], np.where(active[..., None, None], affine, values['affine']))



AFFINE = np.array([[.5, -1, .25], [1, 0, -.5], [-.25, .75, 0]], np.float32)


def _bounded(name, actual, expected):
    """``actual`` within 16 float32 eps of 1 + |expected| (the bound of the operator's kernel test), elementwise."""
    bound = 16 * np.finfo(np.float32).eps
    error = np.abs(actual - expected.astype(np.float64)) / (bound * (1 + np.abs(expected)))
    assert actual.dtype == np.float32 and np.isfinite(actual).all() and error.max() <= 1, (name, float(error.max()))


def _check(values, result):
    """The grid mass and momentum are the reference deposit's on the step's particles, and the particle velocity and
    affine velocity the reference fit to the grid velocity the step solved, within :func:`_bounded`, on a scene
    whose fitted affine velocity is not zero."""
    from neuron_sim.mpm.core.mpm_affine_transfer import reference

    active = _active(result)
    geometry = [(*_thermal.geometry(values['grid_position'], GRID_SHAPE, row), GRID_SHAPE) for row in range(2)]
    for row in range(2):
        rows = slice(row, row + 1)
        mass, momentum = reference.particle_to_grid(
            values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
            values['affine'][rows], active[rows], *geometry[row])
        _bounded('grid_mass', result['grid_mass'][rows], mass)
        _bounded('grid_momentum', result['grid_momentum'][rows], momentum)
        velocity, affine = reference.grid_to_particle(
            values['particle_position'][rows], result['grid_mass'][rows], result['grid_velocity'][rows],
            active[rows], *geometry[row])
        _bounded('particle_velocity_new', result['particle_velocity_new'][rows], velocity)
        _bounded('affine', result['affine'][rows],
                 np.where(active[rows, ..., None, None], affine, values['affine'][rows]))
        assert np.abs(affine[active[rows]]).max() > 1e-3


def _counted(step):
    """Run ``step()`` and return ``(kernel builds, deposit references, fit references)`` and the builds'
    ``reconstruct`` flags."""
    from unittest import mock

    from neuron_sim.mpm.core.mpm_affine_transfer import kernel, reference

    with (mock.patch.object(kernel, 'build', wraps=kernel.build) as build,
          mock.patch.object(reference, 'particle_to_grid', wraps=reference.particle_to_grid) as scatter,
          mock.patch.object(reference, 'grid_to_particle', wraps=reference.grid_to_particle) as fit):
        step()
    return (build.call_count, scatter.call_count, fit.call_count), [call.kwargs['reconstruct']
                                                                     for call in build.call_args_list]


def _attached(device):
    import neuron_sim as ns

    values = _values()
    values['affine'] = np.tile(AFFINE, (2, 3, 1, 1))
    sim = _sim(device=device)
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()},
                              transfer='mpm_affine_transfer'))
    return values, sim


@pytest.mark.simulator
def test_mpm_affine_transfer_on_simulator():
    """On the simulator the transfer launches the operator's kernel twice a step (the deposit, then the fit on the
    final grid velocity; one build each for the one grid geometry of the batch) and never calls its NumPy
    references; on cpu it calls the references and builds no kernel. Results: :func:`_check`."""
    for device in ('sim', 'reference'):
        values, sim = _attached(device)
        counts, flags = _counted(sim.step)
        assert counts == ((2, 0, 0) if device == 'sim' else (0, 2, 2)), (device, counts)
        assert flags == ([False, True] if device == 'sim' else []), flags
        _check(values, sim.solver('mpm').read())


def launch_advance(device):
    """The host advance of the attached scene with the transfer's kernels launched on ``device`` (``'sim'`` or
    ``'trn'``), called outside the Sim (attach takes the host advance on cpu and simulator only; the chip test
    launches the same kernels on trainium through ``ops.launch``). Checked as the simulator test checks the Sim."""
    from neuron_sim.mpm import solver
    from neuron_sim.mpm.core import mpm_step_state as state
    from neuron_sim.mpm.wiring import advance

    values, sim = _attached('reference')
    plan = solver._plan(sim.solver('mpm').options)
    data = sim._data
    result = {}
    counts, flags = _counted(lambda: result.update(frame=advance.run(sim._model.cast(data.dtype), data, plan,
                                                                     device=device)))
    assert counts == (2, 0, 0) and flags == [False, True], (counts, flags)
    frame = result['frame']
    _check(values, {name: getattr(frame, name) for name in state.build(sim._model, 2, np.float32).shapes})


@pytest.mark.simulator
def test_mpm_affine_transfer_advance_on_simulator():
    """:func:`launch_advance` on the simulator."""
    launch_advance('sim')
