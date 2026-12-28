"""Compressible Newtonian fluid as the MPM stress model: ``Options(stress='mpm_fluid_stress')``.

It takes the place of ``mpm_stress_scatter``. The fluid reads the frame's ``volume_ratio`` (J),
``bulk_modulus`` and ``viscosity``; its velocity gradient comes from this step's particle-to-grid
transfer, grid velocity = momentum / mass (``mpm_grid_update`` with no force and no gravity). It
advances J itself: the step keeps the operator's J as ``volume_ratio`` (and ``volume`` = V0 J), while
``deformation_gradient`` is still advanced by the gradient stage. Written: ``grid_force``,
``stress`` (Cauchy), ``pressure``, ``abnormal``; ``piola``, ``tau`` and ``slot_force`` stay zero;
``material_valid`` is the active particles the operator does not flag.
"""

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ()
OPTIONAL = {}
READS = ()


def run(step):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    velocity = _ports.grid_update(step, frame.grid_mass, frame.grid_momentum)
    _, ratio, _, pressure, stress, force, abnormal = _ports.stage(
        step, 'mpm_fluid_stress', (
            frame.particle_mass, frame.reference_volume, frame.volume_ratio, velocity, frame.node_index,
            frame.weight_gradient, step.dt, frame.bulk_modulus, frame.viscosity, step.active, frame.neighbor_valid),
        updated_volume_ratio=frame.volume_ratio, pressure=frame.pressure, stress=frame.stress, force=frame.grid_force,
        abnormal=frame.abnormal)
    step.volume_ratio = ratio
    step.set(stress=stress, pressure=pressure, abnormal=abnormal)
    return frame.piola, frame.tau, frame.slot_force, force, step.active & ~abnormal
