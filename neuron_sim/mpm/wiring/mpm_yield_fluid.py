"""Yield-stress (Bingham) fluid as the MPM stress model: ``Options(stress=ops.Use('mpm_yield_fluid', ...))``.

It takes the place of ``mpm_stress_scatter``. Its velocity gradient comes from this step's
particle-to-grid transfer, grid velocity = momentum / mass (``mpm_grid_update`` with no force and no
gravity); the volume is V0 J with the J at the start of the step. The dissipated work heats the
particle: the added field ``temperature`` is advanced by it. Constants: ``yield_stress``,
``plastic_viscosity``, ``regularization`` and ``heat_capacity`` (total J/K per particle), scalars or
(nenv, nparticle). Written: ``grid_force``, ``stress`` (deviatoric) and ``temperature``; ``piola``,
``tau`` and ``slot_force`` stay zero; ``material_valid`` is the active particles. Rates, viscosity and
power are not kept.
"""

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('yield_stress', 'plastic_viscosity', 'regularization', 'heat_capacity')
OPTIONAL = {}
READS = ()


def run(step, yield_stress, plastic_viscosity, regularization, heat_capacity):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    velocity = _ports.grid_update(step, frame.grid_mass, frame.grid_momentum)
    result = _ports.stage(
        step, 'mpm_yield_fluid', (
            velocity, frame.node_index, frame.weight_gradient, frame.reference_volume * frame.volume_ratio,
            yield_stress, plastic_viscosity, regularization, heat_capacity, frame.temperature, step.dt, step.active,
            frame.neighbor_valid),
        stress=frame.stress, temperature=frame.temperature, grid_force=frame.grid_force)
    step.set(stress=result.stress, temperature=result.temperature)
    return frame.piola, frame.tau, frame.slot_force, result.grid_force, step.active
