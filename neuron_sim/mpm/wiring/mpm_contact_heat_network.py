"""Conduction within materials and contact heat between them after the MPM advance:
``Options(terms=(ops.Use('mpm_contact_heat_network', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``); the material of a particle is the added field ``material_id``. It advances the
added field ``temperature`` by one step of the model timestep and accumulates the pair heats in the
added field ``contact_heat_history`` (node, material, material), which the operator clears where a
contact is lost; ``sim.reset`` restores it with the rest of the frame. Constants: ``specific_heat``
(scalar or (nenv, nparticle)), ``resistance`` (square material matrix, broadcast to (nenv, node,
material, material); +inf insulates; its last axis gives the number of materials), ``rounds`` (sweeps)
and ``conductance`` (scalar, xyz or material-by-xyz). Every pair is in contact where its resistance is
finite. The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"``
and ``"trainium"`` its kernel.
"""

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, device, particle_mass, temperature, material_id, particle_valid, node_index, weight, neighbor_valid,
        contact_heat_history, specific_heat, resistance, rounds, conductance):
    """Return ``{'temperature', 'contact_heat_history'}`` after the step, whole batch."""
    dt, shape = _thermal.grid(sim, particle_mass.dtype)
    result = ops.run(
        'mpm_contact_heat_network', particle_mass, _thermal.per_particle(specific_heat, particle_mass), temperature,
        material_id, particle_valid, node_index, weight, neighbor_valid, shape, resistance, dt, int(rounds),
        conductance=conductance, history=contact_heat_history, device=device)
    return {'temperature': result.particle_temperature, 'contact_heat_history': result.history}
