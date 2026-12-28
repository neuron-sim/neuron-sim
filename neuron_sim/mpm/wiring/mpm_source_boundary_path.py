"""Moving heat sources, grid conduction and fixed-temperature nodes after the MPM advance:
``Options(terms=(ops.Use('mpm_source_boundary_path', ...),))``.

The term runs after every step on the stencil of the step just taken (``node_index``, ``weight``,
``neighbor_valid``) and on the particles where the step left them (``particle_position``, ``volume`` =
V0 J); the material of a particle is the added field ``material_id``. Each source moves on the
straight path ``start + velocity * t``; over the step just taken (from ``time - dt`` to ``time``) it
deposits its power into the particles within its radius, in ``substeps`` equal thermal substeps with
conduction through the grid faces and the fixed nodes held at their temperature. It advances the added
field ``enthalpy`` (total particle enthalpy, J, on the heat-capacity curves) and writes the particle
``temperature`` (K). Constants: the curves ``knot_temperature`` and ``specific_heat`` ((material,
knot)), ``reference_temperature`` and ``reference_enthalpy`` ((material,), enthalpy per mass),
``conductance`` (scalar or xyz per face), ``substeps``, ``start`` and ``velocity`` ((source, 3) or
(nenv, source, 3)), ``radius`` and ``power`` (W; (source,) or (nenv, source)), ``material_mask``
((source, material) or (nenv, source, material)), ``fixed`` and ``fixed_temperature`` (broadcast over
(nenv, node)). Every source is on for the whole step. The grid origin and spacing come from
``grid_position``; the ledgers and per-substep records are not kept. The operator runs on the Sim's
device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"`` its kernel, once per
environment.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['run']


def run(sim, device, time, particle_position, particle_mass, volume, material_id, particle_valid, enthalpy, node_index,
        weight, neighbor_valid, grid_position, knot_temperature, specific_heat, reference_temperature,
        reference_enthalpy, conductance, substeps, start, velocity, radius, power, material_mask, fixed,
        fixed_temperature):
    """Return ``{'enthalpy', 'temperature'}`` after the step, whole batch."""
    nenv, dtype = len(particle_mass), particle_mass.dtype
    dt, shape = _thermal.grid(sim, dtype)
    begin, end = _thermal.path(start, velocity, time, dt, nenv, dtype)
    tables = tuple(np.asarray(value, dtype) for value in (
        knot_temperature, specific_heat, reference_temperature, reference_enthalpy))
    sources = (begin, end, environment_table(radius, nenv, dtype, 2), environment_table(power, nenv, dtype, 2),
               environment_table(material_mask, nenv, np.bool_, 3))
    nnode = grid_position.shape[1]
    pinned = np.broadcast_to(np.asarray(fixed, np.bool_), (nenv, nnode))
    target = np.broadcast_to(np.asarray(fixed_temperature, dtype), (nenv, nnode))
    particles = (particle_position, particle_mass, volume, material_id, particle_valid, enthalpy, node_index, weight,
                 neighbor_valid)
    path = partial(ops.run, 'mpm_source_boundary_path', device=device)
    updated, temperature = enthalpy.copy(), np.zeros_like(particle_mass)
    for row in range(nenv):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(grid_position, shape, row)
        result = path(
            *(value[rows] for value in particles), *tables, shape, conductance, _thermal.schedule(dt, substeps),
            *(value[rows] for value in sources), origin=origin, spacing=spacing,
            fixed=np.ascontiguousarray(pinned[rows]), fixed_temperature=np.ascontiguousarray(target[rows]))
        updated[row], temperature[row] = result.particle_enthalpy[0], result.particle_temperature[0]
    return {'enthalpy': updated, 'temperature': temperature}
