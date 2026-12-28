"""Glue of ``sph_thermal_buoyancy``: Boussinesq buoyancy from temperature, before each SPH step.

Runs ``sph_thermal_buoyancy`` on the SPH state with the reference density of each particle's material
(``material_params[..., 0]``) and no further acceleration, on the Sim's device: on ``"cpu"`` its NumPy
reference, on ``"simulator"`` and ``"trainium"`` its kernel. The kernel reads the material fields from a
table by material id: each environment's distinct ``(reference_temperature, reference_density,
thermal_expansion)`` rows become its table (``materials``) and every particle's row its id, so the kernel takes
the values the reference takes, particle by particle. Only the velocity it returns is written; the step
advances positions with it.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['entry', 'materials']


def materials(reference_temperature, reference_density, thermal_expansion, valid):
    """``(material_id (E, N) int32, materials (E, M, 3))``: the kernel's material table of the per-particle values.

    Row ``k`` of an environment's table is ``(T0, rho0, beta)`` of its ``k``-th distinct triple (compared bit for
    bit, so a NaN is its own row); M is the largest number of distinct triples of an environment, and shorter
    tables repeat their last row (an environment without particles has one zero row). Invalid particles keep their values, like the reference, which leaves them out.
    """
    valid = np.asarray(valid, bool)
    rows = np.stack(np.broadcast_arrays(reference_temperature, reference_density, thermal_expansion), axis=-1)
    rows = np.ascontiguousarray(np.broadcast_to(rows, (*valid.shape, 3)), np.float32)
    keys = rows.view(np.uint32)
    ids = np.zeros(valid.shape, np.int32)
    tables = []
    for env in range(len(rows)):
        _, first, inverse = np.unique(keys[env], axis=0, return_index=True, return_inverse=True)
        ids[env] = inverse.reshape(-1)
        tables.append(rows[env][first] if len(first) else np.zeros((1, 3), np.float32))
    width = max((len(table) for table in tables), default=1)
    table = np.zeros((len(tables), width, 3), np.float32)
    for env, rows_of in enumerate(tables):
        table[env] = np.concatenate((rows_of, np.repeat(rows_of[-1:], width - len(rows_of), axis=0)))
    return ids, table


def entry(pos, vel, mass, valid, temperature, material_params, dt, reference_temperature, thermal_expansion,
          gravity, device='reference'):
    """Return ``vel`` after the buoyancy kick over ``dt`` on ``device`` (the Sim's).

    reference_temperature  T0 (K), scalar or (E, N).
    thermal_expansion      beta (1/K), scalar or (E, N).
    gravity                (3,) or (E, 3), m/s².
    """
    if device == 'reference':
        result = ops.run('sph_thermal_buoyancy', pos, vel, mass, valid, temperature, reference_temperature,
                         material_params[..., 0], thermal_expansion, gravity, np.zeros_like(pos), dt, device=device)
    else:
        material_id, table = materials(reference_temperature, material_params[..., 0], thermal_expansion, valid)
        result = ops.run('sph_thermal_buoyancy', pos, vel, mass, valid, temperature, material_id, table, gravity,
                         np.zeros_like(pos), dt, device=device)
    return {'vel': result['vel']}
