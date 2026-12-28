"""``sim.tool('mpm_cell_resample', ...)``: replace the particles of grid cells in the attached MPM frame.

Each request ``(env, request)`` names an xyz ``cell`` of the frame's grid, a ``material`` and a
``count`` of new particles; ``target_slot`` and ``target_position`` ``(env, request, target[, xyz])``
place them and ``candidate`` ``(env, request, target, edge)`` lists the frame slots they draw from
(``-1`` padding), as ``mpm_cell_resample`` takes them. The grid origin and spacing come from
``grid_position``. The particle material is ``material_id`` when it is attached, else 0.

The resampled particles replace the frame for subsequent steps (whole batch): positions, velocities,
masses, ``reference_volume``, ``particle_valid``, ``deformation_gradient``, ``affine`` and the
per-particle fields carried as history. New particles get new ``particle_id`` values above the
environment's largest; retired slots get -1. With ``temperature`` attached, ``mpm_thermal_remesh``
carries it along the resample weights; the material curves are then required keywords.

The operators run on the Sim's device: their NumPy references on ``'cpu'``, their kernels on ``'simulator'`` and
``'trainium'``.

Returns ``{'resample': <mpm_cell_resample Result>, 'thermal': <mpm_thermal_remesh Result or None>}``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, mpm_thermal_remesh

__all__ = ['run']


def _resample_on(device, particles, *requests, **geometry):
    """``mpm_cell_resample`` on ``device``. On a device the kernel's outputs, named as the fields of the reference's
    ``Particles`` and ``Result``, are returned in those records with the dtypes of ``particles``."""
    result = ops.run('mpm_cell_resample', particles, *requests, device=device, **geometry)
    if device == 'reference':
        return result
    Result = ops.reference('mpm_cell_resample', 'Result')
    record = type(particles)(*(np.asarray(result[name]).astype(value.dtype, copy=False)
                               for name, value in zip(particles._fields, particles, strict=True)))
    return Result(record, *(result[name] for name in Result._fields[1:]))


def run(sim, cell, material, count, target_slot, target_position, candidate, knot_temperature=None,
        specific_heat=None, reference_temperature=None, reference_enthalpy=None):
    current = _resample.frame(sim, 'mpm_cell_resample')
    curves = mpm_thermal_remesh.curve('mpm_cell_resample', current, dict(
        knot_temperature=knot_temperature, specific_heat=specific_heat,
        reference_temperature=reference_temperature, reference_enthalpy=reference_enthalpy))
    names = _resample.columns(current)
    particles = _resample.pack(current, names)
    dtype = particles.particle_mass.dtype
    requests = (np.asarray(cell, np.int64), np.asarray(material, np.int64), np.asarray(count, np.int64),
                np.asarray(target_slot, np.int64), np.asarray(target_position, dtype), np.asarray(candidate, np.int64))
    result = _resample.batched(current, partial(_resample_on, current.device), (particles, *requests))
    fields = _resample.unpack(current, result.particles, names)
    _, _, count, target_slot, _, candidate = requests
    ready = ~result.unhandled
    live = (np.arange(target_slot.shape[-1]) < count[..., None]) & ready[..., None]
    destination = np.zeros(particles.particle_valid.shape, bool)
    env = np.broadcast_to(np.arange(len(target_slot))[:, None, None], target_slot.shape)
    destination[env[live], target_slot[live]] = True
    fields['particle_id'] = _resample.fresh_ids(current.fields['particle_id'], fields['particle_valid'], destination)
    thermal = None
    if curves is not None:
        source, target, share = mpm_thermal_remesh.edges(candidate, target_slot[..., None], result.source_weight)
        fields['temperature'], thermal = mpm_thermal_remesh.carry(
            current.fields, fields, particles.material, result.particles.material, source, target, share, curves,
            current.device)
    _resample.write(current, **fields)
    return {'resample': result, 'thermal': thermal}
