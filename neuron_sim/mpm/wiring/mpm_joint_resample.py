"""``sim.tool('mpm_joint_resample', ...)``: merge and split particles of the attached MPM frame at once.

``merge_slot`` ``(env, group, member)`` (``-1`` padding), ``parent_slot`` and ``count``
``(env, request)``, ``fraction`` ``(env, request, child)`` and ``offset`` ``(env, request, child, xyz)``
are those of ``mpm_joint_resample``; both kinds of request read the same snapshot. The grid shape,
origin and spacing come from the frame. The particle material is ``material_id`` when it is attached,
else 0; ``species_fraction``, when attached, is the operator's particle fraction. The next id of an
environment is one above its largest ``particle_id``.

The result replaces the frame for subsequent steps (whole batch), with the operator's new ids, the
per-particle fields carried as history and the particle-to-grid ``grid_mass`` and ``grid_momentum``
of the new particles. With ``temperature`` attached, ``mpm_thermal_remesh`` carries it from the
merged sources to their survivor and from each parent to its children (it is then not merge history, so
merged particles may differ in temperature); the material curves are then required keywords.

The operators run on the Sim's device: their NumPy references on ``'cpu'``, their kernels on ``'simulator'`` and
``'trainium'``.

Returns ``{'resample': <mpm_joint_resample Result>, 'thermal': <mpm_thermal_remesh Result or None>}``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, mpm_particle_refine, mpm_thermal_remesh

__all__ = ['run', 'species']


def species(current):
    """``(fraction, names)``: the operator's particle fraction and the history columns without it."""
    fields = current.fields
    if 'species_fraction' in current.added:
        value = fields['species_fraction']
        fraction = value.reshape(*value.shape[:2], -1).astype(fields['particle_mass'].dtype)
        return fraction, _resample.columns(current, exclude=('species_fraction',))
    fraction = np.zeros((*fields['particle_mass'].shape, 1), fields['particle_mass'].dtype)
    return fraction, _resample.columns(current)


def _joint(device, particles, *requests, grid_shape, origin=(0, 0, 0), spacing=1):
    """``mpm_joint_resample`` on ``device`` through its flat entry (``run``, the kernel's on a device), returned as
    the reference's ``Result`` (particle fields in the dtypes of ``particles``, the grid ``(env, *grid_shape)``)."""
    flat = ops.run('mpm_joint_resample', *particles, *requests, grid_shape=grid_shape, origin=origin, spacing=spacing,
                   device=device)
    record = type(particles)(*(np.asarray(value).astype(field.dtype, copy=False)
                               for value, field in zip(flat[:9], particles, strict=True)))
    nenv, shape = len(particles.particle_mass), tuple(int(size) for size in grid_shape)
    Result = ops.reference('mpm_joint_resample', 'Result')
    return Result(record, *flat[9:-2], np.reshape(flat[-2], (nenv, *shape)), np.reshape(flat[-1], (nenv, *shape, 3)))


def run(sim, merge_slot, parent_slot, count, fraction, offset, knot_temperature=None, specific_heat=None,
        reference_temperature=None, reference_enthalpy=None):
    current = _resample.frame(sim, 'mpm_joint_resample')
    curves = mpm_thermal_remesh.curve('mpm_joint_resample', current, dict(
        knot_temperature=knot_temperature, specific_heat=specific_heat,
        reference_temperature=reference_temperature, reference_enthalpy=reference_enthalpy))
    particle_fraction, names = species(current)
    if curves is not None:
        # mpm_thermal_remesh carries the temperature to every merge survivor and child, so it is not merge
        # history: merged particles may differ in it (the operator requires equal history columns).
        names = tuple(name for name in names if name != 'temperature')
    particles = _resample.pack(current, names)
    dtype = particles.particle_mass.dtype
    particle_id = current.fields['particle_id']
    next_id = (np.maximum(particle_id.max(axis=1, initial=-1), -1) + 1).astype(particle_id.dtype)
    merge_slot, parent_slot, count = (np.asarray(value, np.int64) for value in (merge_slot, parent_slot, count))
    fraction, offset = np.asarray(fraction, dtype), np.asarray(offset, dtype)
    result = _resample.batched(current, partial(_joint, current.device), (particles, particle_id, particle_fraction, next_id, merge_slot,
                                               parent_slot, count, fraction, offset),
                               grid_shape=current.layout.dimensions.grid_shape)
    fields = _resample.unpack(current, result.particles, names)
    fields['particle_id'] = result.particle_id
    if 'species_fraction' in current.added:
        fields['species_fraction'] = result.particle_fraction.reshape(current.fields['species_fraction'].shape)
    nenv = len(particle_id)
    fields['grid_mass'] = result.grid_mass.reshape(nenv, -1)
    fields['grid_momentum'] = result.grid_momentum.reshape(nenv, -1, 3)
    thermal = None
    if curves is not None:
        # Every live slot keeps its temperature until the carry below replaces the targets; retired slots get
        # zero, as the operator gives the history of a retired slot.
        before = current.fields['temperature']
        valid = result.particles.particle_valid.reshape(nenv, -1, *(1,) * (before.ndim - 2))
        fields['temperature'] = np.where(valid, before, 0).astype(before.dtype)
        ok = ops.reference('mpm_joint_resample', 'OK')
        merged = (merge_slot >= 0) & (result.merge_reason == ok)[..., None]
        merge_target = np.broadcast_to(result.merge_target[..., None], merge_slot.shape)
        split = (result.child_slot >= 0) & (result.split_reason == ok)[..., None]
        children = np.where(split, result.child_slot, -1)
        parent = np.broadcast_to(parent_slot[..., None], children.shape)
        share = mpm_particle_refine.split_share(count, fraction, children)
        source = np.concatenate((np.where(merged, merge_slot, -1).reshape(nenv, -1), parent.reshape(nenv, -1)), 1)
        target = np.concatenate((np.where(merged, merge_target, -1).reshape(nenv, -1), children.reshape(nenv, -1)), 1)
        weight = np.concatenate((merged.astype(dtype).reshape(nenv, -1), share.reshape(nenv, -1)), 1)
        fields['temperature'], thermal = mpm_thermal_remesh.carry(
            current.fields, fields, particles.material, result.particles.material,
            *mpm_thermal_remesh.edges(source, target, weight), curves, current.device)
    _resample.write(current, **fields)
    return {'resample': result, 'thermal': thermal}
