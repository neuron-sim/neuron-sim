"""``sim.tool('mpm_particle_refine', ...)``: split particles of the attached MPM frame into unused slots.

``parent_slot`` and ``count`` ``(env, request)``, ``fraction`` ``(env, request, child)`` and the
physical xyz ``offset`` ``(env, request, child, xyz)`` are those of ``mpm_particle_refine``; a zero
count disables a request. The particle material is ``material_id`` when it is attached, else 0.

The refined particles replace the frame for subsequent steps (whole batch), with the per-particle
fields carried as history. Every child, the one that reuses its parent's slot included, gets a new
``particle_id`` above the environment's largest. With ``temperature`` attached,
``mpm_thermal_remesh`` carries it from each parent to its children; the material curves are then
required keywords.

The operators run on the Sim's device: their NumPy references on ``'cpu'``, on ``'simulator'`` and ``'trainium'``
the kernel of ``mpm_particle_refine`` (built for the frame's capacity, the requests and the history width, launched
port by port) and that of ``mpm_thermal_remesh``.

Returns ``{'resample': <mpm_particle_refine Result>, 'thermal': <mpm_thermal_remesh Result or None>}``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports, _resample, mpm_thermal_remesh

__all__ = ['run', 'split_share']


def split_share(count, fraction, slots):
    """Share of the parent's mass that each written child ``(env, request, child)`` receives.

    The live positive fractions of a request, divided by their sum, as ``mpm_particle_refine``
    normalizes them; zero where ``slots`` is -1.
    """
    live = np.arange(fraction.shape[-1]) < count[..., None]
    positive = live & np.isfinite(fraction) & (fraction > 0) & (fraction <= 1)
    total = np.where(positive, fraction, 0).sum(axis=-1)
    written = slots >= 0
    return np.where(written, fraction / np.where(written.any(axis=-1), total, 1)[..., None], 0)


def _refine(device, particles, parent_slot, count, fraction, offset):
    """``mpm_particle_refine`` on ``device``: the NumPy reference on ``'reference'``; on a device the kernel, built
    for the frame's capacity, the requests and the history width, its outputs returned as the reference's
    ``Result``."""
    if device == 'reference':
        return ops.reference('mpm_particle_refine')(particles, parent_slot, count, fraction, offset)
    nenv, capacity = particles.particle_mass.shape
    requests, width = fraction.shape[1:]
    sizes = dict(capacity=capacity, requests=requests, width=width,
                 history=int(np.prod(particles.history.shape[2:], dtype=np.intp)))
    outputs = _ports.launch('mpm_particle_refine', device, nenv, sizes,
                            {**particles._asdict(), 'parent_slot': parent_slot, 'count': count, 'fraction': fraction,
                             'offset': offset})
    fields = _ports.shaped(outputs, **particles._asdict())
    slots = (np.full(fraction.shape, -1, np.intp) if 'child_slot' not in outputs
             else _ports.shaped(outputs, child_slot=(fraction.shape, np.intp))['child_slot'])
    unhandled = _ports.shaped(outputs, unhandled=((nenv,), np.bool_))['unhandled']
    Result = ops.reference('mpm_particle_refine', 'Result')
    return Result(type(particles)(**fields), slots, unhandled)


def run(sim, parent_slot, count, fraction, offset, knot_temperature=None, specific_heat=None,
        reference_temperature=None, reference_enthalpy=None):
    current = _resample.frame(sim, 'mpm_particle_refine')
    curves = mpm_thermal_remesh.curve('mpm_particle_refine', current, dict(
        knot_temperature=knot_temperature, specific_heat=specific_heat,
        reference_temperature=reference_temperature, reference_enthalpy=reference_enthalpy))
    names = _resample.columns(current)
    particles = _resample.pack(current, names)
    dtype = particles.particle_mass.dtype
    parent_slot, count = np.asarray(parent_slot, np.int64), np.asarray(count, np.int64)
    fraction = np.asarray(fraction, dtype)
    result = _refine(current.device, particles, parent_slot, count, fraction, np.asarray(offset, dtype))
    fields = _resample.unpack(current, result.particles, names)
    slots = result.child_slot
    destination = np.zeros(particles.particle_valid.shape, bool)
    env, _, _ = np.nonzero(slots >= 0)
    destination[env, slots[slots >= 0]] = True
    fields['particle_id'] = _resample.fresh_ids(current.fields['particle_id'], fields['particle_valid'], destination)
    thermal = None
    if curves is not None:
        parent = np.broadcast_to(parent_slot[..., None], slots.shape)
        source, target, share = mpm_thermal_remesh.edges(parent, slots, split_share(count, fraction, slots))
        fields['temperature'], thermal = mpm_thermal_remesh.carry(
            current.fields, fields, particles.material, result.particles.material, source, target, share, curves,
            current.device)
    _resample.write(current, **fields)
    return {'resample': result, 'thermal': thermal}
