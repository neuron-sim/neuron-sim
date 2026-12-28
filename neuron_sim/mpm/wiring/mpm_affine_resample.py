"""``sim.tool('mpm_affine_resample', ...)``: APIC split and merge of particle groups in the attached MPM frame.

``source_slot`` and ``target_slot`` ``(env, request, slot)`` (sources padded with -1), positive
``target_weight`` on the used targets and the physical xyz ``offset`` ``(env, request, slot, xyz)``
are those of ``mpm_affine_resample``. The grid shape, origin and spacing come from the frame. The
particle material is ``material_id`` when it is attached, else 0.

The result replaces the frame for subsequent steps (whole batch), with the per-particle fields
carried as history and the operator's ``grid_mass`` and ``grid_momentum`` of the new particles. New
particles get new ``particle_id`` values above the environment's largest; retired slots get -1.

The operator runs on the Sim's device: its NumPy reference on ``'cpu'``, its kernel on ``'simulator'`` and
``'trainium'``.

Returns the ``mpm_affine_resample`` Result.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample

__all__ = ['run']


def run(sim, source_slot, target_slot, target_weight, offset):
    current = _resample.frame(sim, 'mpm_affine_resample')
    names = _resample.columns(current)
    particles = _resample.pack(current, names)
    dtype = particles.particle_mass.dtype
    source_slot, target_slot = np.asarray(source_slot, np.int32), np.asarray(target_slot, np.int32)
    target_weight = np.asarray(target_weight, dtype)
    result = _resample.batched(current, partial(ops.run, 'mpm_affine_resample', device=current.device),
                               (particles, source_slot, target_slot, target_weight, np.asarray(offset, dtype)),
                               grid_shape=current.layout.dimensions.grid_shape)
    fields = _resample.unpack(current, result.particles, names)
    written = (target_weight > 0) & ~result.unhandled[..., None]
    env = np.broadcast_to(np.arange(len(target_slot))[:, None, None], target_slot.shape)
    destination = np.zeros(particles.particle_valid.shape, bool)
    destination[env[written], target_slot[written]] = True
    fields['particle_id'] = _resample.fresh_ids(current.fields['particle_id'], fields['particle_valid'], destination)
    nenv = len(target_slot)
    fields['grid_mass'] = result.grid_mass.reshape(nenv, -1)
    fields['grid_momentum'] = result.grid_momentum.reshape(nenv, -1, 3)
    _resample.write(current, **fields)
    return result
