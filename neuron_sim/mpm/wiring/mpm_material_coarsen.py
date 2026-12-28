"""``sim.tool('mpm_material_coarsen', ...)``: reduce the particles of grid cells in the attached MPM frame.

Each request ``(env, request)`` names an xyz ``cell`` of the frame's grid, a ``material`` and the
``count`` of survivors, as ``mpm_material_coarsen`` takes them. The grid origin and spacing come from
``grid_position``. The particle material is ``material_id`` when it is attached, else 0;
``species_fraction``, when attached, is the operator's particle fraction. Merged particles must agree
in ``deformation_gradient`` and in every field carried as history (the operator's history rule).

The result replaces the frame for subsequent steps (whole batch): survivors keep their slot and
``particle_id``, retired slots get -1.

The operator runs on the Sim's device: its NumPy reference on ``'cpu'``, its kernel on ``'simulator'`` and
``'trainium'``.

Returns the ``mpm_material_coarsen`` Result.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, mpm_joint_resample

__all__ = ['run']


def run(sim, cell, material, count):
    current = _resample.frame(sim, 'mpm_material_coarsen')
    particle_fraction, names = mpm_joint_resample.species(current)
    particles = _resample.pack(current, names)
    requests = (np.asarray(cell, np.int64), np.asarray(material, np.int64), np.asarray(count, np.int64))
    result = _resample.batched(current, partial(ops.run, 'mpm_material_coarsen', device=current.device),
                               (particles, current.fields['particle_id'], particle_fraction, *requests))
    fields = _resample.unpack(current, result.particles, names)
    fields['particle_id'] = result.particle_id
    if 'species_fraction' in current.added:
        fields['species_fraction'] = result.particle_fraction.reshape(current.fields['species_fraction'].shape)
    _resample.write(current, **fields)
    return result
