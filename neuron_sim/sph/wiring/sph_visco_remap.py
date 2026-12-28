"""Glue of ``sph_visco_remap``: remap of the SPH cloud and its polymer history onto new points.

``sim.tool('sph_visco_remap', target_pos=..., target_valid=..., material=..., modulus=...,
relaxation_time=..., conformation=None, history_material=None)``. The sources are the current
SPH particles (valid, positive finite mass). Per group of environments that share a support
radius (``_groups.by_support``), ``sph_cloud_remap`` on the Sim's device gives the source
weights onto the targets (unit heat capacity and one zero mass fraction fill its unused
channels), and ``sph_visco_remap`` on the Sim's device transports mass, momentum and conformation
with the support as kernel radius and the step's ``dt``. ``conformation`` (E, N, 3, 3) is the
source history; without it the declared fields ``conformation`` and ``history_material`` of the
SPH state are read. ``history_material`` defaults to the particles' ``material_id``. Returns the
operator's fields for the targets; nothing is written. Like ``sph_cloud_remap``, the tool raises
``NotImplementedError`` under ``Options(advance='periodic')`` (no minimum images). Both operators run their
kernels on ``"simulator"`` and ``"trainium"``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_support
from neuron_sim.sph.wiring.sph_cloud_remap import periodic_refused

__all__ = ['entry']


def entry(sim, dt, target_pos, target_valid, material, modulus, relaxation_time, conformation=None,
          history_material=None):
    """Return the outputs of ``sph_visco_remap`` for the targets, full batch.

    target_pos (E, T, 3), target_valid (E, T), material (E, T) signed target material ids.
    modulus (Pa) and relaxation_time (s): scalar or (E, T).
    """
    solver = sim.solver('sph')
    periodic_refused(solver, 'sph_visco_remap')
    state = solver.read('pos', 'vel', 'mass', 'valid', 'material_id', 'support')
    if conformation is None:
        if not {'conformation', 'history_material'} <= set(solver.fields):
            raise ValueError('sph_visco_remap: pass conformation (E, N, 3, 3) or declare it in the SPH options')
        declared = solver.read('conformation', 'history_material')
        conformation = declared['conformation']
        if history_material is None:
            history_material = declared['history_material']
    if history_material is None:
        history_material = state['material_id']
    pos, vel, mass = state['pos'], state['vel'], state['mass']
    dtype = pos.dtype
    source = state['valid'] & np.isfinite(mass) & (mass > 0)
    target_pos = np.asarray(target_pos, dtype)
    target_valid = np.asarray(target_valid, bool)
    material = np.asarray(material)
    conformation = np.asarray(conformation, dtype)
    history_material = np.asarray(history_material)
    modulus, relaxation_time = (np.broadcast_to(np.asarray(value, dtype), target_valid.shape)
                                for value in (modulus, relaxation_time))
    remap = partial(ops.run, 'sph_cloud_remap', device=sim._device)
    transport = partial(ops.run, 'sph_visco_remap', device=sim._device)

    def group(rows, radius):
        weights = remap(pos[rows], vel[rows], mass[rows], np.zeros_like(mass[rows]), np.ones_like(mass[rows]),
                        np.zeros((*mass[rows].shape, 1), dtype), source[rows], target_pos[rows], target_valid[rows],
                        radius)['source_weight']
        return transport(weights, mass[rows], vel[rows], source[rows], conformation[rows], history_material[rows],
                         target_pos[rows], target_valid[rows], material[rows], radius, modulus[rows],
                         relaxation_time[rows], dt[rows])

    return by_support(state['support'], group)
