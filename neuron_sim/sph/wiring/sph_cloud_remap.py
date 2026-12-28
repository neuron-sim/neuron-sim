"""Tool glue of ``sph_cloud_remap``.

``sim.tool('sph_cloud_remap', target_pos=..., target_valid=..., heat_capacity=...)``.

Remaps the current SPH particle cloud (positions, velocities, masses, temperatures) onto the
target samples and returns the operator's outputs: the fields on the target cloud, both weight
arrays and the unallocated totals. Environments are grouped by their support radius (``_groups.by_support``), the shared
smoothing length of the remap, as the SPH step groups them. Sources are the active particles
(valid, positive finite mass, finite position and velocity); a particle the step leaves out is no source.

``target_pos`` is ``(E, T, 3)`` or ``(T, 3)`` shared by every environment, ``target_valid`` ``(E, T)``
or ``(T,)``. ``heat_capacity`` is the total heat capacity per particle, scalar or ``(E, N)``.
``concentration`` ``(E, N, C)`` is taken from the argument, else from the SPH state when it declares
one, else one zero channel (no species). Nothing is written; to replace the cloud, write the
returned fields with ``sim.solver('sph').write``.

The remap pairs sources and targets without minimum images, so the tool raises
``NotImplementedError`` under ``Options(advance='periodic')``; use ``sph_periodic_remap`` there.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.wiring._groups import by_support

__all__ = ['entry', 'periodic_refused']


def periodic_refused(solver, name):
    """Raise ``NotImplementedError`` for remap tool ``name`` under ``Options(advance='periodic')``."""
    if solver.options.advance == 'periodic':
        raise NotImplementedError(f"{name} pairs particles and targets without minimum images; it is not available "
                                  "with Options(advance='periodic'). Remap in the periodic box with "
                                  "sph_periodic_remap")


def _species(solver, nenv, nparticle, dtype, concentration):
    if concentration is None and 'concentration' in solver.fields:
        concentration = solver.read('concentration')['concentration']
    if concentration is None:
        return np.zeros((nenv, nparticle, 1), dtype)
    concentration = np.asarray(concentration, dtype)
    return concentration[..., None] if concentration.ndim == 2 else concentration


def entry(sim, target_pos, target_valid, heat_capacity, concentration=None):
    """Remap the current cloud onto ``target_pos``; returns the mapping of ``sph_cloud_remap``."""
    solver = sim.solver('sph')
    periodic_refused(solver, 'sph_cloud_remap')
    state = solver.read('pos', 'vel', 'mass', 'valid', 'temperature', 'support')
    pos = state['pos']
    nenv, nparticle = pos.shape[:2]
    active = (state['valid'] & np.isfinite(state['mass']) & (state['mass'] > 0) & np.isfinite(pos).all(axis=-1)
              & np.isfinite(state['vel']).all(axis=-1))
    target_valid = np.broadcast_to(np.asarray(target_valid, bool), (nenv, np.shape(target_valid)[-1]))
    target_pos = np.broadcast_to(np.asarray(target_pos, pos.dtype), (*target_valid.shape, 3))
    capacity = np.broadcast_to(np.asarray(heat_capacity, pos.dtype), (nenv, nparticle))
    species = _species(solver, nenv, nparticle, pos.dtype, concentration)
    remap = partial(ops.run, 'sph_cloud_remap', device=sim._device)
    return by_support(state['support'], lambda rows, radius: remap(
        pos[rows], state['vel'][rows], state['mass'][rows], state['temperature'][rows], capacity[rows], species[rows],
        active[rows], target_pos[rows], target_valid[rows], radius))
