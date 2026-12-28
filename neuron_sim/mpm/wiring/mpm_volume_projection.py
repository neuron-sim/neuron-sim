"""Volume projection after the MPM advance: ``Options(terms=(ops.Use('mpm_volume_projection', strength=s),))``.

The term runs after every step, that is after ``mpm_deformation_update``, on the stencil of the step
just taken (``node_index``, ``weight``, ``neighbor_valid``). It blends det(F) of each particle toward
the volume ratio interpolated from the grid, per material, and keeps the isochoric part of F.
The material of a particle is the added field ``material_id`` when the frame carries it, else 0 for
every particle. The operator runs on the Sim's device: its NumPy reference on ``'cpu'``; on ``'simulator'`` and
``'trainium'`` its kernel, built for the frame's capacities and the materials, launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _ports

__all__ = ['run']


def run(sim, deformation_gradient, volume_ratio, reference_volume, node_index, weight, particle_valid,
        neighbor_valid, strength):
    """Return ``{'deformation_gradient', 'volume_ratio'}`` after the projection, whole batch.

    Particles the operator marks invalid (disabled, nonpositive J or V0, no support) keep their F
    and their stored volume ratio.
    """
    solver = sim.solver('mpm')
    if 'material_id' in solver.fields:
        material = solver.read('material_id')['material_id']
    else:
        material = np.zeros(particle_valid.shape, np.int32)
    nmaterial = int(material[particle_valid].max(initial=0)) + 1
    nnode = solver.fields['grid_mass'][0][0]
    inputs = (deformation_gradient, reference_volume, material, node_index, weight, particle_valid, neighbor_valid)
    if sim._device == 'reference':
        result = ops.reference('mpm_volume_projection')(*inputs, nnode, nmaterial, strength=strength)
    else:
        nenv, nparticle, nneighbor = node_index.shape
        sizes = dict(nnode=nnode, nmaterial=nmaterial, nparticle=nparticle, nneighbor=nneighbor)
        result = _ports.call('mpm_volume_projection', sim._device, nenv, sizes, *inputs,
                             np.asarray(strength, reference_volume.dtype), deformation_gradient=deformation_gradient,
                             volume_ratio=volume_ratio, invalid=(particle_valid.shape, np.bool_))
    kept = result.invalid
    gradient = np.where(kept[..., None, None], deformation_gradient, result.deformation_gradient)
    ratio = np.where(kept, volume_ratio, result.volume_ratio)
    return {'deformation_gradient': gradient.astype(deformation_gradient.dtype, copy=False),
            'volume_ratio': ratio.astype(volume_ratio.dtype, copy=False)}
