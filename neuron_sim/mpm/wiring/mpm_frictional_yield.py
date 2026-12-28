"""Cohesionless Drucker-Prager sand as the MPM stress model:
``Options(stress=ops.Use('mpm_frictional_yield', shear_modulus=..., friction=...))``.

It takes the place of ``mpm_stress_scatter``. The operator projects a trial Cauchy stress (tensile
positive) onto the friction cone with a tension cutoff. The trial of a step is the corrected stress of
the last step (added field ``trial_stress``) plus the elastic increment of the step: the change of the
StVK Cauchy stress tau / J that ``mpm_stress_scatter`` gives for the frame's ``deformation_gradient``,
``lame_lambda`` and ``shear_modulus`` at the start of this step against the last one (added field
``elastic_stress``), J being ``volume_ratio``. After the return ``trial_stress`` holds the corrected
stress and ``elastic_stress`` this step's elastic stress. The material of a particle is the added
field ``material_id``; the volume is V0 J. Constants: material tables ``shear_modulus`` (Pa, the return's
G; give the frame's ``shear_modulus`` of that material) and ``friction`` (cone slope), (material,);
optional ``material_valid`` ((material,) bool, default every material). Written: ``grid_force``,
``slot_force``, ``stress``, ``material_valid`` (the operator's valid particles), ``plastic_shear``,
``trial_stress`` and ``elastic_stress``; ``piola`` and ``tau`` stay zero. The per-material grid
force, trial pressure and shear and the plastic increment are not kept.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('shear_modulus', 'friction')
OPTIONAL = {'material_valid': None}
READS = ()


def run(step, shear_modulus, friction, material_valid=None):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    friction = np.asarray(friction, frame.particle_mass.dtype)
    if material_valid is None:
        material_valid = np.ones(friction.shape, bool)
    scatter = (frame.deformation_gradient, frame.reference_volume, frame.lame_lambda, frame.shear_modulus,
               frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid)
    if step.device == 'reference':
        _, kirchhoff, _, _, _ = ops.reference('mpm_stress_scatter')(*scatter, step.nnode)
    else:
        # the kernel entry takes the MPM exchange layout of the batch in place of the node count
        layout = Layout(step.layout.nenv, step.layout.nparticle, step.layout.grid_shape, step.layout.nneighbor,
                        frame.deformation_gradient.dtype)
        _, kirchhoff, _, _, _ = ops.run('mpm_stress_scatter', layout, *scatter, device=step.device)
    ratio = frame.volume_ratio[..., None, None]
    elastic = np.divide(kirchhoff, ratio, out=np.zeros_like(kirchhoff), where=ratio != 0)
    trial = frame.trial_stress + (elastic - frame.elastic_stress)
    tables = (np.asarray(shear_modulus, friction.dtype), friction, np.asarray(material_valid, bool))
    if step.device != 'reference':
        # the material tables are shared by every environment: give them the environment axis
        tables = tuple(np.broadcast_to(table, (len(trial), *table.shape)) for table in tables)
    nmaterial = friction.shape[-1]
    result = _ports.stage(
        step, 'mpm_frictional_yield', (
            trial, frame.plastic_shear, frame.reference_volume * frame.volume_ratio, frame.material_id, *tables,
            frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid), (step.nnode,),
        dict(nparticle=trial.shape[1], nmaterial=nmaterial, nnode=step.nnode, nslot=frame.node_index.shape[2]),
        stress=frame.stress, plastic_shear=frame.plastic_shear, slot_force=frame.slot_force,
        grid_force=frame.grid_force, valid=frame.material_valid)
    step.set(stress=result.stress, plastic_shear=result.plastic_shear, trial_stress=result.stress,
             elastic_stress=elastic)
    return frame.piola, frame.tau, result.slot_force, result.grid_force, result.valid
