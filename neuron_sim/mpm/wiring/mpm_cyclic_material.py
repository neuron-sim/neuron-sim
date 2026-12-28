"""Directional fatigue material as the MPM stress model:
``Options(stress=ops.Use('mpm_cyclic_material', reference_direction=..., modulus=..., rate=...))``.

It takes the place of ``mpm_stress_scatter``. The directional Green strain of the frame's
``deformation_gradient`` at the start of the step along ``reference_direction`` is one sample per
step; closed strain cycles (counted at reversals) degrade the stiffness. The reversal history is
carried in the added fields ``cyclic_previous``, ``cyclic_direction`` (int32 in the frame, int8 in
the operator), ``cyclic_reversal``, ``cyclic_last_amplitude``, ``cyclic_sum_squared`` and
``cyclic_damage``, the members of the operator's ``CyclicHistory``. Constants:
``reference_direction`` ((3,) or (nenv, nparticle, 3)), ``modulus`` (Pa) and ``rate``, scalars or
(nenv, nparticle); optional ``residual`` (stiffness fraction left at full damage, default 0). The
volume is ``reference_volume``. Written: ``piola``, ``tau``, ``slot_force``, ``grid_force``,
``material_valid`` (the operator's valid particles) and the history fields. The sample, turning
flags, amplitude and stiffness are not kept.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.material.mpm_cyclic_material.reference import CyclicHistory

__all__ = ['CONSTANTS', 'FIELDS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('reference_direction', 'modulus', 'rate')
OPTIONAL = {'residual': 0}
READS = ()
FIELDS = tuple(f'cyclic_{name}' for name in CyclicHistory._fields)


def run(step, reference_direction, modulus, rate, residual=0):
    """Return ``(piola, tau, slot_force, grid_force, material_valid)`` of the stress stage."""
    frame = step.frame
    history = CyclicHistory(*(getattr(frame, name) for name in FIELDS))
    history = history._replace(direction=history.direction.astype(np.int8))
    result = ops.run(
        'mpm_cyclic_material', frame.deformation_gradient, reference_direction, frame.reference_volume, modulus, rate,
        frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid, step.nnode, history,
        residual=residual, device=step.device)
    updated = result.history._replace(direction=result.history.direction.astype(frame.cyclic_direction.dtype))
    step.set(**dict(zip(FIELDS, updated, strict=True)))
    return result.piola, result.tau, result.slot_force, result.grid_force, result.valid
