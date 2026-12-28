"""Pressure and traction on particle surfaces as a grid force term:
``Options(force_terms=(ops.Use('mpm_surface_traction', pressure=..., traction=...),))``.

It runs after the stress stage, before the grid solve, on this step's stencil (``node_index``,
``weight``, ``neighbor_valid``). Each particle carries an oriented reference area (added field
``reference_area``), carried to the current configuration by the frame's ``deformation_gradient`` at
the start of the step (Nanson's relation). ``pressure`` (Pa, positive inward) and the tangential part
of ``traction`` (Pa, world frame) act on that area at ``particle_position``; the force is spread with
the stencil weights and added to ``grid_force``, so the grid solve applies it over the step.
Constants: ``pressure`` (scalar or (nenv, nparticle)) and ``traction`` ((3,) or (nenv, nparticle, 3)).
The material of a particle is the frame's ``material_id`` when the frame carries it, else the constant
``material`` (a scalar or (nenv, nparticle) ints, default 0). The grid torque, the particle forces and
torques and the per-material and total loads are not kept.
"""

import numpy as np

from neuron_sim.mpm.wiring import _ports, _thermal

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('pressure', 'traction')
OPTIONAL = {'material': 0}
READS = ()


def run(step, pressure, traction, material=0):
    frame = step.frame
    position = frame.particle_position
    material = getattr(frame, 'material_id', material)
    material = np.ascontiguousarray(np.broadcast_to(np.asarray(material, np.int32), frame.particle_mass.shape))
    traction = np.ascontiguousarray(np.broadcast_to(np.asarray(traction, position.dtype), position.shape))
    nmaterial = int(material.max(initial=0)) + 1
    result = _ports.stage(
        step, 'mpm_surface_traction', (
            position, frame.reference_area, frame.deformation_gradient,
            _thermal.per_particle(pressure, frame.particle_mass), traction, material, step.active, frame.node_index,
            frame.weight, frame.neighbor_valid), (step.nnode, nmaterial),
        dict(nparticle=material.shape[1], nneighbor=frame.node_index.shape[2], nnode=step.nnode, nmaterial=nmaterial),
        grid_force=frame.grid_force)
    step.force = step.force + result.grid_force
