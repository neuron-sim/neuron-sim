"""Frictional momentum exchange between material phases as the grid solve:
``Options(grid_solve=ops.Use('mpm_phase_exchange', nphase=..., friction=...))``.

It runs after ``mpm_grid_update`` and gives the advance one grid velocity field per phase
(``Step.phases``). The phase of a particle is the added field ``material_id``, 0 to ``nphase - 1``
(another phase on the grid is refused by the operator). Each phase is transferred to the grid
separately and gets its free velocity, with the node's force shared by mass and gravity
(:mod:`neuron_sim.mpm.wiring._phases`); its spatial mass gradient comes from this step's
``weight_gradient``. The operator then exchanges momentum between every pair of phases that meet and
approach along their mass-gradient normal, inelastically with Coulomb ``friction``, and returns the
corrected velocity of each phase. The boundary then acts on each phase's field, each particle
gathers from its own phase's field and its deformation gradient follows that field.
``grid_velocity`` is the mass-weighted mean of the phase fields (``free_velocity`` the single field
before the exchange), ``impulse`` and ``reaction`` the sums of the boundary on all phases.
Constants: ``nphase`` (int) and ``friction`` (nonnegative, scalar or (nenv, nnode)). The operator's
impulses, corrected momenta and PIC velocity are not kept.
"""

import numpy as np

from neuron_sim.mpm.wiring import _phases, _ports
from neuron_sim.mpm.wiring.advance import Phases

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('nphase', 'friction')
OPTIONAL = {}
READS = ()


def run(step, nphase, friction):
    frame = step.frame
    nphase, material = int(nphase), frame.material_id
    mass, momentum = _phases.deposit(step, material, nphase)
    free = _phases.solve(step, mass, momentum)
    sizes = dict(nnode=step.nnode, nphase=nphase, nparticle=frame.node_index.shape[1],
                 nneighbor=frame.node_index.shape[2])
    _, _, velocity, _ = _ports.stage(
        step, 'mpm_phase_exchange', (
            mass, mass[..., None] * free, _phases.mass_gradient(step, material, nphase),
            np.asarray(friction, mass.dtype), material, frame.node_index, frame.weight, step.active,
            frame.neighbor_valid), sizes=sizes, velocity=free)
    step.phases = Phases(material, mass, velocity)
