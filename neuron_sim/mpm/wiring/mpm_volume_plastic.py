"""Volumetric perfect plasticity as a grid force term.

``Options(force_terms=(ops.Use('mpm_volume_plastic', compression_limit=c, expansion_limit=e),))``

It runs after the stress stage, before the grid solve. It projects J / Jp on
``[compression_limit, expansion_limit]`` with the frame's J (``volume_ratio`` at the start of the
step, the J the stress stage uses), ``plastic_ratio`` (Jp), ``reference_volume`` and
``bulk_modulus``. Its pressure force is added to ``grid_force`` and ``slot_force``, its pressure to
``pressure``, and the updated ``plastic_ratio`` is kept for the next step. The limits are scalars
or one value per particle, (nenv, nparticle).
"""

from neuron_sim.mpm.wiring import _ports

__all__ = ['CONSTANTS', 'OPTIONAL', 'READS', 'run']

CONSTANTS = ('compression_limit', 'expansion_limit')
OPTIONAL = {}
READS = ()


def run(step, compression_limit, expansion_limit):
    frame = step.frame
    result = _ports.stage(
        step, 'mpm_volume_plastic', (
            frame.volume_ratio, frame.plastic_ratio, frame.reference_volume, frame.bulk_modulus, compression_limit,
            expansion_limit, frame.node_index, frame.weight_gradient, step.active, frame.neighbor_valid), (step.nnode,),
        grid_force=frame.grid_force, plastic=frame.plastic_ratio, slot_force=frame.slot_force, pressure=frame.pressure)
    step.force = step.force + result.grid_force
    step.set(plastic_ratio=result.plastic)
    step.add(slot_force=result.slot_force, pressure=result.pressure)
