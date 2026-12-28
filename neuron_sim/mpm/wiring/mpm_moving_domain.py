"""Finite particle domains on a grid that moves with a rigid frame as the whole step:
``Options(transfer=ops.Use('mpm_moving_domain', velocity=..., omega=...))``.

The grid and its frame are those of ``mpm_moving_grid`` (added state ``frame_origin`` and
``frame_quat``, constant ``velocity`` and ``omega``, see ``neuron_sim.mpm.wiring._transfers.frames``).
Each particle is the box x + H s, s in [-1, 1]^3, with H the added field ``half_axes`` (physical
half-axis columns; zero until given with ``Options(added=...)``, and a zero box has no support).
The operator averages the hat functions and their derivatives over the part of each box inside the
grid (the model's ``mpm_nneighbor`` is the slot count; it refuses a box that touches more nodes),
scatters mass and affine momentum (``affine``), samples the grid velocity and its gradient (no
force, no gravity, no boundary plane), advances the particles in the grid's axes and places them
with the frame at the end of the step, which becomes ``frame_origin`` and ``frame_quat``. Committed
as ``neuron_sim.mpm.wiring._transfers.commit`` says: the stencil, the grid fields (momentum and
velocity relative to the moving nodes, in the grid's axes), the world velocity, ``affine`` and
positions; F and H are not advanced. ``grid_position`` is not moved. The weight gradients (in the
grid's axes) and the local fields are not kept.

On ``'simulator'`` and ``'trainium'`` the operator's kernel runs (``mpm_moving_grid.launch``): it gives one slot per
grid node, of which the leading ones hold the box's nodes in the reference's order; the stencil takes the model's
``mpm_nneighbor`` slots (padded as the reference pads, or cut where only padding remains; a box with more nodes
is refused as the reference refuses it). On ``'cpu'`` the NumPy reference runs.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _transfers
from neuron_sim.mpm.wiring.mpm_moving_grid import launch

__all__ = ['CONSTANTS', 'NEIGHBORS', 'OPTIONAL', 'READS', 'WHOLE', 'run']

CONSTANTS = ('velocity', 'omega')
OPTIONAL = {}
READS = ()
WHOLE = True
NEIGHBORS = None

_FIELDS = ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
           'particle_velocity_new', 'particle_affine_new', 'particle_position')


def _slots(result, nneighbor):
    """The kernel's stencil (one slot per node) in ``nneighbor`` slots, in place."""
    width = result['node_index'].shape[-1]
    if width > nneighbor:
        if result['neighbor_valid'][..., nneighbor:].any():
            required = int(result['neighbor_valid'].sum(axis=-1).max())
            raise ValueError(f'nneighbor must accommodate at least {required} nodes')
        for name in ('node_index', 'neighbor_valid', 'weight'):
            result[name] = result[name][..., :nneighbor]
    elif width < nneighbor:
        pad = ((0, 0), (0, 0), (0, nneighbor - width))
        result['node_index'] = np.pad(result['node_index'], pad, constant_values=-1)
        result['neighbor_valid'] = np.pad(result['neighbor_valid'], pad, constant_values=False)
        result['weight'] = np.pad(result['weight'], pad)


def run(step, velocity, omega):
    """Return the frame at the end of the step."""
    frame = step.frame
    start, stop = _transfers.frames(step, velocity, omega)
    nneighbor = frame.node_index.shape[-1]
    if step.device != 'reference':
        result = launch(step, 'mpm_moving_domain', start, stop, {
            'particle_position': frame.particle_position, 'half_axes': frame.half_axes,
            'particle_mass': frame.particle_mass, 'particle_velocity': frame.particle_velocity,
            'affine': frame.affine, 'particle_valid': frame.particle_valid}, _FIELDS)
        _slots(result, nneighbor)
        return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                                 frame_origin=stop.origin, frame_quat=stop.quat)
    transfer = ops.reference('mpm_moving_domain')

    def call(row, rows):
        _, spacing, shape = _transfers.geometry(step, row)
        return transfer(frame.particle_position[rows], frame.half_axes[rows], frame.particle_mass[rows],
                        frame.particle_velocity[rows], frame.affine[rows], frame.particle_valid[rows],
                        type(start)(*(value[rows] for value in start)), type(stop)(*(value[rows] for value in stop)),
                        spacing, shape, step.dt, nneighbor=nneighbor)

    result = _transfers.per_environment(step, call, _FIELDS)
    return _transfers.commit(step, result, result['updated'], affine=result['particle_affine_new'],
                             frame_origin=stop.origin, frame_quat=stop.quat)
