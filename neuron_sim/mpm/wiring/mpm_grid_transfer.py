"""The last MPM step's grid on a 2:1 finer or coarser level:
``sim.query('mpm_grid_transfer', to_fine=...)``.

The attached grid (``grid_position``: origin at node (0, 0, 0), spacing to its axis neighbours) is
one level; ``to_fine=True`` moves its nodes to the level with half the spacing (``2 n - 1`` nodes
per axis), ``to_fine=False`` to the level with twice the spacing (``(n - 1) // 2 + 1`` nodes per
axis), both starting at the same origin; ``target_shape`` gives other node counts. The operator
moves the mass and momentum of the selected source nodes with positive mass to a fresh target
level conservatively, gives what stays on the source level, and samples the target's velocity at
the particles. The grid moved is the step's grid after the grid solve and the boundary planes
(mass ``grid_mass``, momentum ``grid_mass * grid_velocity``), or with ``final=False`` the
particle-to-grid deposit (``grid_momentum``). The particles are the frame's (positions at the end
of the step), or ``position`` when given ((nenv, nparticle, 3)). ``source_valid`` and
``target_valid`` (boolean, (nenv, [region,] node)) select nodes on each level; every node when
omitted. The operator runs on the Sim's device, once per environment: its NumPy reference on ``'cpu'``, its
kernel on ``'simulator'`` and ``'trainium'``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal

__all__ = ['run']


def run(sim, grid_position, grid_mass, grid_momentum, grid_velocity, particle_position, particle_valid, to_fine,
        target_shape=None, source_valid=None, target_valid=None, final=True, position=None):
    """Return the operator's ``GridTransfer`` for the attached grid of every environment."""
    nenv, dtype = len(grid_mass), grid_mass.dtype
    _, shape = _thermal.grid(sim, dtype)
    if target_shape is None:
        target_shape = 2 * shape - 1 if to_fine else (shape - 1) // 2 + 1
    target_shape = np.asarray(target_shape, np.int64)
    momentum = grid_mass[..., None] * grid_velocity if final else grid_momentum
    if source_valid is None:
        source_valid = np.ones(grid_mass.shape, bool)
    if target_valid is None:
        target_valid = np.ones((nenv, int(np.prod(target_shape))), bool)
    if position is None:
        position = particle_position
    transfer = partial(ops.run, 'mpm_grid_transfer', device=sim._device)
    results = []
    for row in range(nenv):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(grid_position, shape, row)
        results.append(transfer(
            grid_mass[rows], np.ascontiguousarray(momentum[rows]), source_valid[rows], target_valid[rows], shape,
            target_shape, np.asarray(position, dtype)[rows], particle_valid[rows], origin,
            spacing / 2 if to_fine else spacing, to_fine=bool(to_fine)))
    return type(results[0])(*(np.concatenate(field) for field in zip(*results, strict=True)))
