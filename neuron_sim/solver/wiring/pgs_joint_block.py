"""pgs_joint_block in place of the mixed scan for the connect and weld rows of the PGS solve.

On models whose moving bodies each have one free joint the rows are written in body space (one
per-body change of coordinates of ``efc_J``). The rows of one equality form one block between its
two bodies (the world first when only one body moves), padded to the widest equality; each block is
solved toward the targets of the PGS solve, J v + timestep * aref, from zero impulse.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per body count, block count and width and sweep count and launched with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _kernel_ports, _pgs

FAMILIES = ('body_equality',)


def check(model):
    """Refuse models whose rows cannot be written in body space."""
    _pgs.free_joint_model(model, "pgs_rows='joint_block'", frictionloss=True)


def _blocks(equalities):
    """Block (K,) and slot in block (K,) of each row, and the block count and width."""
    names, block = np.unique(equalities, return_inverse=True)
    slot = np.zeros(len(equalities), dtype=np.intp)
    for number in range(len(names)):
        members = np.flatnonzero(block == number)
        slot[members] = np.arange(len(members))
    return block, slot, len(names), int(slot.max(initial=-1)) + 1


def step(state, args, *, device):
    """Row-family hook of the PGS solve: rows taken, generalized impulse (E,V), nothing to keep."""
    from neuron_sim.errors import OptionsError

    data = state.data
    rows, index, bodies, covectors, _ = _pgs.body_family(state, args, FAMILIES)
    if not rows.any():
        return rows, np.zeros_like(args['qvel']), None
    active = args['efc_active'][:, rows]
    ends, pair = _pgs.endpoints(state, covectors, active, index)
    block, slot, count, width = _blocks(_pgs.row_ids(state, rows))
    nenv = data.nenv
    body_id = np.zeros((nenv, count, 2), dtype=np.intp)
    for row in range(len(index))[::-1]:
        body_id[:, block[row]] = np.where(active[:, row, None], ends[:, row], body_id[:, block[row]])
    if np.any(active[..., None] & (ends != body_id[:, block])):
        raise OptionsError("solver Options.pgs_rows: pgs_rows='joint_block' needs the rows of one equality on one "
                           "body pair")
    jac = np.zeros((nenv, count, width, 2, 6), dtype=data.dtype)
    target = np.zeros((nenv, count, width), dtype=data.dtype)
    live = np.zeros((nenv, count, width), dtype=bool)
    jac[:, block, slot] = pair
    target[:, block, slot] = _pgs.targets(state, index)
    live[:, block, slot] = active
    if device == 'reference':
        impulse = ops.reference('pgs_joint_block')(bodies['cvel'], bodies['inv_mass'], bodies['inv_inertia'],
                                                   body_id, jac, target, live, args['iterations']).impulse
    else:
        impulse = _kernel_ports.launch(
            'pgs_joint_block', device,
            dict(nbody=bodies['cvel'].shape[1], njoint=count, width=width, iterations=int(args['iterations'])),
            dict(cvel=bodies['cvel'], inv_mass=bodies['inv_mass'], inv_inertia=bodies['inv_inertia'],
                 body_id=body_id, efc_J=jac, target=target, efc_active=live),
            {'impulse': (target.shape, target.dtype)})['impulse']
    impulse = impulse[:, block, slot]
    return rows, np.einsum('erv,er->ev', data.efc_J[:, index], impulse), None
