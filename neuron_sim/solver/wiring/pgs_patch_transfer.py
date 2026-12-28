"""pgs_patch_transfer in place of pgs_warmstart: warm start of the PGS contact solve by patch.

A patch is the set of contacts between one pair of bodies. The wrench the previous step's contacts
of a pair applied is redistributed onto this step's contacts of the same pair; pgs_rigid_step then
starts from those impulses. Positions and body pairs of the previous contacts are kept as the extra
state ``pgs_contact_pos`` (C,3) and ``pgs_contact_body`` (C,2), next to the PGS contact history. The operator
runs on the Sim's device: its NumPy reference on ``"cpu"``, its kernel on ``"simulator"`` and ``"trainium"``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _kernel_ports, _pgs

NAME = 'pgs_patch_transfer'

STATE = (
    FieldSpec('pgs_contact_pos', (_pgs.contacts, 3), 'real', 'solve', 'pgs_contact_pos'),
    FieldSpec('pgs_contact_body', (_pgs.contacts, 2), 'int', 'solve', 'pgs_contact_body'),
)


def _pairs(body_id, valid):
    """Unordered body pairs of the valid contacts of each environment, in slot order."""
    pairs = []
    for env in range(len(valid)):
        found = []
        for slot in np.flatnonzero(valid[env]):
            pair = tuple(sorted(int(body) for body in body_id[env, slot]))
            if pair not in found:
                found.append(pair)
        pairs.append(found)
    return pairs


def solve(device, pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse, new_body_id, new_valid,
          new_pos, new_frame, friction, xipos, cvel, inv_mass, inv_inertia, iterations):
    """New local impulses (E,S,3) of one patch per environment, by the operator on ``device``: the NumPy
    reference on ``"reference"`` (cpu), the kernel on ``"sim"`` and ``"trn"``; the arguments are the reference's."""
    if device == 'reference':
        return ops.reference(NAME)(pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse,
                                   new_body_id, new_valid, new_pos, new_frame, friction, xipos, cvel, inv_mass,
                                   inv_inertia, iterations)[0]
    ports = dict(pair=pair, center=center, old_body_id=old_body_id, old_valid=old_valid, old_pos=old_pos,
                 old_frame=old_frame, old_impulse=old_impulse, new_body_id=new_body_id, new_valid=new_valid,
                 new_pos=new_pos, new_frame=new_frame, friction=friction, xipos=xipos, cvel=cvel, inv_mass=inv_mass,
                 inv_inertia=inv_inertia)
    slots = new_valid.shape[1]
    return _kernel_ports.per_env(NAME, device, ports, {'impulse': ((slots, 3), cvel.dtype)},
                                 old_slots=old_valid.shape[1], new_slots=slots, nbody=cvel.shape[1],
                                 iterations=int(iterations))['impulse']


def step(state, args, *, device):
    """Warm-start hook of the PGS contact solve: the history pgs_rigid_step starts from, and the extra state."""
    data = state.data
    valid, body_id, frame = args['valid'], args['body_id'], args['frame']
    extra = {'pgs_contact_pos': np.where(valid[..., None], data.contact_pos, 0).astype(data.pgs_contact_pos.dtype),
             'pgs_contact_body': np.where(valid[..., None], body_id, 0).astype(data.pgs_contact_body.dtype)}
    history = args['history']
    if history is None:
        return None, extra
    pairs = _pairs(body_id, valid)
    seed = np.zeros(frame.shape[:-1], dtype=frame.dtype)
    for index in range(max(map(len, pairs), default=0)):
        have = np.array([index < len(found) for found in pairs])
        pair = np.array([found[index] if index < len(found) else (0, 1) for found in pairs], dtype=np.intp)
        members = valid & have[:, None] & (np.sort(body_id, axis=-1) == pair[:, None]).all(axis=-1)
        count = members.sum(axis=1)
        center = np.einsum('ec,eci->ei', members, data.contact_pos) / np.maximum(count, 1)[:, None]
        impulse = solve(
            device, pair, center.astype(frame.dtype), data.pgs_contact_body, history.valid & have[:, None],
            data.pgs_contact_pos, history.frame, history.impulse[..., :3], body_id, members, data.contact_pos,
            frame, args['friction'][..., 0], data.xipos, args['cvel'], args['inv_mass'], args['inv_inertia'],
            args['iterations'])
        seed = np.where(members[..., None], impulse, seed)
    impulse = np.zeros_like(history.impulse, shape=(*seed.shape[:-1], 6))
    impulse[..., :3] = seed
    contact = ops.reference('pgs_rigid_step', 'ContactHistory')     # the host PGS solve's record type
    return contact(np.where(valid, args['contact_id'], 0), valid.copy(), frame.copy(), impulse), extra
