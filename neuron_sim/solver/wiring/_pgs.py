"""Layouts shared by the PGS solve variants: free body velocities, contact patches, body-space rows, row families."""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.support import reference as _support
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType, EqType, JointType

MIXED = (ConstraintType.EQUALITY, ConstraintType.LIMIT_JOINT, ConstraintType.LIMIT_TENDON)
LIMITS = (ConstraintType.LIMIT_JOINT, ConstraintType.LIMIT_TENDON)


def contacts(model):
    """Contact slot capacity of the PGS contact history."""
    return len(make_constraint_layout(model).contact_efc_address)


def free(state, delta, history=None):
    """``state.rigid`` arguments with the smooth increment ``delta`` (E,V) added to the body velocities.

    Also returns the COM position and rotation Jacobians (E,B,V,3) that map generalized velocities
    and impulses to and from the bodies, as the PGS contact solve does.
    """
    model, data = state.model, state.data
    args = state.rigid(model.opt.iterations, history)
    linear, angular = _support.jac(model, data, data.xipos, np.arange(model.nbody))
    args['cvel'][..., :3] += np.einsum('ebvi,ev->ebi', angular, delta)
    args['cvel'][..., 3:] += np.einsum('ebvi,ev->ebi', linear, delta)
    return args, linear, angular


def generalized(linear, angular, wrench):
    """Generalized impulse (E,V) of body impulses (E,B,6): angular, then linear at each COM."""
    return (np.einsum('ebvi,ebi->ev', angular, wrench[..., :3])
            + np.einsum('ebvi,ebi->ev', linear, wrench[..., 3:]))


def empty_history(data):
    """A contact history with no valid slot, in the declared shapes and types.

    ``ContactHistory`` is the record type of the host PGS solve (``pgs_solve``'s reference form, which runs
    the variants on every device); only the type is taken, no reference function runs.
    """
    history = ops.reference('pgs_rigid_step', 'ContactHistory')
    return history(np.zeros_like(data.pgs_contact_id), np.zeros_like(data.pgs_contact_valid),
                   np.zeros_like(data.pgs_contact_frame), np.zeros_like(data.pgs_contact_impulse))


def contact_rows(args, device='reference'):
    """Body-space contact rows (E,C,3,B,6) (normal, two tangents) and their responses M^-1 J.

    The rows come from pgs_body_response on ``device``: its NumPy reference on ``"reference"`` (cpu), its
    kernel otherwise.
    """
    from neuron_sim.solver.wiring import _kernel_ports

    valid, cvel = args['valid'], args['cvel']
    nenv, ncon = valid.shape
    nbody = cvel.shape[1]
    if device == 'reference':
        jac, _, _ = ops.reference('pgs_body_response')(args['body_id'], args['frame'], args['arm'], valid, cvel,
                                                       args['inv_mass'], args['inv_inertia'])
    elif not ncon:
        jac = np.zeros((nenv, 0, 6 * nbody), cvel.dtype)
    else:
        ports = dict(body_id=args['body_id'], frame=args['frame'], arm=args['arm'], active=valid, cvel=cvel,
                     inv_mass=args['inv_mass'], inv_inertia=args['inv_inertia'])
        jac = _kernel_ports.per_env('pgs_body_response', device, ports,
                                    {'efc_J': ((3 * ncon, 6 * nbody), cvel.dtype)}, ncon=ncon, nbody=nbody)['efc_J']
    jac = jac.reshape(*valid.shape, 3, *cvel.shape[1:])
    response = np.empty_like(jac)
    response[..., :3] = np.einsum('ebij,ecrbj->ecrbi', args['inv_inertia'], jac[..., :3])
    response[..., 3:] = args['inv_mass'][:, None, None, :, None] * jac[..., 3:]
    return jac, response


def patches(state, valid):
    """Patch index and row in patch (both E,C; -1 when invalid): contacts of one geom pair, slot order."""
    geom = state.data.contact_geom
    patch = np.full(valid.shape, -1, dtype=np.intp)
    row = np.full(valid.shape, -1, dtype=np.intp)
    for env in range(valid.shape[0]):
        keys, counts = {}, []
        for slot in np.flatnonzero(valid[env]):
            index = keys.setdefault(tuple(geom[env, slot]), len(keys))
            if index == len(counts):
                counts.append(0)
            patch[env, slot], row[env, slot] = index, counts[index]
            counts[index] += 1
    return patch, row


def pack(values, patch, row):
    """Values per contact slot (E,C,...) laid out per patch and row (E,P,R,...)."""
    shape = (patch.shape[0], max(patch.max(initial=-1) + 1, 1), max(row.max(initial=-1) + 1, 1))
    packed = np.zeros((*shape, *values.shape[2:]), dtype=values.dtype)
    env, slot = np.nonzero(patch >= 0)
    packed[env, patch[env, slot], row[env, slot]] = values[env, slot]
    return packed


def unpack(packed, patch, row):
    """Inverse of :func:`pack`: zero for slots outside every patch."""
    values = np.zeros((*patch.shape, *packed.shape[3:]), dtype=packed.dtype)
    env, slot = np.nonzero(patch >= 0)
    values[env, slot] = packed[env, patch[env, slot], row[env, slot]]
    return values


def free_joint_model(model, name, *, pyramidal=False, frictionloss=False):
    """Refuse models whose rows cannot be written in body space for the variant ``name``.

    Every moving body has exactly one free joint, so the body velocities and the generalized
    velocities are the same coordinates. Friction-loss rows (box bounds) have no form in the
    whole-solve variants; ``frictionloss`` admits them (a row-family variant leaves them to the
    mixed scan). ``pyramidal`` also refuses elliptic contact cones (scalar rows only).
    """
    from neuron_sim.errors import OptionsError

    moving = np.flatnonzero(np.asarray(model.body_treeid) >= 0)
    joints = np.asarray(model.body_jntadr)[moving]
    bad = [int(body) for body, joint, count in zip(moving, joints, np.asarray(model.body_jntnum)[moving], strict=True)
           if count != 1 or model.jnt_type[joint] != JointType.FREE]
    if bad:
        raise OptionsError(f'solver Options.{name.partition("=")[0]}: {name} needs a model whose moving bodies each '
                           'have exactly one free '
                           f'joint; bodies {bad} do not')
    kinds = make_constraint_layout(model).efc_type
    if not frictionloss and np.isin(kinds, (ConstraintType.FRICTION_DOF, ConstraintType.FRICTION_TENDON)).any():
        raise OptionsError(f'solver Options.{name.partition("=")[0]}: {name} has no friction-loss rows; the model '
                           'sets frictionloss')
    if pyramidal and np.any(kinds == ConstraintType.CONTACT_ELLIPTIC):
        raise OptionsError(f'solver Options.{name.partition("=")[0]}: {name} solves scalar rows; use cone="pyramidal"')


def body_rows(state, linear, angular, rows):
    """Body-space covectors (E,R,B,6) of the generalized rows ``efc_J[:, rows]``.

    On a model checked by :func:`free_joint_model` each moving body's six velocities are an invertible
    map T of its six joint velocities, so a row J becomes T^-T J on that body.
    """
    model, data = state.model, state.data
    jac = data.efc_J[:, rows]
    covectors = np.zeros((*jac.shape[:2], model.nbody, 6), dtype=jac.dtype)
    for body in np.flatnonzero(np.asarray(model.body_treeid) >= 0):
        dofs = slice(model.body_dofadr[body], model.body_dofadr[body] + 6)
        transpose = np.concatenate((angular[:, body, dofs], linear[:, body, dofs]), axis=-1)
        covectors[:, :, body] = np.linalg.solve(transpose, jac[..., dofs].swapaxes(1, 2)).swapaxes(1, 2)
    return covectors


def endpoints(state, covectors, active, rows):
    """Two body endpoints (E,R,2) and their covectors (E,R,2,6) of active body-space rows.

    A row on one moving body takes the world body as its first endpoint. A row on more than two
    bodies cannot be written as a two-body row and is refused.
    """
    model, data = state.model, state.data
    touched = np.zeros((*active.shape, model.nbody), dtype=bool)
    for body in np.flatnonzero(np.asarray(model.body_treeid) >= 0):
        dofs = slice(model.body_dofadr[body], model.body_dofadr[body] + 6)
        touched[..., body] = np.any(data.efc_J[:, rows, dofs] != 0, axis=-1)
    touched &= active[..., None]
    if np.any(touched.sum(axis=-1) > 2):
        env, row = np.argwhere(touched.sum(axis=-1) > 2)[0]
        raise ValueError(f'row {rows[row]} of environment {env} acts on more than two bodies')
    order = np.argsort(~touched, axis=-1, kind='stable')[..., :2]
    single = touched.sum(axis=-1) == 1
    body_id = np.where(single[..., None], np.stack((np.zeros_like(order[..., 0]), order[..., 0]), axis=-1), order)
    body_id = np.where(active[..., None], body_id, 0)
    pair = np.take_along_axis(covectors, body_id[..., None], axis=2)
    return body_id, np.where(active[..., None, None], pair, 0)


def targets(state, rows):
    """Row velocity targets of the PGS solve, J v + dt aref (E,R), for generalized rows."""
    data = state.data
    jac = data.efc_J[:, rows]
    return np.einsum('erv,ev->er', jac, data.qvel) + state.dt * data.efc_aref[:, rows]


FAMILIES = ('joint_equality', 'tendon_equality', 'body_equality', 'other_equality', 'joint_limit', 'tendon_limit',
            'frictionloss')
FRICTION = (ConstraintType.FRICTION_DOF, ConstraintType.FRICTION_TENDON)


def family_rows(state, families):
    """Mask (R,) of the mixed rows (``state.mixed_rows``) in the named row families.

    Equalities split by kind: joint and tendon equalities, connect and weld (``body_equality``) and
    the others; limits into joint and tendon limits; DOF and tendon friction loss together.
    """
    layout = make_constraint_layout(state.model)
    kinds, ids = layout.efc_type[state.mixed_rows], layout.efc_id[state.mixed_rows]
    equality = kinds == ConstraintType.EQUALITY
    eq_type = np.asarray(state.model.eq_type)
    kind = eq_type[np.where(equality, ids, 0)] if len(eq_type) else np.full(kinds.shape, -1)
    known = (EqType.JOINT, EqType.TENDON, EqType.CONNECT, EqType.WELD)
    table = {
        'joint_equality': equality & (kind == EqType.JOINT),
        'tendon_equality': equality & (kind == EqType.TENDON),
        'body_equality': equality & np.isin(kind, (EqType.CONNECT, EqType.WELD)),
        'other_equality': equality & ~np.isin(kind, known),
        'joint_limit': kinds == ConstraintType.LIMIT_JOINT,
        'tendon_limit': kinds == ConstraintType.LIMIT_TENDON,
        'frictionloss': np.isin(kinds, FRICTION),
    }
    mask = np.zeros(kinds.shape, dtype=bool)
    for name in families:
        mask |= table[name]
    return mask


def row_ids(state, rows):
    """Object ids (equality, joint or tendon id) of the mixed rows selected by the mask ``rows``."""
    return make_constraint_layout(state.model).efc_id[state.mixed_rows][rows]


def seed(args):
    """Previous impulse (E,R) of each mixed row and whether one was kept (same slot, same key).

    The impulse is scaled by the ratio of the new and the old timestep, as the mixed scan does.
    """
    active = args['efc_active']
    history = args['history']
    impulse = np.zeros(active.shape, dtype=args['qvel'].dtype)
    if history is None or history.valid.shape[1] != active.shape[1]:
        return impulse, np.zeros_like(active)
    same = (history.valid & active & (history.efc_type == args['efc_type']) & (history.efc_id == args['efc_id'])
            & (history.direction == args['direction']))
    ratio = np.divide(args['timestep'], history.timestep, out=np.zeros_like(args['timestep']),
                      where=history.timestep > 0)
    return np.where(same, history.impulse * ratio[:, None], 0).astype(impulse.dtype), same


def delta(state, args):
    """The smooth velocity increment (E,V) that the mixed arguments carry in their free velocity."""
    return args['qvel'] - state.data.qvel


def body_response(args, covectors):
    """Responses M^-1 J (E,R,B,6) of body-space rows (E,R,B,6) under the body masses of ``state.rigid``."""
    response = np.empty_like(covectors)
    response[..., :3] = np.einsum('ebij,erbj->erbi', args['inv_inertia'], covectors[..., :3])
    response[..., 3:] = args['inv_mass'][:, None, :, None] * covectors[..., 3:]
    return response


def scatter(values, rows):
    """Values (E,K) of the mixed rows selected by ``rows`` laid out over all mixed rows (E,R), zero elsewhere."""
    full = np.zeros((values.shape[0], len(rows)), dtype=values.dtype)
    full[:, rows] = values
    return full


def body_family(state, args, families):
    """Body-space form of the mixed rows of ``families`` on a model checked by :func:`free_joint_model`.

    Returns the mask (R,) of those rows, their assembled row indices (K,), the free body arguments of
    ``state.rigid`` (smooth increment included), their covectors (E,K,B,6) and responses (E,K,B,6).
    """
    rows = family_rows(state, families)
    index = state.mixed_rows[rows]
    bodies, linear, angular = free(state, delta(state, args))
    covectors = body_rows(state, linear, angular, index)
    return rows, index, bodies, covectors, body_response(bodies, covectors)
