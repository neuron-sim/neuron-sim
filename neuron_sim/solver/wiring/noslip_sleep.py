"""noslip_sleep in place of noslip_step: NoSlip correction that leaves sleeping islands at rest unless they slip.

With ``Options(noslip_iterations=n, noslip="sleep", sleep=Sleep(..., bodies=...))`` on a model whose
moving bodies each have exactly one free joint, the bodies of the correction are the model's moving
bodies in DOF order (six generalized velocities each) and one fixed body standing for the world and the
static bodies. ``Sleep(bodies=...)`` names the model body of each sleep body: those bodies take the
sleep advance's island labels, sleeping bits and quiet times (the last frame's); the other model
bodies are awake and unlinked. Each contact with tangent rows (condim 3 or more) gets its two
generalized tangent rows, the response M^-1 J^T, the normal impulse and first sliding coefficient of the
solve, and its tangential impulses as the seed (the solved velocity, v + dt qacc, already holds them).
A contact whose slip exceeds the sleep ``linear_threshold`` wakes the islands it touches; the
correction moves only awake bodies, and its impulse change on them is added to the solve's constraint
force. The correction keeps its sleep result in its own state: ``noslip_sleep_wake`` (the woken sleep
bodies) and ``noslip_sleep_quiet`` (the quiet time of each mapped sleep body, zero for the excited
ones). The sleep advance later in the same step reads them (``prepare``): it adds the wake requests
and takes the quiet times of the mapped bodies before it decides and commits. Each sleep field so has
one writer, the sleep advance.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _noslip, _pgs

NAME = 'noslip="sleep" (noslip_sleep)'
READS = (*_noslip.READS, 'sleep_body_island', 'sleep_sleeping', 'sleep_quiet_time', 'sleep_fixed')
"""Simulation fields and sleep advance fields the correction reads."""
WRITES = ()
"""Sleep advance fields the correction changes: none; its result is its own state (``fields``)."""


def fields(count):
    """The correction's own state for ``count`` sleep bodies: woken bodies and quiet times."""
    return (FieldSpec('noslip_sleep_wake', (count,), 'bool', 'solve', 'noslip_sleep_wake'),
            FieldSpec('noslip_sleep_quiet', (count,), 'real', 'solve', 'noslip_sleep_quiet'))


SLEEP_READS = ('noslip_sleep_wake', 'noslip_sleep_quiet')
"""Fields of the correction that the sleep advance reads."""


def prepare(batch, *, mapped):
    """Prepare hook of the sleep advance: the correction's wake requests and quiet times of this step.

    ``mapped`` is the (nbody,) mask of the sleep bodies that name a model body. Returns the sleep
    inputs to replace before the sleep step runs.
    """
    return dict(wake_request=batch.wake_request | (batch.noslip_sleep_wake & mapped),
                quiet_time=np.where(mapped, batch.noslip_sleep_quiet, batch.quiet_time))


def check(model, bodies):
    """Refuse other models; return the column of each model body and of each sleep body (-1: none).

    Column k < K is the k-th moving body in DOF order; column K is the fixed body.
    """
    from neuron_sim.errors import OptionsError

    _pgs.free_joint_model(model, NAME)
    moving = np.flatnonzero(np.asarray(model.body_treeid) >= 0)
    order = np.argsort(np.asarray(model.body_dofadr)[moving], kind='stable')
    moving = moving[order]
    count = len(moving)
    if not count or model.nv != 6 * count or not np.array_equal(np.asarray(model.body_dofadr)[moving],
                                                               6 * np.arange(count)):
        raise OptionsError(f'solver Options.noslip: {NAME} needs the free joints of the moving bodies in body order')
    column = np.full(model.nbody, count, np.intp)
    column[moving] = np.arange(count)
    if np.any(bodies >= model.nbody):
        raise OptionsError(f'solver Options.noslip: {NAME}: sleep bodies name model bodies beyond {model.nbody - 1}')
    mapped = bodies >= 0
    if np.any(column[bodies[mapped]] == count):
        raise OptionsError(f'solver Options.noslip: {NAME}: sleep bodies name model bodies without a free joint')
    return column, np.where(mapped, column[np.maximum(bodies, 0)], -1)


def step(model, data, *, device, column, slot, slip_threshold):
    """Correction hook of the NoSlip schedule: the solve's fields and the correction's own sleep result.

    The correction runs on ``device`` (the Sim's: its NumPy reference on ``"cpu"``, its kernel on
    ``"simulator"``).
    """
    state, args, linear, angular, load, valid = _noslip.solved(model, data)
    nenv, ncon = valid.shape
    count = model.nv // 6
    jacobian = _noslip.rows(args, linear, angular, args['frame'][..., 1:3, :])
    jacobian = np.where(valid[..., None, None], jacobian, 0)
    response = solve_m.solve(state.model, data.qLD, data.qLDiagInv, jacobian.reshape(nenv, 2 * ncon, -1))
    response = response.reshape(jacobian.shape).swapaxes(-1, -2)
    mapped = slot >= 0
    columns = slot[mapped]
    labels = np.full((nenv, count + 1), -1, data.sleep_body_island.dtype)
    labels[:, columns] = data.sleep_body_island[:, mapped]
    asleep = np.zeros((nenv, count + 1), bool)
    asleep[:, columns] = data.sleep_sleeping[:, mapped] & ~data.sleep_fixed[:, mapped]
    quiet = np.zeros((nenv, count + 1), data.sleep_quiet_time.dtype)
    quiet[:, columns] = data.sleep_quiet_time[:, mapped]
    dynamic = np.arange(count + 1) < count
    velocity = np.pad(_noslip.velocity(state, data).reshape(nenv, count, 6), ((0, 0), (0, 1), (0, 0)))
    body = np.where(valid[..., None], column[np.maximum(args['body_id'], 0)], count)
    seed = np.where(valid[..., None], load[..., 1:3], 0)
    result = ops.run(
        'noslip_sleep', labels, np.broadcast_to(dynamic, (nenv, count + 1)).copy(), asleep, quiet, velocity, body, valid,
        np.where(valid, load[..., 0], 0), np.where(valid, data.contact_friction[..., 0], 0),
        np.pad(jacobian, ((0, 0), (0, 0), (0, 0), (0, 6))), np.pad(response, ((0, 0), (0, 0), (0, 6), (0, 0))),
        seed, np.zeros_like(seed), int(model.opt.noslip_iterations), slip_threshold, device=device)
    change = result.tangent_impulse - seed
    moved = np.repeat(result.active[:, :count], 6, axis=1)
    updates = _noslip.commit(state, data, np.where(moved, np.einsum('eckv,eck->ev', jacobian, change), 0), change)
    take = np.where(mapped, slot, count)
    updates['noslip_sleep_wake'] = result.wake[:, take] & mapped
    updates['noslip_sleep_quiet'] = np.where(mapped, result.quiet_time[:, take], data.sleep_quiet_time)
    return updates
