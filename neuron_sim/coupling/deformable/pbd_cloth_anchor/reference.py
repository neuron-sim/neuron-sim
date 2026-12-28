"""Batched Jacobi XPBD attachment to deforming material triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.pbd_cloth_anchor.static import BINDING as BINDING
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class AnchorHistory(NamedTuple):
    timestep: np.floating
    constraint_id: np.ndarray
    particle: np.ndarray
    face_id: np.ndarray
    face_nodes: np.ndarray
    weights: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class AnchorStep(NamedTuple):
    predicted_position: np.ndarray
    predicted_cloth_position: np.ndarray
    position: np.ndarray
    cloth_position: np.ndarray
    velocity: np.ndarray
    cloth_velocity: np.ndarray
    reaction: np.ndarray
    cloth_reaction: np.ndarray
    anchor: np.ndarray
    response: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray
    delta_multiplier: np.ndarray
    multiplier: np.ndarray
    history: AnchorHistory


def _slots(ids, mask):
    slots = {(int(row), int(ids[row, col])): col for row, col in zip(*np.nonzero(mask), strict=True)}
    if len(slots) != mask.sum():
        raise ValueError('duplicate active constraint ID')
    return slots


def _inherit(old, new, claimed, initial):
    shape = old.valid.shape
    if (len(shape) != 2 or shape[0] != len(new.valid) or old.valid.dtype != np.bool_
            or np.ndim(old.timestep) or not np.isfinite(old.timestep) or old.timestep <= 0):
        raise ValueError('incompatible history')
    for field, current in zip(old[1:], new[1:], strict=True):
        if field.shape != shape + current.shape[2:] or field.dtype != current.dtype:
            raise ValueError('incompatible history layout')
    if (not np.isfinite(old.multiplier[old.valid]).all() or not np.isfinite(old.compliance[old.valid]).all()
            or np.any(old.compliance[old.valid] < 0)):
        raise ValueError('invalid history values')
    previous = _slots(old.constraint_id, old.valid)
    ratio = new.timestep / old.timestep
    for row, col in zip(*np.nonzero(new.valid), strict=True):
        target = row, col
        slot = previous.get((row, int(new.constraint_id[target])))
        if slot is None:
            continue
        source = row, slot
        if (old.particle[source] != new.particle[target] or old.face_id[source] != new.face_id[target]
                or not np.array_equal(old.face_nodes[source], new.face_nodes[target])
                or not np.array_equal(old.weights[source], new.weights[target])):
            continue
        before, after = old.compliance[source], new.compliance[target]
        if (before == 0) != (after == 0):
            continue
        claimed[target] = slot
        scale = ratio * ratio * 0.5
        if after > 0:
            scale *= before / after
        initial[target] = old.multiplier[source] * scale


def _regular(vertices):
    first = vertices[:, 1] - vertices[:, 0]
    second = vertices[:, 2] - vertices[:, 0]
    area = np.hypot.reduce(np.cross(first, second), axis=1)
    return area > np.finfo(vertices.dtype).eps * np.hypot.reduce(first, axis=1) * np.hypot.reduce(second, axis=1)


def pbd_cloth_anchor(timestep, position, velocity, acceleration, inv_mass, valid,
                     cloth_position, cloth_velocity, cloth_acceleration, cloth_inv_mass, cloth_valid,
                     particle, face_nodes, weights, compliance, constraint_valid, constraint_id,
                     face_id, iterations, history=None) -> AnchorStep:
    """Advance both sides from (E,N,3) states, with acceleration rather than force.

    Link mask is (E,C); indices, IDs and parameters may omit E. Ordered
    face_nodes and material weights end in 3. Node numbers must be stable.
    Pass only the previous snapshot to warm start. A degenerate prediction
    disables the link for this step; once accepted the affine point remains
    defined even through collapse, but a collapsed exit cannot seed history.
    Each round scales a link's multiplier change by the reciprocal of the
    largest number of solved links, whatever their gap, at its particle or any
    of its face nodes (a link counts once at its particle and once at each face
    node), then updates the multiplier and moves both sides by that same
    change: a plain sum over-shoots by up to a node's link count, a divergent
    iteration on a mesh, while one scale per link keeps multiplier, motion and
    reaction consistent, so compliance keeps its meaning. The warm start seeds
    each claimed link with half its force-preserving multiplier times the
    link's round fraction, all links at once (a full seed diverges on stiff
    meshes, see pbd_frame_history).
    Reaction is the support force opposing fixed-node load. response is the
    unsoftened inverse effective mass; delta_multiplier is (E,round,C,3).
    """
    dtype = position.dtype
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected positive finite scalar timestep')
    step = step[()]
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if cloth_position.dtype != dtype or len(cloth_position) != len(position):
        raise ValueError('expected matching precision and environment count')

    def predict(start, speed, accel, mass_inv, mask):
        if mask.dtype != np.bool_ or mask.shape != mass_inv.shape or not np.isfinite(mass_inv[mask]).all():
            raise ValueError('expected finite inverse masses')
        return pbd_predict(step, start, speed, np.where(mass_inv > 0, 1, mass_inv), accel, (0, 0, 0), mask)

    free = predict(position, velocity, acceleration, inv_mass, valid)
    fabric = predict(cloth_position, cloth_velocity, cloth_acceleration, cloth_inv_mass, cloth_valid)
    projected = free.predicted_position.copy()
    cloth = fabric.predicted_position.copy()
    shape = constraint_valid.shape
    if len(shape) != 2 or shape[0] != len(position) or constraint_valid.dtype != np.bool_:
        raise ValueError('expected (E,C) boolean constraint mask')

    def links(value, vector=False, integer=False):
        layout = shape + ((3,) if vector else ())
        wrong_dtype = value.dtype.kind not in 'iu' if integer else value.dtype != dtype
        if value.shape not in (layout, layout[1:]) or wrong_dtype:
            raise ValueError('invalid link layout or dtype')
        return np.broadcast_to(value, layout)

    particle = links(particle, integer=True)
    face_nodes = links(face_nodes, vector=True, integer=True)
    face_id = links(face_id, integer=True)
    constraint_id = links(constraint_id, integer=True)
    weights = links(weights, vector=True)
    compliance = links(compliance)
    _slots(constraint_id, constraint_valid)
    env, link = np.nonzero(constraint_valid)
    nodes, corners = particle[env, link], face_nodes[env, link]
    for indices, size in ((nodes, position.shape[1]), (corners, cloth.shape[1])):
        if np.any(indices < 0) or np.any(indices >= size):
            raise ValueError('active node index out of range')
    eligible = valid[env, nodes] & cloth_valid[env[:, None], corners].all(axis=1)
    eligible &= _regular(cloth[env[:, None], corners])
    env, link = env[eligible], link[eligible]
    nodes, corners = nodes[eligible], corners[eligible]
    point = env, nodes
    triangle = env[:, None], corners
    bary = weights[env, link]
    soft = compliance[env, link]
    if (not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(axis=1) - 1) > 3 * np.finfo(dtype).eps)
            or not np.all(np.isfinite(soft) & (soft >= 0))):
        raise ValueError('expected barycentric weights and nonnegative finite compliance')
    response = np.zeros(shape, dtype=dtype)
    mass = inv_mass[point] + (cloth_inv_mass[triangle] * bary * bary).sum(axis=1)
    response[env, link] = mass
    solved = (response > 0) & (iterations > 0)
    claimed = np.full(shape, -1, np.intp)
    initial = np.zeros_like(weights)
    multiplier = np.zeros_like(weights)
    snapshot = AnchorHistory(step, constraint_id.copy(), particle.copy(), face_id.copy(), face_nodes.copy(),
                             weights.copy(), compliance.copy(), solved, multiplier.copy())
    if history is not None and iterations:
        _inherit(history, snapshot, claimed, initial)

    def scatter(change):
        total, cloth_total = np.zeros_like(position), np.zeros_like(cloth)
        np.add.at(total, point, change)
        np.add.at(cloth_total, triangle, -bary[..., None] * change[:, None])
        return total, cloth_total

    # Links solved this step, at their particle and at each face node. A round scales each link's change by the
    # reciprocal of the largest count among its nodes. The seed moves all links at once and takes the same fraction.
    hits = (mass > 0).astype(dtype)
    count, cloth_count = np.zeros(projected.shape[:-1], dtype), np.zeros(cloth.shape[:-1], dtype)
    np.add.at(count, point, hits)
    np.add.at(cloth_count, triangle, np.broadcast_to(hits[:, None], corners.shape))
    row_scale = pbd_row_scale(np.concatenate((count[point][:, None], cloth_count[triangle]), axis=1), dtype)[:, None]

    def apply(change):
        total, cloth_total = scatter(change)
        projected[free.dynamic] += inv_mass[free.dynamic, None] * total[free.dynamic]
        cloth[fabric.dynamic] += cloth_inv_mass[fabric.dynamic, None] * cloth_total[fabric.dynamic]
        multiplier[env, link] += change

    def interpolate():
        return (cloth[triangle] * bary[..., None]).sum(axis=1)

    initial[env, link] *= row_scale
    if np.any(claimed >= 0):
        apply(initial[env, link])
    alpha = soft / (step * step)
    increments = np.zeros((shape[0], iterations, shape[1], 3), dtype=dtype)
    for sweep in range(iterations):
        residual = projected[point] - interpolate() + alpha[:, None] * multiplier[env, link]
        change = np.divide(-residual, (mass + alpha)[:, None], out=np.zeros_like(residual), where=mass[:, None] > 0)
        change *= row_scale
        increments[env, sweep, link] = change
        apply(change)

    anchor = np.zeros_like(weights)
    anchor[env, link] = interpolate()
    solved[env, link] &= _regular(cloth[triangle])
    snapshot.multiplier[solved] = multiplier[solved]
    load, cloth_load = scatter(multiplier[env, link] / (step * step))
    return AnchorStep(free.predicted_position, fabric.predicted_position, projected, cloth,
                      pbd_velocity_recovery(step, position, projected, inv_mass, valid),
                      pbd_velocity_recovery(step, cloth_position, cloth, cloth_inv_mass, cloth_valid),
                      np.where(free.fixed[..., None], -load, 0), np.where(fabric.fixed[..., None], -cloth_load, 0),
                      anchor, response, claimed, initial, increments, multiplier, snapshot)
