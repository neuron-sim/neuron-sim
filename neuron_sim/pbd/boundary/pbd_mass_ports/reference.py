"""Open mass exchange followed by a batched compliant distance step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_batch_state.static import BatchState
from neuron_sim.pbd.shape.pbd_momentum_restore.reference import MomentumRestore, pbd_momentum_restore
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict


class MassPortStep(NamedTuple):
    state: BatchState
    mass: np.ndarray
    inv_mass: np.ndarray
    accepted: np.ndarray
    remainder: np.ndarray
    momentum: np.ndarray
    mixed_velocity: np.ndarray
    initial_multiplier: np.ndarray
    predicted_position: np.ndarray
    port_reaction: np.ndarray
    constraint_reaction: np.ndarray
    restore: MomentumRestore


def _exchange(state, mass, node, request, inflow_velocity, floor, fixed):
    rows = np.arange(len(mass))[:, None]
    slots = rows, node
    demand = np.zeros_like(mass)
    np.add.at(demand, slots, np.maximum(-request, 0))
    available = mass - floor
    scale = np.divide(available, demand, out=np.ones_like(mass), where=demand > available)
    accepted = np.where(request < 0, request * scale[slots], request)
    velocity = np.where(fixed[..., None], 0, state.velocity)
    carried = accepted[..., None] * np.where((request > 0)[..., None], inflow_velocity, velocity[slots])
    retained = np.maximum(mass - demand, floor)
    added = np.zeros_like(mass)
    np.add.at(added, slots, np.maximum(request, 0))
    updated = retained + added
    incoming = np.zeros_like(velocity)
    np.add.at(incoming, slots, np.where((request > 0)[..., None], carried, 0))
    mixed = velocity.copy()
    filling = (added > 0) & ~fixed
    mixed[filling] = (retained[filling, None] * velocity[filling] + incoming[filling]) / updated[filling, None]
    reaction = np.where(fixed[..., None], -incoming, 0)
    return updated, accepted, carried, mixed, reaction


def _project(state, step, predicted, inv_mass, changed, active, iterations):
    binding = state.binding
    position = predicted.copy()
    reaction = np.zeros_like(position)
    multiplier = np.zeros_like(state.multiplier)
    initial = np.zeros_like(multiplier)
    solved = np.zeros_like(active)
    warm = active & state.history_valid & ~changed[:, binding.endpoints].any(axis=2)
    for sweep in range(0 if iterations and warm.any() else 1, iterations + 1):
        for edge, (left, right) in enumerate(binding.endpoints):
            delta = position[:, left] - position[:, right]
            length = np.hypot.reduce(delta, axis=1)
            weight = inv_mass[:, left] + inv_mass[:, right]
            usable = (warm if sweep == 0 else active)[:, edge] & (length > 0) & (weight > 0)
            if sweep == 0:
                change = state.multiplier[usable, edge] * (step / state.timestep[usable]) ** 2
                initial[usable, edge] = change
            else:
                solved[:, edge] = usable
                alpha = binding.compliance[edge] / (step * step)
                error = length[usable] - binding.rest_length[edge] + alpha * multiplier[usable, edge]
                change = -error / (weight[usable] + alpha)
            multiplier[usable, edge] += change
            correction = change[:, None] * (delta[usable] / length[usable, None])
            for slot, direction in ((left, 1), (right, -1)):
                if binding.inv_mass[slot] == 0:
                    reaction[usable, slot] -= direction * correction / step
                else:
                    position[usable, slot] += direction * inv_mass[usable, slot, None] * correction
    multiplier[~solved] = 0
    return position, initial, multiplier, solved, reaction


def pbd_mass_ports(state: BatchState, mass, timestep, acceleration, iterations, node, request, inflow_velocity,
                   *, minimum_mass, constraint_valid=None) -> MassPortStep:
    """Advance one frame; pass both returned state and (E,N) mass to the next call.

    Binding inverse masses specify locks only. Signed (E,P) requests address
    node slots; positive amounts enter at (E,P,3) inflow_velocity. Withdrawals
    share pre-frame stock above a positive scalar floor pro rata and carry
    pre-frame node velocity. Remainders and momentum are signed into the system.
    Reactions are support impulses on the system at each anchor. Acceleration
    applies only to free particles after exchange. History resets on incident
    edges whose endpoint mass changed. Restore acts on the free subsystem;
    its angular target and residual are about the new free center of mass.
    """
    dtype = state.position.dtype
    shape = state.position.shape[:2]
    if any(value.dtype != dtype for value in (mass, request, inflow_velocity, acceleration)):
        raise TypeError('expected state precision for all floating arrays')
    floor = np.asarray(minimum_mass, dtype=dtype)
    step = np.asarray(timestep, dtype=dtype)
    if any(value.ndim or not np.isfinite(value) or value <= 0 for value in (floor, step)):
        raise ValueError('expected finite positive scalar minimum mass and timestep')
    if mass.shape != shape or not np.isfinite(mass).all() or np.any(mass < floor):
        raise ValueError('expected finite node masses at or above minimum mass')
    if (node.ndim != 2 or node.shape[0] != shape[0] or node.dtype.kind not in 'iu'
            or np.any(node < 0) or np.any(node >= shape[1]) or request.shape != node.shape
            or inflow_velocity.shape != (*node.shape, 3) or not np.isfinite(request).all()
            or not np.isfinite(inflow_velocity[request > 0]).all()):
        raise ValueError('invalid port layout or flow')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if constraint_valid is None:
        constraint_valid = np.ones_like(state.history_valid)
    if constraint_valid.shape != state.history_valid.shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean constraint mask')

    fixed = np.broadcast_to(state.binding.inv_mass == 0, shape)
    updated, accepted, carried, mixed, support = _exchange(
        state, mass, node, request, inflow_velocity, floor, fixed)
    inverse = np.where(fixed, 0, 1 / updated)
    valid = np.ones(shape, bool)
    prediction = pbd_predict(step, state.position, mixed, (~fixed).astype(dtype), acceleration, (0, 0, 0), valid)
    predicted = prediction.predicted_position
    position, initial, multiplier, solved, reaction = _project(
        state, step, predicted, inverse, updated != mass, constraint_valid, iterations)
    velocity = prediction.predicted_velocity + (position - predicted) / step
    free_mass = np.where(fixed, 0, updated)
    weights = free_mass[..., None]
    total = weights.sum(axis=1)
    center = (weights * position).sum(axis=1) / np.where(total > 0, total, 1)
    impulse = weights * prediction.predicted_velocity + reaction
    angular = np.cross(state.position - center[:, None], impulse).sum(axis=1)
    restore = pbd_momentum_restore(position, velocity, free_mass, impulse.sum(axis=1), angular, fixed, valid)
    result = BatchState(state.binding, position, restore.velocity, multiplier, solved, np.full(shape[0], step, dtype))
    return MassPortStep(result, updated, inverse, accepted, request - accepted, carried, mixed, initial, predicted,
                        support, reaction, restore)
