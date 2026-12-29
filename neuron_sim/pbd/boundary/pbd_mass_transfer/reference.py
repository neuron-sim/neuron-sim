"""Simultaneous material transport followed by warm-started XPBD distances."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from neuron_sim.pbd.boundary.pbd_mass_transfer.static import TransferHistory as TransferHistory


class MassTransferStep(NamedTuple):
    transferred: np.ndarray
    transported_momentum: np.ndarray
    mass: np.ndarray
    inherited_velocity: np.ndarray
    transfer_impulse: np.ndarray
    projection_impulse: np.ndarray
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    initial_multiplier: np.ndarray
    history: TransferHistory


def _settle(mass, velocity, fixed, valid, transfers, requested, request_valid):
    source, target = transfers.T
    enabled = request_valid & valid[:, source] & valid[:, target] & (source != target)
    demand = np.where(enabled, requested, 0)
    if not np.all(np.isfinite(demand) & (demand >= 0)):
        raise ValueError('expected finite nonnegative active requests')
    rows = np.arange(len(mass))[:, None]
    total = np.zeros_like(mass)
    np.add.at(total, (rows, source), demand)
    scale = np.ones_like(mass)
    np.divide(mass, total, out=scale, where=total > mass)
    transferred = demand * scale[:, source]
    moving = (mass > 0) & ~fixed
    original = np.where(moving[..., None], velocity, 0)
    transported = transferred[..., None] * original[:, source]

    remaining = np.maximum(mass - total, 0)
    incoming = np.zeros_like(mass)
    np.add.at(incoming, (rows, target), transferred)
    updated = remaining + incoming
    momentum = remaining[..., None] * original
    np.add.at(momentum, (rows, target), transported)
    inherited = np.where((remaining > 0)[..., None], original, 0)
    mix = (incoming > 0) & ~fixed
    np.divide(momentum, updated[..., None], out=inherited, where=mix[..., None])
    impulse = np.where(fixed[..., None], momentum, 0)
    return transferred, transported, updated, inherited, impulse


def _seed(history, reset, step, endpoints, rest_length, compliance, inv_mass, active):
    initial = np.zeros_like(compliance)
    if history is None:
        return initial
    if (history.inv_mass.shape != inv_mass.shape or history.inv_mass.dtype != inv_mass.dtype
            or history.valid.shape != active.shape or history.endpoints.shape != endpoints.shape):
        raise ValueError('incompatible transfer history')
    unchanged = (history.inv_mass == inv_mass) & ~reset
    keep = active & history.valid & unchanged[:, endpoints].all(axis=-1)
    keep &= (history.endpoints == endpoints).all(axis=1)
    keep &= (history.rest_length == rest_length) & (history.compliance == compliance)
    ratio = step / history.timestep
    initial[keep] = history.multiplier[keep] * (ratio * ratio)
    return initial


def pbd_mass_transfer(timestep, position, velocity, acceleration, mass, fixed, valid,
                      transfers, requested, request_valid, endpoints, rest_length, compliance,
                      constraint_valid, iterations, *, history=None, reset=None) -> MassTransferStep:
    """Settle (E,R) requests on shared directed pairs (R,2) once per call.

    Valid nodes (E,P) have finite nonnegative mass. Empty nodes keep their
    position and can receive but neither send nor constrain while empty.
    Fixed nodes store material at rest. Both impulses are momentum received
    by each support. Self, disabled and invalid-node requests consume nothing.

    Shared ordered distance slots (C,2) retain force only for unchanged
    parameters and endpoint inverse masses. Pass the preceding history;
    reset (E,) or (E,P) drops row or incident seeds, not current requests.
    Zero iterations predict and recover without retaining bindings.
    """
    shape = position.shape[:2]
    dtype = position.dtype
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive timestep')
    step = step[()]
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    for pairs in (transfers, endpoints):
        if (pairs.shape != (len(pairs), 2) or pairs.dtype.kind not in 'iu'
                or np.any(pairs < 0) or np.any(pairs >= shape[1])):
            raise ValueError('expected shared in-range integer pairs')
    requests = (shape[0], len(transfers))
    edges = (shape[0], len(endpoints))
    for mask, size in ((valid, shape), (fixed, shape), (request_valid, requests), (constraint_valid, edges)):
        if mask.shape != size or mask.dtype != np.bool_:
            raise ValueError('incompatible boolean mask')
    for values, size in ((velocity, position.shape), (mass, shape), (requested, requests),
                         (rest_length, edges), (compliance, edges)):
        if values.shape != size or values.dtype != dtype:
            raise ValueError('expected matching shapes and particle precision')
    if reset is None:
        reset = np.zeros(shape[0], bool)
    if reset.dtype != np.bool_ or reset.shape not in (shape[:1], shape):
        raise ValueError('expected boolean environment or node reset')
    if reset.ndim == 1:
        reset = reset[:, None]
    mass = np.where(valid, mass, 0)
    if not np.all(np.isfinite(mass) & (mass >= 0)):
        raise ValueError('expected finite nonnegative mass')
    ledger = _settle(mass, velocity, fixed, valid, transfers, requested, request_valid)
    transferred, transported, updated, inherited, transfer_impulse = ledger
    dynamic = (updated > 0) & ~fixed
    inv_mass = np.divide(1, updated, out=np.zeros_like(mass), where=dynamic)
    active = constraint_valid & (updated[:, endpoints] > 0).all(axis=-1)
    for values in (rest_length, compliance):
        if not np.all(np.isfinite(values[active]) & (values[active] >= 0)):
            raise ValueError('expected finite nonnegative distance parameters')
    initial = _seed(history if iterations else None, reset, step, endpoints, rest_length, compliance, inv_mass, active)
    predicted = pbd_predict(step, position, inherited, dynamic.astype(dtype), acceleration, (0, 0, 0), valid)
    projected = predicted.predicted_position.copy()
    impulse = np.zeros_like(position)
    multiplier = np.zeros_like(compliance)
    solved = np.zeros_like(active)
    for sweep in range(0 if np.any(initial) else 1, int(iterations) + 1):
        for edge, (left, right) in enumerate(endpoints):
            delta = projected[:, left] - projected[:, right]
            length = np.hypot.reduce(delta, axis=1)
            weight = inv_mass[:, left] + inv_mass[:, right]
            usable = active[:, edge] & (weight > 0) & (length > 0)
            if sweep == 0:
                initial[~usable, edge] = 0
                usable &= initial[:, edge] != 0
                change = initial[usable, edge]
            else:
                solved[:, edge] = usable
                alpha = compliance[usable, edge] / (step * step)
                error = length[usable] - rest_length[usable, edge]
                change = -(error + alpha * multiplier[usable, edge]) / (weight[usable] + alpha)
            multiplier[usable, edge] += change
            correction = change[:, None] * (delta[usable] / length[usable, None])
            for node, sign in ((left, 1), (right, -1)):
                movable = dynamic[usable, node]
                rows = usable & dynamic[:, node]
                projected[rows, node] += sign * inv_mass[rows, node, None] * correction[movable]
                impulse[usable & fixed[:, node], node] += sign * correction[~movable] / step
    multiplier[~solved] = 0
    snapshot = TransferHistory(step, endpoints.copy(), rest_length.copy(), compliance.copy(),
                               inv_mass, solved, multiplier)
    recovered = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
    return MassTransferStep(transferred, transported, updated, inherited, transfer_impulse, impulse,
                            predicted.predicted_position, projected, recovered, initial, snapshot)
