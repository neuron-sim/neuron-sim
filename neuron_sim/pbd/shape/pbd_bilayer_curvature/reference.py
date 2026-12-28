"""Reversible thermal bending of oriented triangle pairs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_dihedral.reference import _dihedral_gradients
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class BilayerStep(NamedTuple):
    rest_angle: np.ndarray
    curvature: np.ndarray
    target_angle: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray


def pbd_bilayer_curvature(timestep, position, predicted_position, inv_mass, temperature,
                          reference_temperature, expansion, thickness, dual_length, rest_angle,
                          compliance, hinges, valid, constraint_valid, iterations) -> BilayerStep:
    """Project a predicted substep with simultaneous compliant hinge updates.

    Positions are (E,P,3), masses (inverse) and validity (E,P). Each (H,4)
    row A,B,C,D joins ABC to BAD about AB. Layer fields (E,H,2) are ordered
    negative then positive normal side. Positive-side excess free strain
    divided by layer spacing gives positive right-handed curvature. Equal
    strains add no bending. Multiply by the reference transverse span
    dual_length, not a thermally stretched length, and add to rest_angle.

    Other hinge fields are (E,H). Targets are unwrapped radians; only the
    residual wraps to [-pi,pi). Inactive hinges retain the permanent angle.
    Only rest_angle carries forward. Reaction is support force on fixed nodes.
    Each round scales a hinge's multiplier change by the reciprocal of the
    largest number of solved hinges at any of its nodes, then updates the
    multiplier, the reaction and the nodes by that same change: a plain sum
    over-shoots by up to a node's hinge count, a divergent iteration on a mesh,
    while the scaled change keeps multiplier and motion consistent, so a
    compliant hinge settles at its compliance.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or predicted_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    if valid.shape != position.shape[:2] or inv_mass.shape != valid.shape:
        raise ValueError('expected (E,P) particle fields')
    if (hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu'
            or np.any(hinges < 0) or np.any(hinges >= position.shape[1])):
        raise ValueError('expected in-range integer hinge quadruples')
    shape = (len(position), len(hinges))
    layers = temperature, reference_temperature, expansion
    material = thickness, dual_length, rest_angle, compliance
    if any(field.shape != (*shape, 2) for field in layers):
        raise ValueError('expected (E,H,2) layer fields')
    if any(field.shape != shape for field in (*material, constraint_valid)):
        raise ValueError('expected (E,H) hinge fields')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (predicted_position, inv_mass, *layers, *material)):
        raise TypeError('expected uniform float32 or float64')
    dynamic = valid & (inv_mass > 0)
    if (not np.isfinite(position[valid]).all() or not np.isfinite(predicted_position[dynamic]).all()
            or not np.isfinite(inv_mass[valid]).all() or np.any(inv_mass[valid] < 0)):
        raise ValueError('invalid particle state')
    active = constraint_valid & valid[:, hinges].all(axis=-1)
    if (any(not np.isfinite(field[active]).all() for field in (*layers, *material))
            or np.any(thickness[active] <= 0) or np.any(dual_length[active] <= 0) or np.any(compliance[active] < 0)):
        raise ValueError('expected finite materials, positive spacing and span, nonnegative compliance')

    curvature = np.zeros_like(rest_angle)
    target = rest_angle.copy()
    with np.errstate(over='ignore', invalid='ignore'):
        strain = expansion[active] * (temperature[active] - reference_temperature[active])
        curvature[active] = (strain[:, 1] - strain[:, 0]) / thickness[active]
        target[active] += curvature[active] * dual_length[active]
    if not np.isfinite(target[active]).all():
        raise ValueError('nonfinite thermal target')

    points = np.where(dynamic[..., None], predicted_position, np.where(valid[..., None], position, 0))
    env, slot = np.nonzero(active)
    nodes = env[:, None], hinges[slot]
    weights = inv_mass[nodes]
    multiplier = np.zeros_like(rest_angle)
    reaction = np.zeros_like(position)
    fixed = valid & ~dynamic
    dt_squared = dt * dt
    alpha = compliance[active] / dt_squared
    for _ in range(iterations):
        angle, gradient, usable = _dihedral_gradients(points[nodes])
        error = np.fmod(angle - target[active], 2 * np.pi)
        error = np.where(error >= np.pi, error - 2 * np.pi, error)
        error = np.where(error < -np.pi, error + 2 * np.pi, error)
        response = np.sum(weights * np.sum(gradient * gradient, axis=-1), axis=-1) + alpha
        change = np.zeros_like(angle)
        solved = usable & (response > 0)
        np.divide(-error - alpha * multiplier[active], response, out=change, where=solved)
        count = np.zeros(points.shape[:-1], dtype)
        np.add.at(count, nodes, np.broadcast_to(solved[:, None], weights.shape))
        change *= pbd_row_scale(count[nodes], dtype)
        multiplier[active] += change
        impulse = change[:, None, None] * gradient
        total = np.zeros_like(points)
        np.add.at(total, nodes, impulse)
        correction = inv_mass[dynamic, None] * total[dynamic]
        points[dynamic] = np.where(correction != 0, points[dynamic] + correction, points[dynamic])
        reaction[fixed] -= total[fixed] / dt_squared
    velocity = pbd_velocity_recovery(dt, position, points, inv_mass, valid)
    return BilayerStep(rest_angle.copy(), curvature, target, points, velocity, multiplier, reaction)
