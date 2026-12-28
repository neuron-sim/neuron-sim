"""Synchronous vector XPBD ties between material points on two meshes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.pbd_fem_interface.static import BINDING as BINDING
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_row_scale
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class InterfaceStep(NamedTuple):
    pbd_position: np.ndarray
    pbd_velocity: np.ndarray
    fem_position: np.ndarray
    fem_velocity: np.ndarray
    pbd_inv_effective_mass: np.ndarray
    fem_inv_effective_mass: np.ndarray
    active: np.ndarray
    responsive: np.ndarray
    pbd_anchor: np.ndarray
    fem_anchor: np.ndarray
    residual: np.ndarray
    multiplier_history: np.ndarray
    delta_multiplier: np.ndarray
    multiplier: np.ndarray
    history_valid: np.ndarray


class _Side(NamedTuple):
    position: np.ndarray
    vertices: tuple[np.ndarray, np.ndarray]
    weight: np.ndarray
    response: np.ndarray
    mass: np.ndarray
    count: np.ndarray | None = None

    def sample_points(self):
        return (self.weight[..., None] * self.position[self.vertices]).sum(axis=1)

    def solving(self, solved):
        """Attach each node's count of the solved rows (R,) incident to it."""
        count = np.zeros(self.position.shape[:-1], self.position.dtype)
        np.add.at(count, self.vertices, np.broadcast_to(solved[:, None], self.weight.shape).astype(count.dtype))
        return self._replace(count=count)

    def apply(self, change):
        """Add the corrections of the (R,3) changes."""
        correction = np.zeros_like(self.position)
        np.add.at(correction, self.vertices, self.response[..., None] * change[:, None, :])
        np.add(self.position, correction, out=self.position, where=correction != 0)


def _prepare(original, predicted, inv_mass, valid, nodes, weights, enabled, dtype):
    shape = original.shape
    if len(shape) != 3 or shape[::2] != (len(enabled), 3) or predicted.shape != shape:
        raise ValueError('expected original and predicted positions (E,N,3)')
    if inv_mass.shape != shape[:2] or valid.shape != shape[:2] or valid.dtype != np.bool_:
        raise ValueError('expected inverse masses and boolean validity (E,N)')
    if any(field.dtype != dtype for field in (original, predicted, inv_mass)):
        raise TypeError('node states must share precision')
    if not np.all(np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)):
        raise ValueError('expected finite nonnegative inverse mass')
    if nodes.ndim != 2 or nodes.shape[0] != enabled.shape[1] or not nodes.shape[1] or nodes.dtype.kind not in 'iu':
        raise ValueError('expected shared integer node groups (C,K)')
    rows = nodes[enabled.any(axis=0)]
    if np.any(rows < 0) or np.any(rows >= shape[1]) or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0):
        raise ValueError('enabled groups require distinct in-range nodes')
    env, slot = np.nonzero(enabled)
    active = enabled.copy()
    active[env, slot] = valid[env[:, None], nodes[slot]].all(axis=1)
    position = np.where(valid[..., None], np.where((inv_mass > 0)[..., None], predicted, original), 0)
    weights = np.broadcast_to(np.asarray(weights, dtype=dtype), (*enabled.shape, nodes.shape[1]))
    return position, weights, active


def _side(position, inv_mass, nodes, weights, active):
    env, slot = np.nonzero(active)
    vertices = (env[:, None], nodes[slot])
    weight = weights[active]
    if not np.all((weight >= 0) & (weight <= 1)) or np.any(
            abs(weight.sum(axis=1) - 1) > nodes.shape[1] * np.finfo(position.dtype).eps):
        raise ValueError('active material weights must be nonnegative and sum to one')
    response = inv_mass[vertices] * weight
    mass = np.zeros(active.shape, dtype=position.dtype)
    mass[active] = (weight * response).sum(axis=1)
    return _Side(position, vertices, weight, response, mass)


def pbd_fem_interface(
    timestep, pbd_original, pbd_predicted, pbd_inv_mass, pbd_valid, pbd_nodes, pbd_weights,
    fem_original, fem_predicted, fem_inv_mass, fem_valid, fem_nodes, fem_weights,
    compliance, interface_valid, iterations, previous_multiplier=None, previous_valid=None,
    previous_timestep=None, warm_start=False,
) -> InterfaceStep:
    """Project free predictions; original positions are the start of the step.

    Shared node tables (C,K) and (C,3) have distinct indices within each row.
    Weights broadcast to (E,C,width), compliance and interface masks to (E,C). Invalid
    nodes zero their state and disable incident rows. Fixed nodes stay at
    original positions. Active ties with zero response retain their gap only.

    Pass the last multiplier (E,C,3), history_valid and step for warm starts;
    callers clear validity on slot, material or identity changes. The seed,
    half the dt²-rescaled last multiplier (a full one diverges on stiff
    meshes, see pbd_frame_history) times the tie's round fraction (it moves
    all ties at once), is applied once before snapshot zero. Each
    Jacobi round scales a tie's multiplier change by the reciprocal of the
    largest number of responsive ties, whatever their gap, at any of its nodes
    on either side, then updates the multiplier and sums the corrections of
    that same change in ascending slot then local index order: a plain sum
    over-shoots by up to a node's tie count, a divergent iteration on a mesh,
    while one scale per tie keeps multiplier and motion consistent, so
    compliance keeps its meaning.
    Anchors, PBD minus FEM gap and lambda are (E,R+1,C,3) committed snapshots;
    delta[:,r] takes snapshot r to r+1. Zero rounds discard all history.
    """
    dtype = pbd_original.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 states')
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    rounds = int(iterations)
    if fem_nodes.ndim != 2 or fem_nodes.shape[1] != 3:
        raise ValueError('expected triangular FEM faces')
    shape = (len(pbd_original), len(fem_nodes))
    enabled = np.broadcast_to(interface_valid, shape)
    warm = np.broadcast_to(warm_start, shape)
    if enabled.dtype != np.bool_ or warm.dtype != np.bool_:
        raise TypeError('expected boolean interface and warm start masks')
    pbd_pos, pbd_weights, pbd_ok = _prepare(pbd_original, pbd_predicted, pbd_inv_mass, pbd_valid,
                                            pbd_nodes, pbd_weights, enabled, dtype)
    fem_pos, fem_weights, fem_ok = _prepare(fem_original, fem_predicted, fem_inv_mass, fem_valid,
                                            fem_nodes, fem_weights, enabled, dtype)
    active = pbd_ok & fem_ok
    pbd = _side(pbd_pos, pbd_inv_mass, pbd_nodes, pbd_weights, active)
    fem = _side(fem_pos, fem_inv_mass, fem_nodes, fem_weights, active)
    mass = pbd.mass + fem.mass
    responsive = mass > 0
    pbd, fem = (side.solving(responsive[active]) for side in (pbd, fem))
    row_scale = np.ones_like(mass)
    row_scale[active] = pbd_row_scale(np.concatenate((pbd.count[pbd.vertices], fem.count[fem.vertices]), axis=1),
                                      dtype)
    material = np.broadcast_to(np.asarray(compliance, dtype=dtype), shape)
    if not np.all(np.isfinite(material[active]) & (material[active] >= 0)):
        raise ValueError('expected finite nonnegative compliance')
    alpha = np.zeros_like(mass)
    alpha[responsive] = material[responsive] / (step * step)
    denominator = (mass + alpha)[responsive, None]
    history_valid = responsive & (rounds > 0)
    history = np.zeros((shape[0], rounds + 1, shape[1], 3), dtype=dtype)
    delta = np.zeros_like(history[:, 1:])
    if rounds and warm.any() and previous_multiplier is not None:
        previous = np.asarray(previous_multiplier, dtype=dtype)
        valid = np.asarray(previous_valid)
        if previous.shape != (*shape, 3) or valid.shape != shape or valid.dtype != np.bool_:
            raise ValueError('expected previous multipliers (E,C,3) and boolean validity (E,C)')
        reuse = warm & responsive & valid & np.isfinite(previous).all(axis=-1)
        if reuse.any():
            old_step = np.asarray(previous_timestep, dtype=dtype)
            if old_step.ndim or not np.isfinite(old_step) or old_step <= 0:
                raise ValueError('expected finite positive previous timestep')
            history[:, 0][reuse] = previous[reuse] * ((step / old_step) ** 2 * 0.5) * row_scale[reuse, None]
            pbd.apply(history[:, 0][active])
            fem.apply(-history[:, 0][active])

    pbd_anchor = np.zeros_like(history)
    fem_anchor = np.zeros_like(history)
    residual = np.zeros_like(history)
    for index in range(rounds + 1):
        pbd_anchor[:, index][active] = pbd.sample_points()
        fem_anchor[:, index][active] = fem.sample_points()
        residual[:, index] = pbd_anchor[:, index] - fem_anchor[:, index]
        if index == rounds:
            break
        rhs = residual[:, index][responsive] + alpha[responsive, None] * history[:, index][responsive]
        delta[:, index][responsive] = -rhs / denominator * row_scale[responsive, None]
        history[:, index + 1] = history[:, index] + delta[:, index]
        pbd.apply(delta[:, index][active])
        fem.apply(-delta[:, index][active])

    return InterfaceStep(
        pbd_pos, pbd_velocity_recovery(step, pbd_original, pbd_pos, pbd_inv_mass, pbd_valid),
        fem_pos, pbd_velocity_recovery(step, fem_original, fem_pos, fem_inv_mass, fem_valid),
        pbd.mass, fem.mass, active, responsive, pbd_anchor, fem_anchor, residual,
        history, delta, history[:, -1].copy(), history_valid,
    )
