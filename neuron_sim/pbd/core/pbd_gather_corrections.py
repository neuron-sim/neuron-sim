"""Gather PBD distance corrections without updating particle positions."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_gather_corrections",
    summary="Per-particle sums and contribution counts of PBD distance corrections, in constraint order.",
    reference=("pbd_gather_corrections", "pbd_row_scale"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


def pbd_gather_corrections(endpoints, invmass, first, second, solvable):
    """Return correction sums (E, P, 3) and contribution counts (E, P).

    Pass the shared endpoints (C, 2), invmass (E, P) and the three outputs
    of pbd_distance. Each movable end of a solvable pair counts once, even
    when its correction is zero. Accumulation follows constraint order.
    """
    total = np.zeros((*invmass.shape, 3), dtype=first.dtype)
    count = np.zeros(invmass.shape, dtype=np.int32)
    active = solvable[..., None] & (invmass[:, endpoints] > 0)
    env, constraint, side = np.nonzero(active)
    target = env, endpoints[constraint, side]
    corrections = np.stack((first, second), axis=2)
    np.add.at(total, target, corrections[env, constraint, side])
    np.add.at(count, target, 1)
    return total, count


def pbd_row_scale(counts, dtype):
    """Return ``1 / max(1, largest count)`` over the last axis of the gathered (..., R, k) node counts of rows.

    A synchronous (Jacobi) round scales each row's multiplier change by it before it updates the multiplier and
    moves the nodes: the scales at a node then sum to at most one (the round converges), while the applied
    correction and the multiplier stay consistent (XPBD compliance keeps its meaning, each row's momentum
    balances). Averaging the summed move per node instead would apply a different fraction of one row's
    correction at each of its nodes, and a compliant row would settle as if its compliance were larger.
    """
    largest = np.max(counts, axis=-1, initial=0)
    return np.reciprocal(np.maximum(largest, 1).astype(dtype))
