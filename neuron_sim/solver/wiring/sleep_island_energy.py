"""sleep_island_energy in place of the speed test of the island sleep decision of the sleep advance.

With ``Sleep(decision="island_energy", energy=SleepEnergyLimits(...))`` an island counts as quiet when
sleep_island_energy finds its kinetic energy per unit mass at or below ``activity_threshold`` and the
largest of its bodies' at or below ``max_activity_threshold``, instead of every body being below the
linear and angular speed thresholds. The islands are those the advance has just built
(sleep_bridge). Masses are 1 / inv_mass; the principal moments are the inverses of the diagonal of
the inverse inertia in body axes (the bodies' xquat), exact when the body axes are principal. The
rest of the decision is island_sleep_update unchanged: a body of a non-quiet island is passed to it
as woken, and its speed limits are set beyond any finite speed.

Both operators run on the Sim's device: on ``"cpu"`` their NumPy references, on ``"simulator"`` their
kernels (sleep_island_energy built once per body count and launched port by port, island_sleep_update
through its array-level entry).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.sleep_island_energy.reference import SleepEnergy
from neuron_sim.solver.wiring import _kernel_ports


def energy_on(device, body_island, mass, velocity, omega, inertia, xquat, activity_threshold,
              max_activity_threshold, kinematic):
    """sleep_island_energy on ``device``: the NumPy reference on ``'reference'``, else its kernel launched port by
    port; the operator's ``SleepEnergy`` either way."""
    if device == 'reference':
        return ops.reference('sleep_island_energy')(
            body_island, mass, velocity, omega, inertia, xquat, activity_threshold, max_activity_threshold,
            kinematic=kinematic)
    nenv, nbody = body_island.shape
    tiles = _kernel_ports.tiles(
        'sleep_island_energy', {'nbody': nbody}, device, body_island=body_island, mass=mass, velocity=velocity,
        omega=omega, inertia=inertia, xquat=xquat,
        activity_threshold=np.broadcast_to(np.asarray(activity_threshold, mass.dtype), (nenv,)),
        max_activity_threshold=np.broadcast_to(np.asarray(max_activity_threshold, mass.dtype), (nenv,)),
        kinematic=kinematic)
    fields = {name: tiles[name].reshape(nenv, nbody) for name in SleepEnergy._fields}
    fields = {name: value.astype(bool) if name == 'candidate' else value.astype(mass.dtype)
              for name, value in fields.items()}
    return SleepEnergy(**fields)


def step(data, graph, dynamic, velocity, dt, *, activity_threshold, max_activity_threshold, sleep_duration,
         device):
    """Decision hook of the sleep step: island_sleep_update's result with the energy test, no state."""
    mass = np.divide(1, data.inv_mass, out=np.zeros_like(data.inv_mass), where=data.inv_mass > 0)
    rotation = _math.quat_to_mat(data.xquat)
    local = rotation.swapaxes(-1, -2) @ data.inv_inertia @ rotation
    diagonal = np.diagonal(local, axis1=-2, axis2=-1)
    moments = np.divide(1, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0)
    energy = energy_on(device, graph.body_island, mass, velocity[..., :3].copy(), velocity[..., 3:].copy(), moments,
                       data.xquat, activity_threshold, max_activity_threshold, ~dynamic)
    labels = graph.body_island
    quiet = np.take_along_axis(energy.candidate, np.maximum(labels, 0), axis=1) & (labels >= 0)
    limit = np.finfo(data.dtype).max
    result = ops.run(
        'island_sleep_update', labels, dynamic, velocity[..., :3], velocity[..., 3:], limit, limit, sleep_duration, dt, data.quiet_time,
        data.sleeping, graph.wake | (dynamic & ~quiet), data.edges[:, :0], data.valid[:, :0], data.flags,
        device=device)
    return result, {}
