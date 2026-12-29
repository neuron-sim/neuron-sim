"""Mass transport between node pairs, then warm-started distances, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, inverse, merge, node_arrays, on_device, quarantine


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, mass, requested,
          history_inv_mass, history_valid, history_multiplier, device, *, fixed, transfers, request_valid, endpoints,
          rest_length, compliance, constraint_valid, iterations):
    """Run pbd_mass_transfer on the PBD nodes; returns position, velocity, node arrays, mass and history.

    The carried ``mass`` (nenv, nnode) is the material each node holds; ``fixed`` (nenv, nnode) bool
    marks the supports that store material at rest. ``transfers`` (R, 2) and ``endpoints`` (C, 2)
    index the PBD nodes. After the call the inverse mass of a node is ``1 / mass`` where it holds
    material and is not a support, zero elsewhere: an empty node stays where it is until it receives.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity, inverse mass or carried mass, a negative carried mass, a non-finite or negative active
    request, or a non-finite multiplier in its live history keeps its state for the step; so does one
    whose results come out non-finite. One diverged environment or controller therefore never stops
    the others.
    """
    current = {'position': position, 'velocity': velocity, **node_arrays(inv_mass, valid), 'mass': mass,
               'history_inv_mass': history_inv_mass, 'history_valid': history_valid,
               'history_multiplier': history_multiplier}
    if not enabled.any():
        return current
    nenv, nnode = valid.shape
    requested, history_valid = np.asarray(requested), np.asarray(history_valid)
    keep = finite_rows(valid, position, original_position, velocity, inv_mass, mass)
    keep &= ((np.asarray(mass) >= 0) | ~valid).all(axis=1)
    keep &= (np.isfinite(np.asarray(history_multiplier)) | ~history_valid).reshape(nenv, -1).all(axis=1)
    pairs, request_valid = np.asarray(transfers), np.asarray(request_valid)
    if (pairs.ndim == 2 and pairs.shape[1] == 2 and pairs.dtype.kind in 'iu' and np.all(pairs >= 0)
            and np.all(pairs < nnode) and requested.shape == request_valid.shape == (nenv, len(pairs))):
        # The requests the operator settles; it refuses the whole batch when one of them is not finite
        # and nonnegative, so such a row is held here instead.
        source, target = pairs.T
        active = request_valid & valid[:, source] & valid[:, target] & (source != target)
        demand = np.where(active, requested, 0)
        keep &= (np.isfinite(demand) & (demand >= 0)).all(axis=1)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return current
    held, clean = quarantine(stepped, valid, position=position, original_position=original_position,
                             velocity=velocity, mass=mass, requested=requested, history_inv_mass=history_inv_mass,
                             history_valid=history_valid, history_multiplier=history_multiplier)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])

    def dev(value):
        value = np.asarray(value)
        return on_device(device, value.astype(start.dtype) if value.dtype.kind == 'f' else value)

    history = ops.locate('pbd_mass_transfer', 'static').TransferHistory(
        dev(step)[()], endpoints, dev(rest_length), dev(compliance), dev(clean['history_inv_mass']),
        clean['history_valid'], dev(clean['history_multiplier']))
    result = ops.run('pbd_mass_transfer', timestep=dev(step)[()], position=dev(start), velocity=dev(carry),
                     acceleration=dev(acceleration), mass=dev(clean['mass']), fixed=fixed, valid=held,
                     transfers=transfers, requested=dev(clean['requested']), request_valid=request_valid,
                     endpoints=endpoints, rest_length=dev(rest_length), compliance=dev(compliance),
                     constraint_valid=constraint_valid, iterations=iterations, history=history, device=device)
    stepped &= finite_rows(held, result.mass, result.position, result.velocity)
    stepped &= np.isfinite(np.asarray(result.history.multiplier)).reshape(nenv, -1).all(axis=1)
    new_mass = merge(stepped, mass, result.mass)
    weights = merge(stepped, inv_mass, inverse(new_mass, valid & ~fixed & (new_mass > 0)))
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity),
            **node_arrays(weights, valid), 'mass': new_mass,
            'history_inv_mass': merge(stepped, history_inv_mass, result.history.inv_mass),
            'history_valid': merge(stepped, history_valid, result.history.valid),
            'history_multiplier': merge(stepped, history_multiplier, result.history.multiplier)}
