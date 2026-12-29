"""Point loads moving along a polyline, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import (continued, finite_rows, inverse, masses, merge, node_arrays, on_device,
                                         quarantine)


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, mass, arc_length, load_mass,
          load_valid, history_nodes, history_shares, device, *, path, endpoints, rest_length, constraint_valid,
          iterations):
    """Run pbd_travelling_mass on the PBD nodes; returns position, velocity, node arrays, mass and load history.

    The carried ``mass`` (nenv, nnode) is each node's mass with the load shares it holds; the nodes
    the step state fixes are the supports. ``path`` (K,) and ``endpoints`` (C, 2) index the PBD
    nodes. The load history (nenv, L, 2) starts with zero shares. After the call the inverse mass of
    a dynamic node is one over its new mass.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity, inverse mass or carried mass, or non-finite carried shares, keeps its state for the step;
    so does one whose new masses, shares, positions or velocities come out non-finite. One diverged
    environment therefore never writes NaN into the carried masses or load history.
    """
    current = {'position': position, 'velocity': velocity, **node_arrays(inv_mass, valid), 'mass': mass,
               'history_nodes': history_nodes, 'history_shares': history_shares}
    if not enabled.any():
        return current
    nenv = len(position)
    keep = finite_rows(valid, position, original_position, velocity, inv_mass, mass)
    keep &= np.isfinite(np.asarray(history_shares)).reshape(nenv, -1).all(axis=1)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return current
    _, fixed = masses(inv_mass, valid)
    held, clean = quarantine(keep, valid, position=position, original_position=original_position,
                             velocity=velocity, inv_mass=inv_mass, mass=mass, history_shares=history_shares)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    _, held_fixed = masses(clean['inv_mass'], held)

    def dev(value):
        value = np.asarray(value)
        return on_device(device, value.astype(start.dtype) if value.dtype.kind == 'f' else value)

    history = ops.locate('pbd_travelling_mass', 'static').LoadHistory(history_nodes, dev(clean['history_shares']))
    result = ops.run('pbd_travelling_mass', timestep=dev(step)[()], position=dev(start), velocity=dev(carry),
                     acceleration=dev(acceleration), mass=dev(clean['mass']), fixed=held_fixed, valid=held,
                     path=path, arc_length=dev(arc_length), load_mass=dev(load_mass), load_valid=load_valid,
                     endpoints=endpoints, rest_length=dev(rest_length), constraint_valid=constraint_valid,
                     iterations=iterations, history=history, device=device)
    stepped &= finite_rows(held, result.mass, result.position, result.velocity)
    stepped &= np.isfinite(np.asarray(result.history.shares)).reshape(nenv, -1).all(axis=1)
    new_mass = merge(stepped, mass, result.mass)
    weights = merge(stepped, inv_mass, inverse(new_mass, valid & ~fixed & (new_mass > 0)))
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity),
            **node_arrays(weights, valid), 'mass': new_mass,
            'history_nodes': merge(stepped, history_nodes, result.history.nodes),
            'history_shares': merge(stepped, history_shares, result.history.shares)}
