"""Removal of requested internal chain nodes, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import (continued, finite_rows, inverse, masses, merge, node_arrays, on_device,
                                         quarantine)


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, rest_length, compliance,
          multiplier, requests, device, *, chains, iterations):
    """Run pbd_chain_collapse on the chains ``chains``; returns the nodes, node arrays and the chains' links.

    ``chains`` (K, N) lists the PBD nodes of each open chain in order, -1 padding; a PBD node is in
    at most one chain. A chain slot is live while its PBD node is valid, and its ID is the PBD node
    index. The carried ``rest_length``, ``compliance`` and ``multiplier`` (nenv, K, N) belong to
    the link from a slot to the next live slot; ``requests`` (nenv, K, R) are PBD node indices to
    remove, -1 for none, and are cleared by the step. A removed node leaves the step state (valid
    false); its neighbours take its mass and momentum, and the inverse mass of a node whose mass
    changed is one over its new mass.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity or inverse mass, or a non-finite or negative carried rest length or compliance, or a
    non-finite multiplier, on a link between live slots keeps its state (requests included) for the
    step; so does one whose results come out non-finite. One diverged environment therefore never
    stops the others.
    """
    current = {'position': position, 'velocity': velocity, **node_arrays(inv_mass, valid),
               'rest_length': rest_length, 'compliance': compliance, 'multiplier': multiplier, 'requests': requests}
    if not enabled.any():
        return current
    chains = np.asarray(chains)
    nenv, nnode = valid.shape
    if chains.ndim != 2 or chains.dtype.kind not in 'iu' or np.any(chains < -1) or np.any(chains >= nnode):
        raise ValueError(f'pbd_chain_collapse: chains must be a 2-D integer array of PBD node indices in '
                         f'[0, {nnode}), -1 padding')
    listed = chains[chains >= 0]
    if len(np.unique(listed)) != len(listed):
        raise ValueError('pbd_chain_collapse: a PBD node appears twice in chains')
    count, width = chains.shape
    slots = np.maximum(chains, 0)
    live = (chains >= 0) & valid[:, slots]
    # A live slot carries a link when a live slot follows it in its chain; the operator refuses the whole
    # batch when such a link's rest length or compliance is not finite and nonnegative.
    later = np.flip(np.logical_or.accumulate(np.flip(live, axis=-1), axis=-1), axis=-1)
    linked = live.copy()
    linked[..., -1] = False
    linked[..., :-1] &= later[..., 1:]
    keep = finite_rows(valid, position, original_position, velocity, inv_mass)
    for value in (rest_length, compliance):
        value = np.asarray(value)
        keep &= ((np.isfinite(value) & (value >= 0)) | ~linked).reshape(nenv, -1).all(axis=1)
    keep &= (np.isfinite(np.asarray(multiplier)) | ~linked).reshape(nenv, -1).all(axis=1)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return current
    held, clean = quarantine(stepped, valid, position=position, original_position=original_position,
                             velocity=velocity, inv_mass=inv_mass, rest_length=rest_length, compliance=compliance,
                             multiplier=multiplier)
    live = (chains >= 0) & held[:, slots]
    ids = np.where(live, chains, -1).reshape(nenv * count, width)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    mass, _ = masses(clean['inv_mass'], held)

    def dev(value):
        value = np.asarray(value)
        value = value.astype(start.dtype) if value.dtype.kind == 'f' else value
        return on_device(device, value.reshape(nenv * count, width, *value.shape[3:]))

    state = ops.locate('pbd_chain_collapse', 'static').ChainState(
        ids, dev(start[:, slots]), dev(carry[:, slots]), dev(mass[:, slots]), dev(clean['rest_length']),
        dev(clean['compliance']), dev(clean['multiplier']))
    result = ops.run('pbd_chain_collapse', timestep=on_device(device, step)[()], state=state,
                     acceleration=dev(acceleration[:, slots]),
                     requests=requests.reshape(nenv * count, requests.shape[-1]), iterations=iterations, device=device)
    chain = result.state
    kept = (chain.node_id >= 0).reshape(live.shape)
    for value in (chain.position, chain.velocity, chain.mass, chain.rest_length, chain.compliance, chain.multiplier):
        finite = np.isfinite(np.asarray(value)).reshape(*live.shape, -1).all(axis=-1)
        stepped &= (finite | ~kept).reshape(nenv, -1).all(axis=1)
    removed = live & ~kept
    env, row, slot = np.nonzero(kept)
    target = env, chains[row, slot]
    moved, sped, weights, alive = position.copy(), velocity.copy(), inv_mass.copy(), valid.copy()
    moved[target] = chain.position.reshape(*live.shape, 3)[env, row, slot]
    sped[target] = chain.velocity.reshape(*live.shape, 3)[env, row, slot]
    new_mass = chain.mass.reshape(live.shape)[env, row, slot]
    changed = new_mass != mass[target].astype(new_mass.dtype)
    weights[target] = np.where(changed, inverse(new_mass, new_mass > 0), weights[target])
    env, row, slot = np.nonzero(removed)
    weights[env, chains[row, slot]] = 0
    alive[env, chains[row, slot]] = False
    links = {name: merge(stepped, value, np.reshape(new, live.shape))
             for name, value, new in (('rest_length', rest_length, chain.rest_length),
                                      ('compliance', compliance, chain.compliance),
                                      ('multiplier', multiplier, chain.multiplier))}
    return {'position': merge(stepped, position, moved), 'velocity': merge(stepped, velocity, sped),
            **node_arrays(merge(stepped, inv_mass, weights), merge(stepped, valid, alive)), **links,
            'requests': merge(stepped, requests, np.full_like(requests, -1))}
