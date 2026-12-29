"""Splitting of runtime edges at a new node, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge, node_arrays, on_device


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, endpoints, edge_id, rest_length,
          compliance, constraint_valid, history_id, history_endpoints, history_multiplier, parent_slot, ratio,
          mass_share, child_id, request_enabled, device):
    """Run pbd_edge_refine on the PBD nodes and the runtime edge slots; returns nodes, edges and history.

    The chain is every PBD node of an environment: invalid nodes are the free slots a split brings
    in. The runtime edges (``edge_*``, (nenv, C)) and their history (``edge_history_*``) are the
    fields ``pbd_dynamic_topology`` uses. The requests (``refine_*``, (nenv, R)) are cleared by the
    step. An environment whose requests are rejected keeps the step it took, edges and history.
    """
    current = {'position': position, 'velocity': velocity, **node_arrays(inv_mass, valid), 'endpoints': endpoints,
               'edge_id': edge_id, 'rest_length': rest_length, 'compliance': compliance,
               'constraint_valid': constraint_valid, 'history_id': history_id,
               'history_endpoints': history_endpoints, 'history_multiplier': history_multiplier,
               'request_enabled': request_enabled}
    if not enabled.any():
        return current
    step, start, carry, acceleration = continued(timestep, position, original_position)

    def dev(value):
        value = np.asarray(value)
        return on_device(device, value.astype(start.dtype) if value.dtype.kind == 'f' else value)

    chain = ops.locate('pbd_edge_refine', 'static').Chain(
        dev(start), dev(carry), dev(acceleration), dev(inv_mass), valid, endpoints, edge_id, dev(rest_length),
        dev(compliance), constraint_valid)
    requests = ops.locate('pbd_edge_refine', 'static').Refinement(parent_slot, dev(ratio), dev(mass_share), child_id,
                                                              request_enabled)
    previous = ops.locate('pbd_dynamic_topology', 'static').EdgeHistory(history_id, history_endpoints,
                                                                    dev(history_multiplier))
    result = ops.run('pbd_edge_refine', timestep=dev(step)[()], chain=chain, requests=requests, previous=previous,
                     device=device)
    done = enabled & np.asarray(result.committed, bool)
    refined, history = result.refined, result.history
    return {'position': merge(done, position, result.state.position),
            'velocity': merge(done, velocity, result.state.velocity),
            **node_arrays(merge(done, inv_mass, refined.inv_mass), merge(done, valid, refined.valid)),
            'endpoints': merge(done, endpoints, refined.endpoints), 'edge_id': merge(done, edge_id, refined.edge_id),
            'rest_length': merge(done, rest_length, refined.rest_length),
            'compliance': merge(done, compliance, refined.compliance),
            'constraint_valid': merge(done, constraint_valid, refined.constraint_valid),
            'history_id': merge(done, history_id, history.edge_id),
            'history_endpoints': merge(done, history_endpoints, history.endpoints),
            'history_multiplier': merge(done, history_multiplier, history.multiplier),
            'request_enabled': merge(enabled, request_enabled, np.zeros_like(request_enabled))}
