"""Mass entering and leaving through node ports, as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.core.pbd_batch_state.static import BatchState, Binding
from neuron_sim.pbd.wiring.common import continued, merge, node_arrays, on_device


def _rows_finite(nenv, *arrays):
    """``(nenv,)`` bool: the rows in which every value of every array is finite."""
    finite = np.ones(nenv, bool)
    for value in arrays:
        finite &= np.isfinite(np.asarray(value)).reshape(nenv, -1).all(axis=1)
    return finite


def _system_nodes(nodes, nnode):
    """``nodes`` as an index array, refused unless it lists distinct PBD nodes in ``[0, nnode)``."""
    nodes = np.asarray(nodes)
    if (nodes.ndim != 1 or nodes.dtype.kind not in 'iu' or np.any(nodes < 0) or np.any(nodes >= nnode)
            or len(np.unique(nodes)) != len(nodes)):
        raise ValueError(f'pbd_mass_ports: nodes must be a 1-D integer array of distinct PBD node indices in '
                         f'[0, {nnode})')
    return nodes


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, mass, multiplier,
          history_valid, history_timestep, request, inflow_velocity, device, *, nodes, endpoints, rest_length,
          compliance, constraint_valid, node, minimum_mass, iterations):
    """Run pbd_mass_ports on the system of PBD nodes ``nodes``; returns the moved nodes, masses and history.

    ``nodes`` (N,) are distinct PBD nodes, the system's slots, all valid in every environment; the
    nodes the step state fixes are its locks, the same in every environment. ``endpoints`` (D, 2)
    and ``node`` (nenv, P) index system slots; ``rest_length`` and ``compliance`` (D,) are shared.
    The carried ``mass`` (nenv, N) is the stock of every slot, locks included, at or above
    ``minimum_mass``. After the call the inverse mass of a free slot is one over its new stock.

    Only the environments the advance stepped change. An environment with a non-finite system node
    position, velocity or inverse mass, a non-finite stock or multiplier, a non-finite request, a
    non-finite inflow velocity on a positive request, or a non-finite history timestep with live
    history keeps its state for the step; so does one whose results come out non-finite. One
    diverged environment or controller therefore never stops the others.
    """
    current = {'position': position, 'velocity': velocity, **node_arrays(inv_mass, valid), 'mass': mass,
               'multiplier': multiplier, 'history_valid': history_valid, 'history_timestep': history_timestep}
    if not enabled.any():
        return current
    nenv = len(position)
    nodes = _system_nodes(nodes, position.shape[1])
    if not valid[:, nodes].all():
        raise ValueError('pbd_mass_ports: every system node must be a valid PBD node')
    request, inflow_velocity = np.asarray(request), np.asarray(inflow_velocity)
    history_valid = np.asarray(history_valid)
    keep = _rows_finite(nenv, position[:, nodes], original_position[:, nodes], velocity[:, nodes],
                        inv_mass[:, nodes], mass, multiplier, request)
    if inflow_velocity.shape == (*request.shape, 3):
        keep &= _rows_finite(nenv, np.where((request > 0)[..., None], inflow_velocity, 0))
    timestep_ok = np.isfinite(np.asarray(history_timestep, dtype=float)).reshape(nenv)
    keep &= timestep_ok | ~history_valid.reshape(nenv, -1).any(axis=1)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return current
    locks = (inv_mass[:, nodes] == 0)[keep]
    if not (locks == locks[:1]).all():
        raise ValueError('pbd_mass_ports: the fixed system nodes differ between environments')
    lock = locks[0]
    step, start, carry, acceleration = continued(timestep, position, original_position)

    # The rows that are not stepped go in with finite stand-in values and no flow or history; their
    # results are dropped below, so a diverged row never reaches the operator's batch-wide checks.
    held = ~stepped
    floor = np.asarray(minimum_mass)
    clean = {'start': start[:, nodes], 'carry': carry[:, nodes], 'mass': np.array(mass, copy=True),
             'multiplier': np.array(multiplier, copy=True), 'history_valid': np.array(history_valid, copy=True),
             'history_timestep': np.array(history_timestep, copy=True), 'request': np.array(request, copy=True),
             'inflow_velocity': np.array(inflow_velocity, copy=True)}
    if held.any():
        for name in ('start', 'carry', 'multiplier', 'history_valid', 'request', 'inflow_velocity'):
            clean[name][held] = 0
        clean['mass'][held] = floor if floor.ndim == 0 else 1
        clean['history_timestep'][held] = step

    def dev(value):
        value = np.asarray(value)
        return on_device(device, value.astype(start.dtype) if value.dtype.kind == 'f' else value)

    # The operator reads only the binding's inverse masses, links and link parameters; its positions are
    # a finite stand-in so that no environment's state decides whether the binding can be built.
    first = dev(np.zeros((len(nodes), 3), start.dtype))
    binding = Binding(
        np.arange(len(nodes)), first, np.zeros_like(first), np.where(lock, 0, 1).astype(first.dtype),
        np.arange(len(endpoints)), endpoints, dev(rest_length), dev(compliance))
    state = BatchState(
        binding, dev(clean['start']), dev(clean['carry']), dev(clean['multiplier']), clean['history_valid'],
        dev(clean['history_timestep']))
    result = ops.run('pbd_mass_ports', state=state, mass=dev(clean['mass']), timestep=dev(step)[()],
                     acceleration=dev(acceleration[:, nodes]), iterations=iterations, node=node,
                     request=dev(clean['request']), inflow_velocity=dev(clean['inflow_velocity']),
                     minimum_mass=minimum_mass, constraint_valid=constraint_valid, device=device)
    stepped &= _rows_finite(nenv, result.state.position, result.state.velocity, result.mass, result.inv_mass,
                            result.state.multiplier, result.state.timestep)
    moved, sped, weights = position.copy(), velocity.copy(), inv_mass.copy()
    moved[:, nodes] = result.state.position
    sped[:, nodes] = result.state.velocity
    weights[:, nodes] = result.inv_mass
    return {'position': merge(stepped, position, moved), 'velocity': merge(stepped, velocity, sped),
            **node_arrays(merge(stepped, inv_mass, weights), valid), 'mass': merge(stepped, mass, result.mass),
            'multiplier': merge(stepped, multiplier, result.state.multiplier),
            'history_valid': merge(stepped, history_valid, result.state.history_valid),
            'history_timestep': merge(stepped, history_timestep, result.state.timestep)}
