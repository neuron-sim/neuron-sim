"""Distance and tetrahedron-volume groups projected on their own clocks as the mixed-mode PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.wiring.common import mixed_ports, nodes, on_device, stepped

HISTORY = ('rate_id', 'rate_rest', 'rate_scale', 'rate_multiplier')


def _groups(state, rows, inputs):
    """The plan's distance rows, then the volume group of ``inputs`` when given, as rate groups."""
    plan, data = state.plan, state.data
    group = ops.locate('pbd_multirate', 'static').RateGroup
    dtype = data['position'].dtype
    period, phase = tuple(inputs['period']), tuple(inputs['phase'])
    groups = [group(plan.endpoints('distance'), data['distance_rest'], data['distance_compliance'],
                    data['distance_id'], data['distance_valid'], int(period[0]), int(phase[0]))]
    if 'volume_endpoints' in inputs:
        groups.append(group(np.asarray(inputs['volume_endpoints']), np.asarray(inputs['volume_rest'], dtype)[rows],
                            np.asarray(inputs['volume_compliance'], dtype)[rows],
                            np.asarray(inputs['volume_id'], np.int64)[rows],
                            np.asarray(inputs['volume_valid'], bool)[rows], int(period[1]), int(phase[1])))
    return groups


def _reference(state, groups, iterations, carried):
    """The reference keeps one clock per group for its whole batch: run it once per distinct clock."""
    data = state.data
    history = ops.reference('pbd_multirate', 'RateHistory')
    offsets = np.cumsum([0, *(len(group.endpoints) for group in groups)])
    tick, elapsed = carried['rate_tick'], carried['rate_elapsed']
    clocks = {}
    for row in range(len(tick)):
        clocks.setdefault((tuple(tick[row]), tuple(elapsed[row])), []).append(row)
    out = dict(predicted_position=np.empty_like(data['position']), position=np.empty_like(data['position']),
               velocity=np.empty_like(data['velocity']), rate_tick=np.empty_like(tick),
               rate_elapsed=np.empty_like(elapsed), **{name: np.empty_like(carried[name]) for name in HISTORY})
    for subset in clocks.values():
        subset = np.asarray(subset)
        part = [group._replace(rest=group.rest[subset], compliance=group.compliance[subset],
                               constraint_id=group.constraint_id[subset], valid=group.valid[subset])
                for group in groups]
        previous = tuple(
            history(int(tick[subset[0], index]), elapsed.dtype.type(elapsed[subset[0], index]), group.endpoints,
                    carried['rate_id'][subset, start:stop].astype(np.int64), carried['rate_rest'][subset, start:stop],
                    carried['rate_scale'][subset, start:stop], carried['rate_multiplier'][subset, start:stop])
            for index, (group, start, stop) in enumerate(zip(groups, offsets[:-1], offsets[1:], strict=True)))
        result = ops.run('pbd_multirate', timestep=data['timestep'][0],
                         **{name: data[name][subset] for name in ('position', 'velocity', 'acceleration',
                                                                  'inv_mass', 'valid')},
                         groups=tuple(part), iterations=iterations, previous=previous)
        for name in ('predicted_position', 'position', 'velocity'):
            out[name][subset] = getattr(result, name)
        for index, (record, start, stop) in enumerate(zip(result.history, offsets[:-1], offsets[1:], strict=True)):
            out['rate_tick'][subset, index] = record.tick
            out['rate_elapsed'][subset, index] = record.elapsed
            for name, key in zip(HISTORY, ('constraint_id', 'rest', 'scale', 'multiplier'), strict=True):
                out[name][subset, start:stop] = getattr(record, key)
    return out


def _launch(state, groups, iterations, carried, device):
    """The kernel of pbd_multirate on the batch, with one clock per environment and group."""
    data = state.data
    count, particles = data['valid'].shape
    kernel = ops.build('pbd_multirate', [group.endpoints for group in groups], particles, iterations)

    def joined(key):
        return np.concatenate([getattr(group, key) for group in groups], axis=1)

    def every(key):
        return np.tile(np.array([getattr(group, key) for group in groups], np.int32), (count, 1))

    padded = np.concatenate([np.pad(group.endpoints, ((0, 0), (0, 4 - group.endpoints.shape[1])),
                                    constant_values=-1) for group in groups]).astype(np.int32)
    available = nodes(state, device)
    available.update(
        timestep=np.full((count, 1), data['timestep'][0], np.float32), valid=data['valid'].astype(np.int32),
        period=every('period'), phase=every('phase'), enabled=every('enabled'), reset=every('reset'),
        old_tick=carried['rate_tick'].astype(np.int32), old_elapsed=on_device(device, carried['rate_elapsed']),
        rest=on_device(device, joined('rest')), compliance=on_device(device, joined('compliance')),
        constraint_id=joined('constraint_id').astype(np.int32), slot_valid=joined('valid').astype(np.int32),
        old_endpoints=np.broadcast_to(padded, (count, *padded.shape)).copy(),
        old_id=carried['rate_id'].astype(np.int32), old_rest=on_device(device, carried['rate_rest']),
        old_scale=on_device(device, carried['rate_scale']),
        old_multiplier=on_device(device, carried['rate_multiplier']))
    out = ops.launch(kernel, device=device, **{name: available[name] for name in kernel.reads})
    flat = {name: value[..., 0] if value.shape[-1] == 1 else value for name, value in out.items()}
    result = dict(predicted_position=flat['predicted_position'], position=flat['projected_position'],
                  velocity=flat['recovered_velocity'])
    for name, key in (('rate_tick', 'tick'), ('rate_elapsed', 'elapsed'), ('rate_id', 'bound_id'),
                      ('rate_rest', 'bound_rest'), ('rate_scale', 'scale'), ('rate_multiplier', 'multiplier')):
        if key in flat:
            result[name] = flat[key]
    return result


def advance(state, rows, inputs, carried, device):
    """Run pbd_multirate on the bound step state; returns the committed state and the new group history.

    ``inputs`` holds ``iterations``, ``period`` and ``phase`` (one per group: distance, then volume)
    and optionally the volume group ``volume_endpoints`` (V, 4), ``volume_rest``,
    ``volume_compliance``, ``volume_id``, ``volume_valid`` (nenv, V). The carried ``rate_tick``,
    ``rate_elapsed`` (nenv, groups) and ``rate_id``, ``rate_rest``, ``rate_scale``,
    ``rate_multiplier`` (nenv, D + V) are the history; zeros with ids -1 are no history. The distance
    group's multipliers are the step's distance multipliers.
    """
    groups = _groups(state, rows, inputs)
    iterations = inputs['iterations']
    if device == 'reference':
        result = _reference(state, groups, iterations, carried)
    else:
        result = _launch(state, groups, iterations, carried, device)
    split = len(state.plan.distance)
    multiplier = {'distance': result.get('rate_multiplier', carried['rate_multiplier'])[:, :split]}
    output = ports.commit(state, stepped(state, predicted_position=result['predicted_position'],
                                         position=result['position'], velocity=result['velocity'],
                                         **mixed_ports(state, multiplier)))
    return output, {name: result[name] for name in ('rate_tick', 'rate_elapsed', *HISTORY) if name in result}
