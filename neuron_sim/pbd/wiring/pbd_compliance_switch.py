"""Per-edge material switch policies over the frame history as the frame-mode PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.wiring.common import nodes, on_device, stepped


def advance(state, rows, inputs, carried, device):
    """Run pbd_compliance_switch on the bound frame step state; returns the committed state.

    The carried ``switch_compliance`` (nenv, D) is the distance material of this step and
    ``switch_policy`` (nenv, D) the policy of each row: 0 keeps the force of the previous frame in
    the new material, 1 solves it cold, 2 neither solves nor records it. The step state's history is
    the operator's history; for kept rows the committed state records the history material as the
    operator re-expresses it (the new material), so the commit checks the operator's warm start.
    """
    plan, data = state.plan, dict(state.data)
    dtype = data['position'].dtype
    endpoints = plan.endpoints('distance')
    compliance = np.asarray(carried['switch_compliance'], dtype)
    policy = np.asarray(carried['switch_policy'], np.int64)
    history = None
    active = data['history_valid']
    if active.any():
        record = ops.locate('pbd_frame_history', 'static').FrameHistory
        duration = data['history_timestep'][active.any(axis=1)][0]
        history = record(duration, data['distance_id'], endpoints, on_device(device, data['distance_rest']),
                         on_device(device, data['history_compliance']), active,
                         on_device(device, data['history_multiplier']))
    keep = (active & data['distance_valid'] & (policy == ops.locate('pbd_compliance_switch', 'static').KEEP_FORCE)
            & data['valid'][:, endpoints].all(axis=-1))
    material = data['history_compliance'].copy()
    material[keep] = compliance[keep]
    data.update(distance_compliance=compliance.copy(), history_compliance=material)
    state = ports.StepState(plan, data)
    result = ops.run('pbd_compliance_switch', device=device, **nodes(state, device),
                     rest_length=on_device(device, data['distance_rest']), compliance=on_device(device, compliance),
                     endpoints=endpoints, constraint_valid=data['distance_valid'], iterations=plan.iterations,
                     constraint_id=data['distance_id'], policy=policy, history=history)
    output = ports.commit(state, stepped(state, predicted_position=result.predicted_position,
                                         position=result.position, velocity=result.velocity,
                                         claimed_slot=result.claimed_slot,
                                         initial_multiplier=result.initial_multiplier, history=result.history))
    return output, {}
