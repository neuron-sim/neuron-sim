"""Force-stage member ``drive_branch_fallback``: parallel drive branches sharing each actuator's torque.

Every actuator, or those listed in optional ``actuators`` (the others keep their force), is driven by
``branches`` parallel branches. The law force is the request; it is shared by ``weight`` among the online
branches within ``positive_capacity`` / ``negative_capacity`` (magnitudes, broadcast to (axes, branches)),
and the sum of the branch torques replaces the law force. Input ``drive_branch_fallback_failed`` (axes,
branches; ``Options(initial=...)`` and ``Solver.write``; false: available) drops a branch; a branch that
comes back recovers by optional ``recovery_step`` per step, its capacity and weight scaled by that
fraction. State ``drive_branch_fallback_lost`` (axes, branches; one minus the recovered fraction; zero:
fully online) is fed back on the next step; ``_branch_torque`` and ``_unmet`` (request minus delivered
torque, per axis) report the step.
"""

import numpy as np

from neuron_sim import ops

STAGE = 'force'
READS = ()
CONSTANTS = ('branches', 'positive_capacity', 'negative_capacity', 'weight')
OPTIONAL = ('actuators', 'recovery_step')
INPUTS = ('failed',)


def _axes(constants):
    actuators = constants.get('actuators')
    return 'nu' if actuators is None else len(np.asarray(actuators))


def state(constants):
    axes, branches = _axes(constants), int(constants['branches'])
    return (('failed', (axes, branches), 'bool'), ('lost', (axes, branches), 'real'),
            ('branch_torque', (axes, branches), 'real'), ('unmet', (axes,), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    branches = constants['branches']
    actuators = constants.get('actuators')
    if isinstance(branches, bool) or not isinstance(branches, (int, np.integer)) or branches < 1:
        raise OptionsError('actuation Options.inserts: drive_branch_fallback needs a positive integer number of '
                           'branches')
    if actuators is not None:
        index = np.asarray(actuators)
        if (index.ndim != 1 or index.dtype.kind not in 'iu' or np.any(index < 0) or np.any(index >= model.nu)
                or np.unique(index).size != index.size):
            raise OptionsError('actuation Options.inserts: drive_branch_fallback needs actuators as distinct actuator '
                               'indices')


def apply(m, d, ctrl, force, state, *, branches, positive_capacity, negative_capacity, weight, actuators=None,
          recovery_step=1., device='reference'):
    candidate = force['actuator_force']
    index = np.arange(candidate.shape[1]) if actuators is None else np.asarray(actuators)
    result = ops.run('drive_branch_fallback', candidate[:, index], ~state['failed'], positive_capacity,
                     negative_capacity, weight, recovery=1 - state['lost'], recovery_step=recovery_step, device=device)
    after = candidate.copy()
    after[:, index] = result.shaft_torque
    return ({'actuator_force': after},
            {'lost': 1 - result.recovery, 'branch_torque': result.branch_torque, 'unmet': result.unmet})
