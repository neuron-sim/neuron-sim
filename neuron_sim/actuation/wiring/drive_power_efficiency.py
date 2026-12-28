"""Force-stage member ``drive_power_efficiency``: direction-dependent transmission efficiency.

State ``drive_power_efficiency_loss_power`` holds the power lost per actuator in the last step.
"""

from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('drive_efficiency', 'regen_efficiency')


def state(constants):
    return (('loss_power', ('nu',), 'real'),)


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant:
    ``drive_efficiency`` and ``regen_efficiency`` in (0, 1] and not zero in float32, scalar, per actuator or per
    environment."""
    for key in CONSTANTS:
        chain.fraction('drive_power_efficiency', key, constants[key], (model.nu,), env=nenv)


def apply(m, d, ctrl, force, state, *, drive_efficiency, regen_efficiency, device='reference'):
    result = chain.run('drive_power_efficiency', d.actuator_moment, d.qvel, force['actuator_force'],
                       drive_efficiency, regen_efficiency, device=device)
    return {'actuator_force': result.actuator_force}, {'loss_power': result.loss_power}
