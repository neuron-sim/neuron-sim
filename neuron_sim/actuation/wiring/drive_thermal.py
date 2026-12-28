"""Force-stage member ``drive_thermal``: lumped actuator temperature with linear force derating.

State ``drive_thermal_temperature`` (give the starting temperature with ``Options(initial=...)``) and
``drive_thermal_heat``, the heat generated in the last step.

Optional constant ``enabled`` (scalar, (nu,) or (nenv, nu) bool, default True) marks the actuators the
stage covers. A disabled slot passes its force through unbounded, holds its temperature and makes no heat.
The tables of ``sim.tool('scene_drive_thermal')`` fit this insert as they are: give their ``inputs``
fields ``lower`` .. ``cutoff`` and ``inputs.enabled`` as constants, so actuators without a thermal record
keep their force, and ``inputs.temperature`` as
``Options(initial={'drive_thermal_temperature': ...})``.
"""

import numpy as np

from neuron_sim.actuation.wiring import chain

STAGE = 'force'
READS = ()
CONSTANTS = ('lower', 'upper', 'ambient', 'capacity', 'conductance', 'loss_coeff', 'onset', 'cutoff')
OPTIONAL = ('enabled',)


def state(constants):
    return (('temperature', ('nu',), 'real'), ('heat', ('nu',), 'real'))


def check(model, constants, nenv=None):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant; each finite
    and scalar, per actuator or per environment: ``lower <= 0 <= upper``, ``onset`` below ``cutoff``,
    ``capacity`` positive, ``conductance`` and ``loss_coeff`` nonnegative."""
    name = 'drive_thermal'
    values = {key: chain.constant(name, key, constants[key], (model.nu,), positive=key == 'capacity',
                                  nonnegative=key in ('conductance', 'loss_coeff'), env=nenv) for key in CONSTANTS}
    if np.any(values['lower'] > 0) or np.any(values['upper'] < 0):
        chain.refuse(name, f'constants lower and upper must contain zero, got lower={constants["lower"]!r}, '
                           f'upper={constants["upper"]!r}')
    chain.ordered(name, 'onset', values['onset'], 'cutoff', values['cutoff'], strict=True)


def apply(m, d, ctrl, force, state, *, lower, upper, ambient, capacity, conductance, loss_coeff, onset, cutoff,
          enabled=True, device='reference'):
    candidate = force['actuator_force']
    result = chain.run(
        'drive_thermal', state['temperature'], candidate, np.asarray(m.opt.timestep, dtype=candidate.dtype),
        lower, upper, ambient, capacity, conductance, loss_coeff, onset, cutoff,
        enabled=np.asarray(enabled, dtype=bool), device=device)
    return {'actuator_force': result.actuator_force}, {'temperature': result.temperature, 'heat': result.heat}
