"""Force-stage member ``actuator_winding_heat``: coupled windings of each drive with resistance rise and derating.

Constant ``windings`` (drives, width) names the actuator of each winding (distinct indices), as for
``drive_mutual_inductance``. The law actuator force of a winding's actuator is its terminal voltage. The
winding resistance rises with temperature (``reference_temperature``, ``temperature_coeff``), the current
limit falls from ``onset`` to zero at ``cutoff``, the coupled currents advance by backward Euler
(``inductance`` broadcasts to (drives, width, width)) and the copper heat warms the windings (``capacity``,
``conductance`` to ``ambient``, symmetric winding ``coupling``). The force of a winding's actuator becomes
``torque_constant * current``; actuators outside ``windings`` keep their force. State
``actuator_winding_heat_current`` and ``_temperature`` (drives, width; fed back on the next step; give the
starting temperature with ``Options(initial=...)``), ``_resistance``, ``_current_limit``, ``_copper_loss``
and ``_bad``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ('qvel',)
CONSTANTS = ('windings', 'resistance', 'inductance', 'emf_constant', 'torque_constant', 'current_limit',
             'reference_temperature', 'temperature_coeff', 'capacity', 'ambient', 'conductance', 'coupling',
             'onset', 'cutoff')
OPTIONAL = ('enabled',)


def state(constants):
    shape = np.shape(constants['windings'])
    return (('current', shape, 'real'), ('temperature', shape, 'real'), ('resistance', shape, 'real'),
            ('current_limit', shape, 'real'), ('copper_loss', shape, 'real'), ('bad', (1,), 'bool'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    windings = np.asarray(constants['windings'])
    if (windings.ndim != 2 or not windings.size or windings.dtype.kind not in 'iu'
            or np.unique(windings).size != windings.size or np.any((windings < 0) | (windings >= model.nu))):
        raise OptionsError('actuation Options.inserts: actuator_winding_heat needs windings as a (drives, width) '
                           'array of '
                           'distinct actuator indices')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too):
    # the thermal parameters and current_limit finite, broadcasting to (nenv, drives, width); capacity positive,
    # conductance, resistance and current_limit nonnegative, onset below cutoff; coupling (..., width, width)
    # symmetric, finite, nonnegative with zero diagonal; inductance (..., width, width) blocks
    name, shape, width = 'actuator_winding_heat', windings.shape, windings.shape[1]
    rules = {'capacity': dict(positive=True), 'conductance': dict(nonnegative=True),
             'resistance': dict(nonnegative=True), 'current_limit': dict(nonnegative=True)}
    for key in ('resistance', 'reference_temperature', 'temperature_coeff', 'capacity', 'ambient', 'conductance',
                'onset', 'cutoff', 'current_limit'):
        chain.constant(name, key, constants[key], shape, env=nenv, **rules.get(key, {}))
    chain.ordered(name, 'onset', constants['onset'], 'cutoff', constants['cutoff'], strict=True)
    for key in ('coupling', 'inductance'):
        if np.shape(constants[key])[-2:] != (width, width):
            chain.refuse(name, f'constant {key} must end in square ({width}, {width}) blocks, got shape '
                               f'{np.shape(constants[key])}')
    links = chain.constant(name, 'coupling', constants['coupling'], (*shape, width), env=nenv).astype(np.float32)
    if (np.any(links < 0) or np.any(links.diagonal(axis1=-2, axis2=-1))
            or not np.array_equal(links, links.swapaxes(-2, -1))):
        chain.refuse(name, f'constant coupling must be symmetric and nonnegative with a zero diagonal, got '
                           f'{constants["coupling"]!r}')


def apply(m, d, ctrl, force, state, *, windings, resistance, inductance, emf_constant, torque_constant,
          current_limit, device='reference', **thermal):
    candidate = force['actuator_force']
    windings = np.asarray(windings)
    result = ops.run('actuator_winding_heat', d.actuator_moment[:, windings], d.qvel, state['current'],
                     state['temperature'], candidate[:, windings], resistance, inductance, timestep(m, candidate.dtype),
                     emf_constant, torque_constant, current_limit, **thermal, device=device)
    after = candidate.copy()
    after[:, windings] = result.actuator_force
    return ({'actuator_force': after},
            {'current': result.current, 'temperature': result.temperature, 'resistance': result.resistance,
             'current_limit': result.current_limit, 'copper_loss': result.copper_loss, 'bad': result.bad_env})
