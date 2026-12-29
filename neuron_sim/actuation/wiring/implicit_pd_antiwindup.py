"""PD law ``implicit_pd_antiwindup``: coupled implicit joint PID with force limits and an anti-windup integral.

Every joint is a hinge or a slide. The law solves with the joint inertia ``M`` and the held load
(``qfrc_applied`` plus the joint loads of ordinary actuation), the bounded integral force held fixed
during the solve, and adds its clipped force to ``qfrc_actuator``. Constants ``integral_min``,
``integral_max``; optional ``backcalc``, ``conditional``, ``force_min``, ``force_max``. Inputs per degree
of freedom (``ImplicitPD(initial=...)`` and ``Solver.write``): ``implicit_pd_antiwindup_target_qpos``,
``_target_qvel``, ``_kp``, ``_kd``, ``_ki`` and ``_enabled`` (false: no force, the integral is held).
State ``implicit_pd_antiwindup_integral`` (carried from step to step), ``_force``, ``_unlimited_force``
and ``_saturated``. On the simulator the step runs the operator's kernel (built per degree-of-freedom count).
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain, pd_law

READS = ('M', 'qpos', 'qfrc_applied')
WRITES = ('qfrc_actuator',)
CONSTANTS = ('integral_min', 'integral_max')
OPTIONS = ('implicit_pd',)  # the Options fields a pd_law needs besides its own selection
OPTIONAL = ('backcalc', 'conditional', 'force_min', 'force_max')
INPUTS = ('target_qpos', 'target_qvel', 'kp', 'kd', 'ki', 'enabled')


def state(constants):
    return (*((field, ('nv',), 'real') for field in INPUTS[:5]), ('enabled', ('nv',), 'bool'),
            ('integral', ('nv',), 'real'), ('force', ('nv',), 'real'), ('unlimited_force', ('nv',), 'real'),
            ('saturated', ('nv',), 'bool'))


def check(model, constants, nenv=None):
    pd_law.joint_space(model, 'implicit_pd_antiwindup')
    # what the reference refuses at the step, refused here for every device (the kernel does not check them)
    name = 'implicit_pd_antiwindup'
    # each constant broadcasts to (nenv, nv), as the reference and the kernel's bind broadcast it
    shape = (model.nv,)
    chain.constant(name, 'backcalc', constants.get('backcalc', 0), shape, nonnegative=True, env=nenv)
    chain.bracket(name, 'force_min', chain.constant(name, 'force_min', constants.get('force_min', -np.inf), shape,
                                                    infinite=('+', '-'), env=nenv),
                  'force_max', chain.constant(name, 'force_max', constants.get('force_max', np.inf), shape,
                                              infinite=('+', '-'), env=nenv))
    low, high = (chain.constant(name, key, constants[key], shape, env=nenv) for key in ('integral_min', 'integral_max'))
    chain.bracket(name, 'integral_min', low, 'integral_max', high, zero=True)
    if 'conditional' in constants:
        chain.constant(name, 'conditional', chain.boolean(name, 'conditional', constants['conditional']), shape,
                       env=nenv)


@functools.cache
def _kernel(nv):
    from neuron_sim.actuation.pd.implicit_pd_antiwindup import kernel

    return kernel.build(nv=nv)


def _launch(device, *args, **options):
    """The operator's kernel on ``device`` (inputs packed by its ``bind``): the reference's result fields, (nenv,
    nv), reals in the step's precision."""
    from neuron_sim.actuation.pd.implicit_pd_antiwindup import kernel

    data = kernel.bind(*args, **options)
    built = _kernel(data.inertia.shape[1])
    result = ops.launch(built, device=device, **{name: getattr(data, name) for name in built.reads})
    dtype = args[1].dtype
    return types.SimpleNamespace(**{name: value.reshape(data.nenv, -1).astype(bool if name == 'saturated' else dtype)
                                    for name, value in result.items()})


def apply(m, d, state, *, integral_min, integral_max, device='reference', **optional):
    inputs = (pd_law.inertia(m, d), d.qpos, d.qvel, state['target_qpos'], state['target_qvel'], state['kp'],
              state['kd'], pd_law.held_load(d), pd_law.timestep(m, d), state['integral'], state['ki'], integral_min,
              integral_max)
    if device != 'reference':
        result = _launch(device, *inputs, enabled=np.asarray(state['enabled'], dtype=bool), **optional)
    else:
        result = ops.reference('implicit_pd_antiwindup')(*inputs, enabled=state['enabled'], **optional)
    return ({'qfrc_actuator': d.qfrc_actuator + result.actuator_force},
            {'integral': result.next_integral, 'force': result.actuator_force,
             'unlimited_force': result.unlimited_force, 'saturated': result.saturated})
