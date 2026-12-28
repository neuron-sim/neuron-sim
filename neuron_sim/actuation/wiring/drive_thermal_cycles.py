"""Force-stage member ``drive_thermal_cycles``: thermal excursion wear that derates the current limit.

Input ``drive_thermal_cycles_temperature`` (degrees Celsius per actuator, ``Options(initial=...)`` and
``Solver.write``) is the winding temperature sample of the step. Each change of direction closes one
excursion; ``damage_curve`` (range, damage per excursion) accumulates wear and ``current_curve``
(cumulative damage, current ratio) gives the fraction of the nominal current limit left. The force of
each actuator is clipped to ``torque_constant * current_limit`` times that ratio. State
``drive_thermal_cycles_initialized`` (false until the first sample, so the zero initial state is a fresh
drive), ``_sample``, ``_trend``, ``_turning_point``, ``_reversals`` and ``_damage`` are fed back on the next
step; ``_current_ratio`` and ``_reversal`` report the step. On the simulator the step runs the operator's kernel
(built per actuator count and curve knot counts).
"""

import functools
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_thermal_cycles.reference import CycleHistory
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.motor_current import parameters

STAGE = 'force'
READS = ()
CONSTANTS = ('damage_curve', 'current_curve', 'current_limit', 'torque_constant')
OPTIONAL = ('enabled',)
INPUTS = ('temperature',)


def state(constants):
    return (('temperature', ('nu',), 'real'), ('initialized', ('nu',), 'bool'), ('sample', ('nu',), 'real'),
            ('trend', ('nu',), 'int'), ('turning_point', ('nu',), 'real'), ('reversals', ('nu',), 'int'),
            ('damage', ('nu',), 'real'), ('current_ratio', ('nu',), 'real'), ('reversal', ('nu',), 'bool'))


def check_curve(name, key, value, *, capacity):
    """Refuse a (k, 2) curve the operator refuses: k >= 2 finite pairs, inputs strictly increasing from zero;
    damage nondecreasing from zero, or (``capacity``) current ratios nonincreasing in [0, 1]."""
    try:
        curve = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        chain.refuse(name, f'constant {key} must be a float array of (input, output) pairs, got {value!r}')
    if curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 2:
        chain.refuse(name, f'constant {key} must be at least two (input, output) pairs, shape (k, 2), '
                           f'got shape {curve.shape}')
    chain.constant(name, key, curve, curve.shape, env=False)
    knots, levels = curve.T
    if knots[0] != 0:
        chain.refuse(name, f'constant {key} inputs must start at zero, got {knots[0]!r}')
    chain.increasing(name, f'{key} inputs', knots)
    if capacity:
        if np.any(np.diff(levels) > 0) or levels[0] > 1 or levels[-1] < 0:
            chain.refuse(name, f'constant {key} current ratios must be nonincreasing in [0, 1]')
    elif levels[0] != 0 or np.any(np.diff(levels) < 0):
        chain.refuse(name, f'constant {key} damage must be nondecreasing from zero')


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared, naming the constant:
    ``damage_curve`` and ``current_curve`` as the operator requires (``check_curve``); ``current_limit``
    finite and nonnegative and ``torque_constant`` finite, each scalar or per actuator (no environment axis).
    The operator never sees the last two, so without this a bad value would give wrong forces silently."""
    check_curve('drive_thermal_cycles', 'damage_curve', constants['damage_curve'], capacity=False)
    check_curve('drive_thermal_cycles', 'current_curve', constants['current_curve'], capacity=True)
    chain.constant('drive_thermal_cycles', 'current_limit', constants['current_limit'], (model.nu,),
                   nonnegative=True, env=False)
    chain.constant('drive_thermal_cycles', 'torque_constant', constants['torque_constant'], (model.nu,), env=False)


@functools.cache
def _kernel(nu, damage_knots, current_knots):
    from neuron_sim.actuation.drives.drive_thermal_cycles import kernel

    return kernel.build(nu=nu, damage_knots=damage_knots, current_knots=current_knots)


def _launch(device, temperature, damage_curve, current_curve, previous, enabled):
    """The operator's kernel on ``device``, its outputs as the reference's result (floats in the step's precision)."""
    from neuron_sim.actuation.drives.drive_thermal_cycles import kernel

    damage_curve, current_curve = np.asarray(damage_curve), np.asarray(current_curve)
    fields = kernel.pack(temperature.astype(np.float32, copy=False), damage_curve, current_curve, previous,
                         enabled=enabled)
    built = _kernel(temperature.shape[1], len(damage_curve), len(current_curve))
    result = ops.launch(built, device=device, **{name: getattr(fields, name) for name in built.reads})
    # one batch of every environment, (nenv, 1, rows, width) like the tiles unpack takes
    result = kernel.unpack([tuple(result[name][:, None] for name in built.writes)], fields.nenv)
    result = {key: value.astype(temperature.dtype) if value.dtype == np.float32 else value
              for key, value in result.items()}
    history = CycleHistory(*(result[name] for name in CycleHistory._fields))
    return types.SimpleNamespace(current_ratio=result['current_ratio'], reversal=result['reversal'], history=history)


def apply(m, d, ctrl, force, state, *, damage_curve, current_curve, current_limit, torque_constant, enabled=True,
          device='reference'):
    candidate = force['actuator_force']
    dtype, nu = candidate.dtype, candidate.shape[1]
    previous = CycleHistory(state['initialized'], state['sample'], state['trend'].astype(np.int8),
                            state['turning_point'], state['reversals'].astype(np.int64), state['damage'])
    enabled = np.asarray(enabled, dtype=bool)
    if device != 'reference':
        result = _launch(device, state['temperature'], damage_curve, current_curve, previous, enabled)
    else:
        result = ops.reference('drive_thermal_cycles')(state['temperature'], damage_curve, current_curve, previous,
                                                       enabled=enabled)
    current_limit, torque_constant = parameters(dtype, (nu,), current_limit, torque_constant)
    limit = np.abs(torque_constant) * current_limit * result.current_ratio
    history = result.history
    return ({'actuator_force': np.clip(candidate, -limit, limit)},
            {'initialized': history.initialized, 'sample': history.temperature, 'trend': history.trend,
             'turning_point': history.turning_point, 'reversals': history.reversals, 'damage': history.damage,
             'current_ratio': result.current_ratio, 'reversal': result.reversal})
