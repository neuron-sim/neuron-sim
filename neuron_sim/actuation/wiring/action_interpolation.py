"""Ctrl-stage member ``action_interpolation``: ramp the applied control toward the commanded one.

The working control is the target. ``action_interpolation_start`` and ``action_interpolation_end`` are
inputs per environment (``Options(initial=...)`` and ``Solver.write``), in simulation time: the ramp runs
over ``[start, end)`` and holds the target from ``end`` on (both zero: the target applies at once). A
changed target or interval starts a new segment from the control applied in the previous step, state
``action_interpolation_current`` (zero, or ``Options(initial=...)``, at the start). The segment anchor is
state as well (``origin``, ``target``, ``segment_start``, ``segment_end``, ``time``), and ``phase`` holds
the operator's BEFORE/ACTIVE/DONE code. Optional constant ``mode``: ``"linear"`` (default) or ``"smooth"``.
"""

from neuron_sim import ops
from neuron_sim.actuation.core.action_interpolation.reference import InterpolationHistory
from neuron_sim.actuation.wiring import chain

STAGE = 'ctrl'
READS = ('time',)
CONSTANTS = ()
OPTIONAL = ('mode',)
INPUTS = ('start', 'end')


def state(constants):
    return (('start', (1,), 'real'), ('end', (1,), 'real'), ('current', ('nu',), 'real'),
            ('origin', ('nu',), 'real'), ('target', ('nu',), 'real'), ('segment_start', (1,), 'real'),
            ('segment_end', (1,), 'real'), ('time', (1,), 'real'), ('phase', (1,), 'int'))


MODES = ('linear', 'smooth')


def check(model, constants):
    """Refuse a ``mode`` other than ``'linear'`` or ``'smooth'`` when the step is declared."""
    mode = constants.get('mode', 'linear')
    if not isinstance(mode, str) or mode not in MODES:
        chain.refuse('action_interpolation', f"constant mode must be 'linear' or 'smooth', got {mode!r}")


def apply(m, d, ctrl, force, state, *, mode='linear', device='reference'):
    dtype = ctrl.dtype
    history = InterpolationHistory(state['origin'], state['target'], state['segment_start'][:, 0],
                                   state['segment_end'][:, 0], state['time'][:, 0])
    result = ops.run('action_interpolation', state['current'], ctrl, d.time.astype(dtype, copy=False),
                     state['start'][:, 0], state['end'][:, 0], mode=mode, history=history, device=device)
    kept = result.history
    return {'ctrl': result.ctrl}, {'current': result.ctrl, 'origin': kept.origin, 'target': kept.target,
                                   'segment_start': kept.start, 'segment_end': kept.end, 'time': kept.time,
                                   'phase': result.phase}
