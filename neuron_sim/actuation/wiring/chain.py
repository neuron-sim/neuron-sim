"""The actuation drive chain: in-step operators around the drive law, selected by ``Options``.

``Options(drive=<law>)`` and ``Options(inserts=(...))`` declare one step extension, ``actuation_chain``,
that replaces the ``actuation`` segment. Each step it runs, on the host:

1. ctrl stage: every ``ctrl`` member, in the order given, turns a working copy of ``ctrl`` into the
   conditioned control. ``ctrl`` itself is never written, so the user's command stays the target.
   First the working copy gets the bad-control guard of ordinary actuation (``guarded_ctrl``): an
   environment with a non-finite control, or one above 1e10 in magnitude after ctrlrange clamping, gets
   zero control in every channel.
2. law: the selected drive law, or the standard ``actuation`` operator on the conditioned control.
3. force stage: every ``force`` member, in the order given, replaces ``actuator_force``. After each
   member the chain sends the new force through the law's transmission again (``transmit`` below), so
   the tendon and joint force limits and the gravity compensation of the model hold for the final
   force. Every law of the package has ``transmit``; a law without it would get ``actuator_moment^T``
   times the change added to its ``qfrc_actuator`` instead.

One environment whose state has diverged does not stop the others, and gets the same result on every device
(:func:`per_environment`). Before the members run, the chain looks for environments with a NaN or an infinity in a
field it reads (``ctrl`` aside, which the guard above handles); after each member, before each force-stage member and
after the last transmission, for environments where an output, an updated state or the force handed on is not
finite. Such an environment is refused: it
keeps its member state, and gets the standard ``actuation`` operator's outputs on its guarded control. The members
run on the other environments only (the refused ones replaced by a finite environment's fields, ``copy_rows``, and
their results thrown away), so no member, reference or kernel, ever receives a non-finite batch value. The
non-finite value stays in its own row, as it does without a chain. The rule is the chain's, on the host, on cpu,
simulator and trainium alike, so the refused environment is not left to what each member's reference or kernel does
with a NaN (refuse the batch, clip it, compare with it). A member that still refuses a finite batch (``ValueError``,
which includes ``numpy.linalg.LinAlgError``, or ``ArithmeticError``: a value out of its range) refuses the step, as
before.

The drive laws send their own force through the same transmission as ordinary actuation
(``actuation_transmit`` with ``forcerange=True``): actuators in groups turned off by
``opt.disableactuator`` give no force, and the actuators' ``forcerange``, the tendon and joint
``actfrcrange`` and gravity compensation apply as they do without a law.

A member is a module ``neuron_sim.actuation.wiring.<operator>`` with:

STAGE        ``'ctrl'``, ``'law'`` or ``'force'``.
READS        simulation fields it reads beyond the ports of ``actuation``.
WRITES       (laws) the simulation fields the law produces.
CONSTANTS    constants it requires from ``ops.Use(<operator>, ...)``.
OPTIONAL     (optional) constants it accepts without requiring them.
state        ``state(constants)`` returns its state as ``(field, shape, kind)`` items, declared as
             ``<operator>_<field>``; the initial arrays come from ``Options(initial=...)``.
INPUTS       (optional) its state fields that it only reads; ``Solver.write`` sets them.
INFINITE     (optional) its state fields that may hold an infinity on purpose (the time of a sample that never
             came); the rule for a diverged environment below refuses only a NaN there.
check        (optional) ``check(model, constants)`` refuses a model or constants it cannot run on, when
             the step is declared; a check that also takes the keywords ``nenv`` and ``dtype`` gets the
             Sim's batch size and precision.
apply        ``apply(m, d, ctrl, force, state, **constants)`` returns ``(outputs, state)``: ``outputs``
             holds ``ctrl`` (ctrl stage), the law's ``WRITES`` (law) or ``actuator_force`` (force
             stage); ``state`` holds its updated state fields by short name. An ``apply`` with a
             ``device`` parameter also receives the Sim's device (``"reference"`` or ``"sim"``) and runs
             its operator there (``ops.run(..., device=device)``): the kernel on the simulator.
transmit     (laws) ``transmit(m, d, force, **constants)`` returns ``(actuator_force,
             qfrc_actuator)``: the law's transmission of a replaced (nenv, nu) actuator force, with the
             model's tendon and joint force limits and gravity compensation; ``forcerange`` is not
             applied to an inserted force. A ``transmit`` with a ``device`` parameter receives the Sim's device as
             ``apply`` does. With no law the chain uses the ``transmit`` entry of
             the ``actuation`` operator. Law state keeps the values of the law's own force.

The chain runs on the host on every device, at its place in the step. On ``"simulator"`` the step calls it
between the simulator's kernels. On ``"trainium"`` the step is a sequence of launches with the host between
them: the chain's reads are copied from the resident batch, and its writes are copied back before the next
launch (``plan.Implementation.host_trainium``). On both devices each member that has a device entry launches
its operator's kernel; the standard ``actuation`` operator (no law, and the rows a refused batch leaves to it)
runs its segment kernel (``actuation_segment``); and ``transmit`` runs the ``transmit`` kernel of the
``actuation`` operator (``actuation_transmit``).
"""

import dataclasses
import inspect
import types

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.core.actuation.static import BINDING as ACTUATION
from neuron_sim.actuation.core.actuation.static import tables as actuation_tables
from neuron_sim.runtime import layout, plan, step_extension
from neuron_sim.types import Binding, DisableBit

SEGMENT = 'actuation_chain'
STAGES = ('ctrl', 'law', 'force')


def option_field(name):
    """The actuation ``Options`` field that selects the operator ``name``: ``'drive'``, ``'inserts'``,
    ``'pd_law'`` (``Solver.OPTION_GLUE``), else ``'terms'``; the messages of refused values start with it."""
    from neuron_sim.actuation import solver   # imported when a value is refused: the solver imports this module

    for field, table in solver.Solver.OPTION_GLUE.items():
        if name in table:
            return field
    return 'terms'


def activation_slots(model, name):
    """Refuse a model whose actuators do not each own exactly one activation slot (laws that write ``act``)."""
    if (model.na != model.nu or np.any(model.actuator_actnum != 1)
            or sorted(int(address) for address in model.actuator_actadr) != list(range(model.na))):
        from neuron_sim.errors import OptionsError, options_label

        raise OptionsError(f'{options_label("actuation", option_field(name))}: {name} needs one activation slot '
                           'per actuator (give every actuator dynamics with one state)')


def standard_actuators(model, name):
    """Refuse a model whose actuators the standard transmission cannot take (laws that use ``forcerange``).

    The law ``name`` sends its force through ``actuation_transmit``, which supports the actuator types of
    ordinary actuation only. Raises ``ns.errors.UnsupportedModelError`` when the model is attached, not at
    the first step.
    """
    try:
        actuation_tables(model)
    except NotImplementedError as error:
        from neuron_sim.errors import UnsupportedModelError
        raise UnsupportedModelError(f'actuation: {name} sends its force through the standard actuator '
                                    f'transmission, which does not support {error}') from error


def bounds(limited, ranges, dtype):
    """Per-actuator (nu, 2) bounds: the model's range where limited, else the widest finite range of dtype."""
    wide = np.finfo(dtype).max
    return np.where(np.asarray(limited, dtype=bool)[:, None], ranges, np.array([-wide, wide])).astype(dtype)


def per_actuator(value, nu, dtype):
    """A scalar or (nu,) constant as a (nu,) array of dtype."""
    return np.array(np.broadcast_to(np.asarray(value, dtype=dtype), (nu,)))


def refuse(name, message):
    """Raise ``ns.errors.OptionsError`` for the operator ``name``: ``actuation Options.<field>: <name> <message>``,
    ``<field>`` the ``Options`` field that selects it (:func:`option_field`)."""
    from neuron_sim.errors import OptionsError, options_label

    raise OptionsError(f'{options_label("actuation", option_field(name))}: {name} {message}')


def _fit(name, key, given, shape, env):
    """Refuse a value shape ``given`` that does not broadcast to ``shape`` (see ``constant`` for ``env``)."""
    shape = tuple(shape)
    core = given
    if env is not False and len(given) == len(shape) + 1:
        core = given[1:]
        if env is not None and env is not True and given[0] not in (1, env):
            refuse(name, f'constant {key} has a leading environment axis of length {given[0]}, but the Sim has '
                         f'{env} environments')
    try:
        fits = len(core) <= len(shape) and np.broadcast_shapes(core, shape) == shape
    except ValueError:
        fits = False
    if not fits:
        if env is False:
            refuse(name, f'constant {key} must be a scalar or broadcast to {shape} (no environment axis), '
                         f'got shape {given}')
        refuse(name, f'constant {key} must be a scalar or broadcast to {shape}, got shape {given}')


def constant(name, key, value, shape, *, nonnegative=False, positive=False, infinite=(), env=None):
    """Constant ``key`` of the operator ``name``, checked when the step is declared; a float64 array.

    ``value`` must convert to float and broadcast to ``shape`` (``(nu,)`` for per-actuator constants); its
    values must be finite also in float32, the precision of a float32 Sim (a value such as 1e39 overflows
    there). ``infinite`` names the signs that may stay infinite (``'+'``, ``'-'``), ``nonnegative`` refuses
    values below zero and ``positive`` values that are not above zero in float32. ``env`` says whether one
    leading environment axis is allowed: None allows one of any length, False allows none (for constants the
    insert broadcasts to ``shape`` only) and an integer, the Sim's number of environments, allows one of that
    length or of length 1. Refused values raise ``ns.errors.OptionsError`` naming the operator, the constant
    and the value, so a bad constant fails at ``Sim.attach``, not at the first step.
    """
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        refuse(name, f'constant {key} must be a float or float array, got {value!r}')
    _fit(name, key, array.shape, shape, env)
    with np.errstate(over='ignore'):
        narrow = array.astype(np.float32)
    allowed = ((narrow > 0) & ('+' in infinite)) | ((narrow < 0) & ('-' in infinite))
    bad = np.isnan(array) | (np.isinf(narrow) & ~allowed)
    if positive:
        bad |= ~(narrow > 0)
    elif nonnegative:
        bad |= array < 0
    if bad.any():
        rule = 'finite and positive' if positive else 'finite and nonnegative' if nonnegative else 'finite'
        refuse(name, f'constant {key} must be {rule} in float32, got {array[bad].flat[0]!r}')
    return array


def values(name, key, value, *, nonnegative=False, positive=False, infinite=()):
    """Constant ``key`` of any shape, its values checked as ``constant`` checks them (finite in float32, the sign
    rule, ``infinite``): for constants whose shape the operator's own broadcasting fixes. A float64 array."""
    return constant(name, key, value, np.shape(value), nonnegative=nonnegative, positive=positive, infinite=infinite)


def boolean(name, key, value):
    """Refuse a mask constant ``key`` that is not boolean (the references refuse an integer mask at the step)."""
    if np.asarray(value).dtype != np.bool_:
        refuse(name, f'constant {key} must be a boolean mask, got dtype {np.asarray(value).dtype}')
    return np.asarray(value)


def count(name, key, value):
    """Refuse a count constant ``key`` that is not a positive integer (a bool is not one)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        refuse(name, f'constant {key} must be a positive integer, got {value!r}')
    return int(value)


def bracket(name, low_key, low, high_key, high, *, zero=False, feasible=False):
    """Refuse ``low`` above ``high`` anywhere, NaN on either side included (the references compare ``low <= high``);
    with ``zero`` also a ``low`` above zero or a ``high`` below it; with ``feasible`` also an interval without a finite
    point (``low`` +inf or ``high`` -inf)."""
    try:
        low, high = np.broadcast_arrays(np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
    except ValueError:
        refuse(name, f'constants {low_key} and {high_key} do not broadcast together')
    bad = ~(low <= high)
    if zero:
        bad |= ~(low <= 0) | ~(high >= 0)
    if feasible:
        bad |= ~(low < np.inf) | ~(high > -np.inf)
    if np.any(bad):
        rule = f'{low_key} <= 0 <= {high_key}' if zero else f'{low_key} <= {high_key}'
        rule += ' with a finite feasible point' if feasible else ''
        refuse(name, f'constants must satisfy {rule}, got {low_key}={low[bad].flat[0]!r}, '
                     f'{high_key}={high[bad].flat[0]!r}')


def fraction(name, key, value, shape, *, env=None):
    """Constant ``key`` as ``constant`` does, with every value in (0, 1] and not zero in float32 (efficiencies)."""
    array = constant(name, key, value, shape, positive=True, env=env)
    if np.any(array > 1):
        refuse(name, f'constant {key} must lie in (0, 1], got {array[array > 1].flat[0]!r}')
    return array


def ordered(name, low_key, low, high_key, high, *, strict=False):
    """Refuse ``low`` above ``high`` (or not below it when ``strict``) anywhere after broadcasting."""
    try:
        low, high = np.broadcast_arrays(np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
    except ValueError:
        refuse(name, f'constants {low_key} and {high_key} do not broadcast together (environment axes of '
                     'different lengths)')
    bad = low >= high if strict else low > high
    if np.any(bad):
        relation = 'below' if strict else 'at most'
        refuse(name, f'constant {low_key} must be {relation} {high_key}, got {low_key}={low[bad].flat[0]!r}, '
                     f'{high_key}={high[bad].flat[0]!r}')


def integer(name, key, value, shape, *, minimum=None, maximum=None, env=None):
    """Integer constant ``key``: an integer (not boolean) array broadcasting to ``shape``, within the bounds."""
    array = np.asarray(value)
    if array.dtype.kind not in 'iu':
        refuse(name, f'constant {key} must be an integer or integer array, got {value!r}')
    _fit(name, key, array.shape, shape, env)
    if minimum is not None and np.any(array < minimum):
        refuse(name, f'constant {key} must be at least {minimum}, got {array[array < minimum].flat[0]!r}')
    if maximum is not None and np.any(array > maximum):
        refuse(name, f'constant {key} must be at most {maximum}, got {array[array > maximum].flat[0]!r}')
    return array


def table(name, key, value, shape, *, nonnegative=False):
    """Float constant ``key`` of exactly ``shape`` (the insert passes it on without broadcasting), finite in float32."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        refuse(name, f'constant {key} must be a float array, got {value!r}')
    if array.shape != tuple(shape):
        refuse(name, f'constant {key} must have shape {tuple(shape)}, got shape {array.shape}')
    return constant(name, key, array, shape, nonnegative=nonnegative, env=False)


def increasing(name, key, array, *, count=2):
    """Refuse a float array whose last axis has fewer than ``count`` knots or does not increase strictly in float32."""
    array = np.asarray(array, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] < count:
        refuse(name, f'constant {key} needs at least {count} knots on its last axis, got shape {array.shape}')
    narrow = array.astype(np.float32)
    if np.any(narrow[..., 1:] <= narrow[..., :-1]):
        refuse(name, f'constant {key} must increase strictly along its last axis (also in float32)')
    return array


def group_slots(name, value, nu):
    """Constant ``group_slots`` (groups, slots): integer actuator indices, -1 padding, each actuator at most once."""
    slots = np.asarray(value)
    if slots.ndim != 2:
        refuse(name, f'constant group_slots must be a (groups, slots) matrix of actuator indices, got shape '
                     f'{slots.shape}')
    if slots.dtype.kind not in 'iu':
        refuse(name, f'constant group_slots must hold integers, got dtype {slots.dtype}')
    if np.any(slots < -1) or np.any(slots >= nu):
        refuse(name, f'constant group_slots must hold actuator indices below {nu} or -1 padding, got '
                     f'{slots[(slots < -1) | (slots >= nu)].flat[0]!r}')
    members = slots[slots >= 0]
    unique, counts = np.unique(members, return_counts=True)
    if np.any(counts > 1):
        refuse(name, f'constant group_slots lists actuator {int(unique[counts > 1][0])} more than once')
    return slots


def check_arguments(check, nenv, dtype):
    """The keyword arguments ``nenv`` and ``dtype`` that a member's ``check`` accepts."""
    import inspect

    parameters = inspect.signature(check).parameters
    given = {'nenv': nenv, 'dtype': dtype}
    return {key: value for key, value in given.items() if key in parameters and value is not None}


CTRL_LIMIT = 1e10


def guarded_ctrl(m, ctrl):
    """A copy of ``ctrl`` (nenv, nu) with the bad-control guard of ordinary actuation applied.

    As ``actuation`` does, a row is bad when, after the ctrl-limited channels are clamped to
    ``ctrlrange`` (unless ``opt.disableflags`` turns clamping off), any value is non-finite or above
    1e10 in magnitude. A bad row is set to zero in every channel. In the other rows an infinite value
    (only possible on a clamped channel) becomes the range bound that ``actuation`` would apply; every
    other value is returned unchanged (not clamped). One bad environment then gets zero control and the
    others step as usual.
    """
    ctrl = np.array(ctrl, copy=True)
    if ctrl.ndim != 2 or not ctrl.shape[1]:
        return ctrl
    check = _clamped(m, ctrl)
    bad = np.any(~np.isfinite(check) | (np.abs(check) > CTRL_LIMIT), axis=1)
    ctrl = np.where(np.isinf(ctrl), check, ctrl)
    ctrl[bad] = 0
    return ctrl


def _clamped(m, ctrl):
    """``ctrl`` with its ctrl-limited channels clamped to ``ctrlrange`` (a copy), unless clamping is off."""
    limited = np.flatnonzero(np.asarray(m.actuator_ctrllimited, dtype=bool))
    if not len(limited) or int(m.opt.disableflags) & DisableBit.CLAMPCTRL:
        return ctrl
    check = ctrl.copy()
    columns = np.asarray(m.actuator_ctrladr, dtype=np.intp)[limited]
    low, high = np.asarray(m.actuator_ctrlrange)[limited].T
    check[:, columns] = np.clip(check[:, columns], low, high)
    return check


def bad_controls(m, ctrl):
    """``(nenv,)`` bool: the environments whose controls the bad-control guard sets to zero in a step.

    The rule of :func:`guarded_ctrl` and of the ``actuation`` operator on every device: after the ctrl-limited
    channels are clamped to ``ctrlrange`` (unless ``opt.disableflags`` turns clamping off), a value is non-finite
    or above 1e10 in magnitude. It is MuJoCo's ``mjWARN_BADCTRL`` condition, checked after the clamp. All false
    when the model has no actuators or ``opt.disableflags`` turns actuation off, since no control is read then.
    """
    ctrl = np.asarray(ctrl)
    if (ctrl.ndim != 2 or not ctrl.shape[1] or not int(m.nactuator)
            or int(m.opt.disableflags) & DisableBit.ACTUATION):
        return np.zeros(ctrl.shape[:1], dtype=bool)
    check = _clamped(m, ctrl)
    with np.errstate(invalid="ignore"):
        return np.any(~np.isfinite(check) | (np.abs(check) > CTRL_LIMIT), axis=1)


# the errors a member raises when it refuses a batch (with every value finite: a value outside its range); the step
# is refused (a non-finite value never reaches a member, ``per_environment``)
REFUSED = (ValueError, ArithmeticError)


def stored(name, value, target):
    """``value`` as the storage of state field ``name``: ``target``'s dtype and shape.

    An integer value is checked against the range of an integer field before the cast, so a tick clock
    or counter that outgrows its storage is refused with a ValueError naming the field and the first
    environment, instead of wrapping to a wrong value. Other values are cast as before.
    """
    value = np.asarray(value)
    dtype = target.dtype
    if value.dtype.kind in 'iu' and dtype.kind in 'iu' and value.size and not np.can_cast(value.dtype, dtype):
        info, kind = np.iinfo(dtype), value.dtype.kind
        if kind == 'i' and dtype.kind == 'u':
            outside = (value < 0) | (value.astype(np.uint64) > np.uint64(info.max))
        elif kind == 'u' and dtype.kind == 'i':
            outside = value > value.dtype.type(info.max)
        else:
            # same signedness, narrower target: its bounds fit in the value's dtype
            outside = (value < value.dtype.type(info.min)) | (value > value.dtype.type(info.max))
        if np.any(outside):
            index = np.unravel_index(int(np.flatnonzero(np.asarray(outside).reshape(-1))[0]), value.shape)
            env = int(index[0]) if value.ndim else 0
            raise ValueError(f'actuation: state {name} reaches {value[index]} in environment {env}, outside the '
                             f'{dtype} range it is stored in; reset the environment '
                             '(sim.solver("actuation").reset(env_ids)) before its clock gets there')
    return value.astype(dtype, copy=False).reshape(target.shape)


def bad_rows(d, names, infinite=()):
    """Environments, (nenv,) bool, with a non-finite value in any float field of ``names`` that ``d`` holds (in the
    fields of ``infinite`` a NaN only)."""
    return nonfinite_rows(d.nenv, {name: getattr(d, name, None) for name in names}, infinite)


def nonfinite_rows(nenv, values, infinite=()):
    """Environments, (nenv,) bool, with a NaN or an infinity in any float array of ``values`` (a dict by name) that
    has a leading environment axis (length ``nenv``); in the arrays named in ``infinite`` a NaN only. Other values
    are skipped."""
    bad = np.zeros(nenv, dtype=bool)
    for name, value in values.items():
        if value is None:
            continue
        if not isinstance(value, np.ndarray):
            value = np.asarray(value)
        if value.dtype.kind == 'f' and value.ndim and len(value) == nenv and value.size:
            value = value.reshape(nenv, -1)
            bad |= np.isnan(value).any(axis=1) if name in infinite else ~np.isfinite(value).all(axis=1)
    return bad


class Diverged(Exception):
    """Raised inside :func:`per_environment`'s ``compute`` when a member gave a non-finite value in ``rows``."""

    def __init__(self, rows):
        super().__init__(f'non-finite member output in environments {np.flatnonzero(rows).tolist()}')
        self.rows = rows


def diverged(nenv, ignore, values, infinite=()):
    """Raise :class:`Diverged` for the environments outside ``ignore`` with a non-finite value in ``values`` (a dict
    of a member's outputs and updated state by name; ``infinite`` as :func:`nonfinite_rows`)."""
    rows = nonfinite_rows(nenv, values, infinite) & ~ignore
    if rows.any():
        raise Diverged(rows)


def per_environment(d, names, compute, keep, infinite=()):
    """The rule for a diverged environment of the drive chain and the host PD laws, the same on every device.

    An environment is refused when a float field of ``names`` (the step's reads) is not finite there, or when
    ``compute(batch, ignore)``, the members on a batch, raises :class:`Diverged` for it (a member's outputs or
    updated state not finite there; ``compute`` ignores the rows ``ignore``, whose results are thrown away). The
    members then run again on the batch with the refused environments' fields replaced by a finite environment's
    (:func:`copy_rows`); a refused environment gets ``keep(d, bad)``'s outputs and keeps every state field ``compute``
    updates. Returns ``(outputs, updates)``. Each pass refuses at least one more environment, so it ends; with every
    environment refused the members do not run. ``infinite``: the fields where only a NaN refuses (the members'
    ``INFINITE``).
    """
    bad = bad_rows(d, names, infinite)
    while True:
        if not bad.any():
            try:
                return compute(d, bad)
            except Diverged as error:
                bad = bad | error.rows
                continue
        kept = keep(d, bad)
        if bad.all():
            return kept, {}
        try:
            outputs, updates = compute(copy_rows(d, bad, int(np.flatnonzero(~bad)[0])), bad)
        except Diverged as error:
            bad = bad | error.rows
            continue
        outputs = {key: merge_rows(bad, kept[key], value) for key, value in outputs.items()}
        updates = {key: merge_rows(bad, getattr(d, key), value) for key, value in updates.items()}
        return outputs, updates


def copy_rows(d, bad, source):
    """``d`` with every field of the environments ``bad`` replaced by environment ``source``'s.

    The batch keeps its size, so constants given per environment still line up; the results of the
    replaced environments are thrown away by the caller.
    """
    fields = {}
    for field in dataclasses.fields(d):
        if field.name in ('nenv', 'dtype'):
            continue
        value = np.array(getattr(d, field.name), copy=True)
        value[bad] = value[source]
        fields[field.name] = value
    return d.replace(**fields)


def merge_rows(bad, kept, computed):
    """A copy of ``computed`` with the environments ``bad`` taken from ``kept``."""
    computed = np.array(computed, copy=True)
    computed[bad] = np.asarray(kept)[bad]
    return computed


def actuation_transmit(m, d, force, moment=None, *, forcerange=False, device='reference'):
    """``transmit`` of the standard ``actuation`` operator: ``(actuator_force, qfrc_actuator)`` of ``force``.

    ``moment`` defaults to ``d.actuator_moment``. ``forcerange=True`` also zeroes the forces of actuators
    in disabled groups and clips the forces of force-limited actuators to their ``forcerange`` (after the
    tendon limits), as ordinary actuation does; a law passes it for its own force, never for a force an
    insert returns. ``device`` is the Sim's: the NumPy reference on ``"reference"``, the operator's ``transmit``
    kernel on ``"sim"`` and ``"trn"`` (``ops.entry('actuation', 'transmit', 'transmit')``).
    """
    return ops.entry('actuation', 'transmit', 'transmit')(m, d, force, moment, forcerange=forcerange, device=device)


def actuation_segment(m, d, device='reference'):
    """The standard ``actuation`` operator (a segment) on the host batch ``d``, on the Sim's device.

    ``ops.run('actuation', m, d, device=device)`` on ``"reference"`` and ``"sim"``. On ``"trn"`` the chain and the PD
    laws run on the host between the launches of the resident step, on a host copy of the fields they read: the
    segment's kernel is launched as a standalone kernel on the NeuronCore (``runtime.executor.using('trn')``, its
    inputs uploaded and its outputs read back), not on the resident batch. As ``ops.run`` does on ``"trn"``, a call
    that reached no core is refused (``ops.DeviceUnavailable``), unless every field it writes is empty.
    """
    if device != 'trn':
        return ops.run('actuation', m, d, device=device)
    from neuron_sim.runtime import conv, executor

    with executor.using('trn') as scope:
        result, _ = conv.run_segment(m, d, 'actuation')
    if not scope.launches and any(np.size(getattr(result, field)) for field in ACTUATION.writes):
        raise ops.DeviceUnavailable('actuation: device="trainium" was asked for but no kernel launch reached the '
                                    'device')
    return result


def run(name, *args, device='reference', **kwargs):
    """``ops.run(name, *args, device=device, **kwargs)``, the operator on the Sim's device.

    A ``prepared`` operator's kernel returns ``{output: array}``; it comes back as a namespace, so a member reads
    its fields by name on every device as it reads the reference's result.
    """
    result = ops.run(name, *args, device=device, **kwargs)
    return types.SimpleNamespace(**result) if isinstance(result, dict) else result


def channel_mask(d, mask):
    """``mask`` (scalar, (nu,) or (nenv, nu)) as a boolean (nenv, nu) array."""
    return np.broadcast_to(np.asarray(mask, dtype=bool), d.actuator_moment.shape[:2])


def masked_moment(d, mask):
    """``d.actuator_moment`` with the rows of channels where ``mask`` is false set to zero.

    ``mask`` broadcasts to (nenv, nu). The operators that take an ``enabled`` or ``valid`` mask zero
    these rows the same way, so a disabled channel adds no joint load.
    """
    return np.where(channel_mask(d, mask)[..., None], d.actuator_moment, 0)


def _unsupported(model, G=1):
    raise NotImplementedError('actuation: the drive chain runs on the host between the step\'s kernels; it has no '
                              'kernel of its own')


def _fields(name, module, constants):
    return tuple((field, f'{name}_{field}', shape, kind) for field, shape, kind in module.state(constants))


def takes_device(module):
    """True when ``module.apply`` takes the Sim's device (a ``device`` parameter)."""
    return 'device' in inspect.signature(module.apply).parameters


def extension(model, law, inserts, *, nenv=None, dtype=None, device='reference'):
    """Declare the chain for a drive law and inserts: ``(name, module, constants)`` items or None.

    ``nenv`` and ``dtype``, the Sim's batch size and precision, reach each member's ``check`` that takes
    them as keywords, so a per-environment constant of the wrong length is refused at attach. ``device``
    (``"reference"`` or ``"sim"``) reaches each member's ``apply`` that takes it, and runs the standard
    ``actuation`` operator of the chain.
    """
    members = ((law,) if law is not None else ()) + tuple(inserts)
    for _name, module, constants in members:
        check = getattr(module, 'check', None)
        if check is not None:
            check(model, constants, **check_arguments(check, nenv, dtype))
    plans = []
    specs = []
    reads = list(ACTUATION.reads)
    outputs = list(law[1].WRITES if law is not None else ACTUATION.writes)
    for name, module, constants in members:
        fields = _fields(name, module, constants)
        inputs = set(getattr(module, 'INPUTS', ()))
        reads.extend(module.READS)
        for field, full, shape, kind in fields:
            specs.append(layout.FieldSpec(full, shape, kind, 'replace_actuation', full))
            reads.append(full)
            if field not in inputs:
                outputs.append(full)
        constants = dict(constants)
        if takes_device(module):
            constants['device'] = device
        plans.append((name, module, constants, fields))
    binding = Binding(SEGMENT, tuple(dict.fromkeys(reads)), tuple(dict.fromkeys(outputs)))
    stages = {stage: tuple(item for item in plans if item[1].STAGE == stage) for stage in STAGES}
    law_writes = tuple(law[1].WRITES) if law is not None else ()
    transmit = actuation_transmit if law is None else getattr(law[1], 'transmit', None)
    law_constants = {} if law is None else dict(law[2])
    if transmit is not None and 'device' in inspect.signature(transmit).parameters:
        law_constants['device'] = device      # a law whose own transmission runs its operator (cam, slider-crank)

    def actuation(m, d):
        return actuation_segment(m, d, device)

    def call(m, d, ctrl, force, item, updates, ignore):
        name, module, constants, fields = item
        state = {field: getattr(d, full) for field, full, _, _ in fields}
        result, changed = module.apply(m, d, ctrl, force, state, **constants)
        diverged(d.nenv, ignore, {**result, **{full: changed.get(field) for field, full, _, _ in fields}}, infinite)
        for field, full, _, _ in fields:
            if field in changed:
                target = getattr(d, full)
                updates[full] = stored(full, changed[field], target)
        return result

    def staged(m, d, ignore):
        updates = {}
        ctrl = guarded_ctrl(m, d.ctrl)
        for item in stages['ctrl']:
            ctrl = call(m, d, ctrl, None, item, updates, ignore)['ctrl']
        if stages['law']:
            result = call(m, d, ctrl, None, stages['law'][0], updates, ignore)
            outputs = {key: result[key] for key in law_writes}
        else:
            base = actuation(m, d.replace(ctrl=ctrl))
            outputs = {key: getattr(base, key) for key in ACTUATION.writes}
        for item in stages['force']:
            diverged(d.nenv, ignore, outputs)     # the force a force member receives: the law's, or transmitted
            before = outputs['actuator_force']
            force = {'actuator_force': before, 'qfrc_actuator': outputs['qfrc_actuator']}
            after = np.asarray(call(m, d, ctrl, force, item, updates, ignore)['actuator_force'], dtype=before.dtype)
            if transmit is not None:
                after, load = transmit(m, d, after, **law_constants)
                outputs['actuator_force'] = np.asarray(after, dtype=before.dtype)
                outputs['qfrc_actuator'] = np.asarray(load, dtype=outputs['qfrc_actuator'].dtype)
                continue
            change = (d.actuator_moment.swapaxes(1, 2) @ (after - before)[..., None])[..., 0]
            outputs['actuator_force'] = after
            outputs['qfrc_actuator'] = outputs['qfrc_actuator'] + change
        if stages['force']:
            diverged(d.nenv, ignore, outputs)     # the transmission of the last force
        return outputs, updates

    checked = tuple(name for name in binding.reads if name != 'ctrl')
    infinite = frozenset(full for _, module, _, fields in plans for field, full, _, _ in fields
                         if field in getattr(module, 'INFINITE', ()))
    output_names = law_writes if law is not None else tuple(ACTUATION.writes)

    def standard(m, d, bad):
        """The refused environments' outputs: the standard actuation operator on the guarded control."""
        base = actuation(m, d.replace(ctrl=guarded_ctrl(m, d.ctrl)))
        return {key: getattr(base, key) if key in ACTUATION.writes else getattr(d, key) for key in output_names}

    def run(m, d):
        outputs, updates = per_environment(d, checked, lambda batch, ignore: staged(m, batch, ignore),
                                           lambda batch, bad: standard(m, batch, bad), infinite)
        return d.replace(**outputs, **updates)

    return step_extension.StepExtension(binding, 'replace_actuation', tuple(specs),
                                        implementation=plan.Implementation(binding, run, _unsupported, host=True,
                                                                           host_trainium=True))


def declared(model):
    """The declared chain extension of a model, or None."""
    return next((item for item in plan.declarations(model)
                 if isinstance(item, plan.StepExtension) and item.binding.segment == SEGMENT), None)


def set_inputs(sim, env_ids=None, **inputs):
    """Write chain input fields (``INPUTS`` of the members) for the selected environments."""
    chain = declared(sim._model)
    if chain is None:
        raise ValueError('actuation: no drive chain is declared')
    allowed = {spec.name for spec in chain.state} - set(chain.binding.writes)
    if inputs.keys() - allowed:
        raise ValueError(f'actuation: not chain inputs: {sorted(inputs.keys() - allowed)}')
    if sim._adapter:
        sim.write(env_ids, **inputs)
        return
    ids = sim._env_ids(env_ids)
    updates = {}
    for name, value in inputs.items():
        target = getattr(sim._data, name)
        shape = (len(ids), *target.shape[1:])
        if not isinstance(value, np.ndarray) or value.dtype != target.dtype or value.shape != shape:
            raise ValueError(f'{name}: expected shape {shape} and dtype {target.dtype}')
        updates[name] = value.copy()
    for name, value in updates.items():
        getattr(sim._data, name)[ids] = value
