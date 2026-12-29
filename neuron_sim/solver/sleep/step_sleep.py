"""Maximal-coordinate sleep as an independent advance in the public step plan.

Use enable(sim, ...), write(sim, wake_request=..., xfrc_applied=...),
sim.step(), read(sim). Ports use the sleep_step static names; the extension owns
its own bodies, distinct from the reduced-coordinate integrator's state.
On trn, Sim.write also accepts every sleep input (sleep_edges, sleep_valid,
sleep_attachments, sleep_enabled, sleep_wake_request, sleep_xfrc_applied,
sleep_reset, ...) for selected env_ids. The ids of the edge and attachment
tables are checked there against the written or stored rows of the same
env_ids (check_written). Read the committed state after sim.step().
"""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan, step_extension
from neuron_sim.solver.sleep.sleep_step.static import BINDING as PORTS
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="step_sleep",
    summary="Maximal-coordinate sleep as an independent advance in the public step plan.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "check_ids", "check_written", "enable", "write", "read", "run", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)


def _names(names):
    return tuple('sleep_' + name for name in names)


BINDING = Binding('step_sleep', _names(PORTS.reads), _names(PORTS.writes))
_Batch = make_data_class(spec.name for spec in FIELDS)


@dataclass(frozen=True)
class _SleepModel:
    nbody: int
    nedge: int
    nsupport: int
    nattachment: int
    dt: float
    linear_threshold: float
    angular_threshold: float
    sleep_duration: float


@dataclass(frozen=True, kw_only=True)
class _Advance(plan.StepExtension):
    """The declared item that owns the sleep fields and configuration.

    It is the sleep advance; with ``Sleep(source="noslip")`` it is the NoSlip extension that runs the
    sleep step inside its pass (phase ``"solve"``), so each sleep field has one writer.
    """

    sleep: _SleepModel


def _advance(model):
    for item in plan.declarations(model):
        if isinstance(item, _Advance):
            return item
    raise ValueError('sleep advance not enabled')


def _config(model):
    return _advance(model).sleep


def _inputs(values):
    unknown = values.keys() - PORTS.reads
    if unknown:
        raise ValueError(f'unknown sleep inputs: {sorted(unknown)}')
    return {'sleep_' + name: value for name, value in values.items()}


def _id_rules(config):
    """``(field, mask, column, lowest id, bound, bound name)`` of every id table the sleep step indexes with.

    An entry is live where its mask is True (every entry when the mask is None); a live entry must lie in
    ``[lowest id, bound)``. ``column`` picks one column of a two-column table (None: every entry).
    """
    nbody, nsupport = config.nbody, config.nsupport
    return (('edges', 'valid', None, 0, nbody, 'nbody'),
            ('attachments', 'enabled', 0, 0, nsupport, 'nsupport'),
            ('attachments', 'enabled', 1, 0, nbody, 'nbody'),
            ('contact_body', 'contact_valid', None, 0, nbody, 'nbody'),
            ('target_body', 'target_enabled', None, -1, nbody, 'nbody'),
            ('frame_support', None, None, -1, nsupport, 'nsupport'))


def check_ids(config, values, stored=None, *, error=ValueError, label='sleep'):
    """Refuse ids the sleep step would index out of range, before anything is stored.

    The step reads the body and support tables at these ids: on cpu an id out of range stops the step of the
    whole batch, and on simulator the kernels match ids by equality and drop it without an error. So a
    valid edge must join bodies in ``[0, nbody)``, an enabled attachment must name a support in
    ``[0, nsupport)`` and a body in ``[0, nbody)``, a valid ``contact_body`` pair must lie in ``[0, nbody)``,
    an enabled ``target_body`` in ``[-1, nbody)`` (-1 is a fixed end) and ``frame_support`` in
    ``[-1, nsupport)``. Slots that are not live may hold any id (-1 by default).

    Parameters
    ----------
    config : _SleepModel
        The capacities of the sleep advance.
    values : mapping of str to array_like
        The new arrays by unprefixed name (``edges``, ``valid``, ``contact_body``, ...); other names are
        ignored. Arrays of the wrong shape or dtype are left to the shape and dtype checks.
    stored : callable, optional
        Returns the stored arrays by unprefixed name; it supplies the mask or the ids of a table when only
        the other half is written. Without it a missing half takes its starting value (no live slot, ids -1).
    error : type
        The error raised.
    label : str
        The start of the message.

    Raises
    ------
    error
        A live entry holds an id out of its range; the message names the field, the entry and the value.
    """
    cache = {}

    def get(name):
        if name in values:
            return np.asarray(values[name])
        if stored is None:
            return None
        if 'all' not in cache:
            cache['all'] = stored()
        value = cache['all'].get(name)
        return None if value is None else np.asarray(value)

    for name, mask_name, column, low, high, bound in _id_rules(config):
        if name not in values and mask_name not in values:
            continue
        mask = None if mask_name is None else get(mask_name)
        if mask_name is not None and (mask is None or mask.dtype != np.bool_):
            continue                        # no live slot, or a mask the dtype check refuses
        ids = get(name)
        if ids is None:
            ids = np.full(mask.shape, -1)   # the starting value of an id table
        elif ids.dtype.kind not in 'iu':
            continue                        # refused by the dtype check
        elif column is not None:
            if ids.ndim < 1 or ids.shape[-1] != 2:
                continue
            ids = ids[..., column]
        if mask is not None and ids.ndim == mask.ndim + 1:
            mask = mask[..., None]
        try:
            live = np.ones(ids.shape, bool) if mask is None else np.broadcast_to(mask, np.broadcast_shapes(
                mask.shape, ids.shape))
            ids = np.broadcast_to(ids, live.shape)
        except ValueError:
            continue                        # refused by the shape check
        wrong = np.argwhere(live & ((ids < low) | (ids >= high)))
        if len(wrong):
            entry = tuple(int(i) for i in wrong[0])
            where = '' if column is None else f' ({("support", "body")[column]} column)'
            slot = '' if mask_name is None else f' of a slot with {mask_name} True'
            raise error(f'{label}: {name}{list(entry)}{where} = {int(ids[entry])}{slot} is outside '
                        f'[{low}, {bound}={high})')


def check_written(sim, env_ids, fields, *, label='sim.write: sleep'):
    """Refuse sleep ids that ``Sim.write`` would store out of range for selected environments.

    ``Sim.write`` on device "trainium" accepts every sleep input for any ``env_ids``. The kernels match
    ids by equality, so a valid edge or an enabled attachment out of range would be dropped without an
    error, where cpu stops the step. This runs :func:`check_ids` on the written ``sleep_*`` id tables and
    masks; the other half of a table that is not written is read from the stored rows of the same
    ``env_ids``. Nothing is stored here. A Sim without the sleep advance, or a write of no sleep id table
    or mask, is not checked.

    Parameters
    ----------
    sim : Sim
        The simulation the rows are written to.
    env_ids : numpy.ndarray
        The checked environment ids, one per row of each value.
    fields : mapping of str to numpy.ndarray
        The batch fields to write by their batch name (``sleep_edges``, ``sleep_valid``, ...), each already
        checked for its shape and dtype; other names are ignored.
    label : str
        The start of the message.

    Raises
    ------
    InvalidArgumentError
        A live entry holds an id out of its range (also a ValueError). The first index of the entry in the
        message is the row of the written value, not the environment id.
    """
    if not any(name.startswith('sleep_') for name in fields):
        return
    try:
        item = _advance(sim._model)
    except ValueError:
        return
    config = item.sleep
    rules = _id_rules(config)
    tables = {name for rule in rules for name in rule[:2] if name is not None}
    values = {name.removeprefix('sleep_'): value for name, value in fields.items()
              if name.startswith('sleep_') and name.removeprefix('sleep_') in tables}
    if not values:
        return
    stored = {spec.name.removeprefix('sleep_') for spec in item.state}
    partners = {other for name, mask, *_ in rules if name in values or mask in values
                for other in (name, mask) if other is not None and other not in values and other in stored}

    def rows():
        if not partners:
            return {}
        snapshot = sim._read(*('sleep_' + name for name in sorted(partners)), env_ids=env_ids)
        return {name.removeprefix('sleep_'): value for name, value in snapshot.items()}

    from neuron_sim.errors import InvalidArgumentError

    check_ids(config, values, rows, error=InvalidArgumentError, label=label)


def enable(sim, *, nbody, linear_threshold, angular_threshold, sleep_duration,
           nedge=0, nsupport=0, nattachment=0, **initial):
    """Bind static capacities and full environment-first arrays, using the Sim timestep.

    The starting edges and attachments are checked with :func:`check_ids` (a ValueError).
    """
    config = _SleepModel(nbody, nedge, nsupport, nattachment, sim._model.opt.timestep,
                         float(linear_threshold), float(angular_threshold), float(sleep_duration))
    params = np.asarray([config.dt, config.linear_threshold, config.angular_threshold, config.sleep_duration],
                        dtype=sim._data.dtype)
    if not np.isfinite(params).all() or params[0] <= 0 or min(params[1:]) < 0:
        raise ValueError('expected positive dt and nonnegative finite sleep parameters')
    if nbody < 1 or (nattachment and not nsupport):
        raise ValueError('sleep requires bodies and a support for attachments')
    check_ids(config, initial)
    state = tuple(replace(spec, name='sleep_' + spec.name, put='sleep_' + spec.name,
                          shape=layout.field_shapes(spec, config)[0]) for spec in FIELDS)
    for name, count, tail in (('xquat', nbody, (4,)), ('support_xquat', nsupport, (2, 4))):
        if name not in initial:
            quat = np.zeros((sim._data.nenv, count, *tail), sim._data.dtype)
            quat[..., 0] = 1
            initial[name] = quat
    item = _Advance(BINDING, 'advance', state, sleep=config)
    # Both entry points are resolved by name. Provide only this stateless adapter.
    this = ops.own_module(__name__)
    for role in ('reference', 'kernel'):
        if ops.provide(BINDING.segment, role, this) is not this:
            raise RuntimeError(f'conflicting sleep adapter: {ops.label(BINDING.segment, role)}')
    step_extension.enable(sim, item, **_inputs(initial))
    if sim._device == 'trn':
        from neuron_sim.solver.sleep import sleep_resident

        sim._data.spare['external'].update(sleep_resident.EVENTS)


def write(sim, **values):
    """Validate all columns before writing; device transfers do not roll back on I/O errors.

    Every column is checked for its shape and dtype, and the ids of ``edges`` and ``attachments`` with
    :func:`check_ids` against the written or stored ``valid`` and ``enabled`` (a ValueError), before any is
    stored, so a refused write changes nothing.
    """
    config = _config(sim._model)
    updates = _inputs(values)
    for name, value in updates.items():
        if sim._adapter:
            tail, dtype = sim._data.fields[name]
            shape = (sim._data.nenv, *tail)
        else:
            old = getattr(sim._data, name)
            shape, dtype = old.shape, old.dtype
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f'{name}: expected {shape} and {dtype}')
    check_ids(config, values, lambda: read(sim))
    if sim._adapter:
        ids = np.arange(sim._data.nenv)
        for name, value in updates.items():
            sim._store(name, ids, value)
        return
    sim._data = sim._data.replace(**{name: value.copy() for name, value in updates.items()})


def read(sim):
    """Snapshot the maximal-coordinate ports without exposing mutable batch storage."""
    names = tuple(spec.name for spec in _advance(sim._model).state)
    if sim._adapter:
        snapshot = sim.read(*names)
        return {name.removeprefix('sleep_'): value for name, value in snapshot.items()}
    return {name.removeprefix('sleep_'): getattr(sim._data, name).copy() for name in names}


def run(model, data):
    from neuron_sim.solver.sleep.sleep_step import reference as sleep_step

    batch = _Batch(data.nenv, data.dtype, **{spec.name: getattr(data, 'sleep_' + spec.name) for spec in FIELDS})
    result = sleep_step.run(_config(model), batch)
    return data.replace(**{'sleep_' + name: getattr(result, name) for name in PORTS.writes})


_VARIANTS = 'sleep.variants'
_BATCHES = {}


def _variant(item, hooks, state=(), reads=()):
    """Return the sleep advance that runs the reference sleep step with selected hooks.

    hooks is ``((keyword, operator name, function), ...)``: ``decision`` and ``wake`` functions are
    passed to ``sleep_step.reference.run``; a ``transition`` function ``transition(model, batch)``
    runs in place of the whole sleep step and returns the committed batch; a ``prepare`` function
    ``prepare(batch)`` runs first and returns sleep fields to replace before the step. state holds
    further ``FieldSpec`` fields (named ``sleep_<field>``) that the hooks read and write and that terms
    read and write; they become ports of the advance and are carried from frame to frame. reads names
    fields that another declared extension commits earlier in the step; the hooks see them in the
    batch under their own names and the advance never writes them. It is a host stage on every device; on
    ``"trainium"`` it runs between the resident launches (``plan.Implementation.host_trainium``), and the hooks
    launch their kernels on the core.
    """
    names = tuple(spec.name for spec in state)
    reads = tuple(name for name in dict.fromkeys(reads) if name not in BINDING.reads and name not in names)
    binding = Binding(BINDING.segment, (*BINDING.reads, *names, *reads), (*BINDING.writes, *names))
    return _Advance(binding, 'advance', (*item.state, *state), sleep=item.sleep,
                    static_config=((_VARIANTS, tuple(hooks)),),
                    implementation=plan.Implementation(binding, _run, _build, _build, host=True,
                                                       host_trainium=True))


def _batch(names):
    if names not in _BATCHES:
        _BATCHES[names] = make_data_class(names)
    return _BATCHES[names]


def _run(model, data):
    from neuron_sim.solver.sleep.sleep_step import reference as sleep_step

    item = _advance(model)
    names = tuple(spec.name.removeprefix('sleep_') for spec in item.state)
    extra = names[len(FIELDS):]
    state = {'sleep_' + name for name in names}
    linked = tuple(name for name in item.binding.reads if name not in state)
    fields = {name: getattr(data, 'sleep_' + name) for name in names}
    fields.update((name, getattr(data, name)) for name in linked)
    batch = _batch((*names, *linked))(data.nenv, data.dtype, **fields)
    hooks = {keyword: function for keyword, _, function in model.stat[_VARIANTS]}
    prepare = hooks.pop('prepare', None)
    if prepare is not None:
        batch = batch.replace(**prepare(batch))
    transition = hooks.pop('transition', None)
    result = transition(item.sleep, batch) if transition else sleep_step.run(item.sleep, batch, **hooks)
    return data.replace(**{'sleep_' + name: getattr(result, name) for name in (*PORTS.writes, *extra)})


def _build(model, *args, **kwargs):
    names = ', '.join(dict.fromkeys(name for _, name, _ in model.stat[_VARIANTS]))
    raise NotImplementedError(f'{names or "sleep state"}: runs in the reference sleep step, a host stage of the '
                              'step on every device; the sleep_step kernel and resident plan have no such variant')


def build(model, G=1):
    if G == 1:
        from neuron_sim.solver.sleep import sleep_resident

        leaf, = sleep_resident.build(model).steps
        return leaf.kernel

    from neuron_sim.solver.sleep.sleep_step import kernel as sleep_step

    kernel = sleep_step.build(_config(model), G=G)
    return replace(kernel, segment=BINDING.segment, reads=BINDING.reads, writes=BINDING.writes,
                   input_names=_names(kernel.input_names))
