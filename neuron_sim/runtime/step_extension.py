# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_io.c, src/engine/engine_util_misc.c (MuJoCo 4.1.0).
# Changes: the full (non-simple) mass-matrix layout and its index maps rebuilt in NumPy for a declared
# centre-of-mass pass; the rest of the file is the engine's own.
"""Explicit, model-local contracts for physics and render extensions."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.runtime.launcher import bind_batch
from neuron_sim.runtime.plan import StepExtension, declarations
from neuron_sim.runtime.render_chain import UV, RenderChain
from neuron_sim.types import Binding, Data, Model

_OUTPUTS = {
    'pre_step': frozenset(), 'advance': frozenset(), 'material': plan.MATERIAL_OUTPUTS,
    'post_actuation': plan.DRIVE_OUTPUTS | {'act'}, 'replace_actuation': plan.DRIVE_OUTPUTS | {'act'},
    'integrated': plan.INTEGRATED_OUTPUTS, 'solve': plan.SOLVE_OUTPUTS,
    'replace_com_pos': frozenset(plan.COM_POS.writes), 'post_assembly': frozenset({'efc_aref'}),
    'coupling': frozenset(), 'replace_acceleration': plan.ACCELERATION_OUTPUTS,
    'solve_integrate': plan.JOINT_OUTPUTS | plan.SOLVE_OUTPUTS,
}


@dataclass(frozen=True, kw_only=True)
class ResidentExtension(StepExtension):
    """Explicit adapter for a separately supplied physical batch builder."""

    resident: Callable


@dataclass(frozen=True)
class ResidentChain(RenderChain):
    """Each group pairs consecutive segment names with a Plan builder."""

    groups: tuple = ()

    def validate(self, model):
        super().validate(model)
        names = tuple(binding.segment for binding in self.bindings)
        used = set()
        for group, builder in self.groups:
            if not group or not callable(builder) or used.intersection(group):
                raise ValueError('invalid or overlapping resident group')
            start = names.index(group[0])
            if names[start:start + len(group)] != group:
                raise ValueError('resident group must be consecutive')
            used.update(group)


def carried(segment, specs):
    """Declare ``specs`` as state the step carries unchanged (:class:`plan.CarriedState`) under ``segment``.

    The fields exist on every device; host work outside the step reads them with :func:`read_state`
    and writes them with ``attach.write_state``, and ``sim.reset`` restores their initial values.
    """
    specs = tuple(specs)
    if not specs:
        raise ValueError(f'{segment}: carried state needs at least one field')
    names = tuple(spec.name for spec in specs)
    return plan.CarriedState(Binding(segment, names, names), 'pre_step', specs)


def _fields(item):
    """The batch fields of an item's read and write ports (``StepExtension.stored_as`` applied)."""
    stored = dict(item.stored_as)
    return (tuple(stored.get(port, port) for port in item.binding.reads),
            tuple(stored.get(port, port) for port in item.binding.writes))


def _renamed(spec, name):
    return replace(spec, name=name, put=name if spec.put == spec.name else spec.put)


def qualify(item, prefix, names):
    """``item`` with its declared fields and ports among ``names`` stored as ``<prefix>_<name>``.

    The segment still reads and writes the ports by their own names (``StepExtension.stored_as``);
    only the batch field changes. ``Sim.attach`` does this for every field name that two attached
    topics declare, with the topic as prefix. A render chain is never qualified.
    """
    if isinstance(item, RenderChain) or not names:
        return item
    names = frozenset(names)
    stored = dict(item.stored_as)
    for port in dict.fromkeys(item.binding.reads + item.binding.writes):
        field = stored.get(port, port)
        if field in names:
            stored[port] = f'{prefix}_{field}'
    state = tuple(_renamed(spec, f'{prefix}_{spec.name}') if spec.name in names else spec for spec in item.state)
    if state == item.state and tuple(stored.items()) == item.stored_as:
        return item
    return replace(item, state=state, stored_as=tuple(stored.items()))


def _validate(model, extensions):
    base = layout.table(model)
    names, groups, state, writers = set(), set(), set(), set()
    inputs = set()
    for chain in extensions:
        if isinstance(chain, RenderChain):
            chain.validate(model)
            if writers.intersection(chain.outputs):
                raise ValueError(f'duplicate commit: {sorted(writers.intersection(chain.outputs))}')
            writers.update(chain.outputs)
            inputs.update(spec.name for spec in chain.inputs)
            names.update(binding.segment for binding in chain.bindings)
    extensions = tuple(item for item in extensions if not isinstance(item, RenderChain))
    ports = {id(item): _fields(item) for item in extensions}
    for item in extensions:
        binding = item.binding
        reads, writes = ports[id(item)]
        impl = item.implementation
        if impl is not None and (not isinstance(impl, plan.Implementation) or impl.binding != binding
                                 or not callable(impl.run) or not callable(impl.build)
                                 or (impl.build_resident is not None and not callable(impl.build_resident))):
            raise ValueError(f'{binding.segment}: invalid implementation binding')
        if impl is not None and impl.simulate_config is not None and impl.simulate_config not in model.stat:
            raise ValueError(f'{binding.segment}: missing simulator configuration')
        if isinstance(item, ResidentExtension) and not callable(item.resident):
            raise ValueError('resident extension requires a batch builder')
        if isinstance(item, plan.CarriedState):
            fields = tuple(spec.name for spec in item.state)
            if (item.phase != 'pre_step' or impl is not None or isinstance(item, ResidentExtension)
                    or reads != fields or writes != fields or binding.calls):
                raise ValueError(f'{binding.segment}: carried state is its own fields only, with no implementation')
        if item.phase not in _OUTPUTS:
            raise ValueError(f'unknown extension phase: {item.phase}')
        if not binding.segment.isidentifier() or binding.segment in names:
            raise ValueError(f'invalid or duplicate extension: {binding.segment}')
        names.add(binding.segment)
        if 'forward' in binding.calls:
            raise ValueError('step extensions cannot recursively invoke forward')
        if not isinstance(item.state, tuple) or not writes:
            raise ValueError('extensions require a state tuple and nonempty writes')
        for listed in (binding.reads, binding.writes, reads, writes):
            if not isinstance(listed, tuple) or len(set(listed)) != len(listed):
                raise ValueError(f'invalid or duplicate ports: {listed}')
        stored = dict(item.stored_as)
        if len(stored) != len(item.stored_as) or not set(stored) <= set(binding.reads + binding.writes):
            raise ValueError(f'{binding.segment}: stored_as names a port twice or a port it does not have')
        if item.exclusive is not None:
            if not item.exclusive or item.exclusive in groups:
                raise ValueError(f'exclusive group conflict: {item.exclusive}')
            groups.add(item.exclusive)
        for spec in item.state:
            if (not spec.name.isidentifier() or spec.name.startswith('_') or spec.name in base
                    or spec.name in inputs
                    or spec.name in state or spec.name in ('nenv', 'dtype') or hasattr(Data, spec.name)):
                raise ValueError(f'invalid or duplicate state field: {spec.name}')
            if spec.kind not in ('real', 'int', 'bool', 'uint32', 'uint64'):
                raise ValueError(f'unknown state kind: {spec.kind}')
            layout.field_shapes(spec, model)
            state.add(spec.name)
    phases = [item.phase for item in extensions]
    for phase in ('replace_com_pos', 'replace_acceleration', 'solve_integrate'):
        if phases.count(phase) > 1:
            raise ValueError(f'conflicting replacements: {phase}')
    if 'solve_integrate' in phases and ('solve' in phases or 'integrated' in phases):
        raise ValueError('solve_integrate replaces both solve and integrated')
    producers = [item for item in extensions if 'qfrc_coupling' in ports[id(item)][1]]
    if 'replace_acceleration' in phases or 'coupling' in phases:
        if len(producers) != 1 or producers[0].phase != 'coupling' or 'replace_acceleration' not in phases:
            raise ValueError('coupling requires a unique qfrc_coupling producer and replacement acceleration')
        load = next((spec for spec in producers[0].state if spec.name == 'qfrc_coupling'), None)
        if load is None or load.kind != 'real' or layout.field_shapes(load, model)[0] != (model.nv,):
            raise ValueError('qfrc_coupling requires a real (nv,) field')
        if 'qfrc_coupling' in ports[id(producers[0])][0]:
            raise ValueError('coupling cannot accumulate a previous load')
    if sum(item.phase == 'solve' for item in extensions) > 1:
        raise ValueError('only one replacement solver is allowed')
    if sum(item.phase == 'integrated' for item in extensions) > 1:
        raise ValueError('only one integrated step is allowed')
    drives = [item for item in extensions if item.phase in plan.DRIVE_PHASES]
    if len(drives) > 1 or (drives and 'explicit_actuator' in names):
        raise ValueError('conflicting drive extensions')
    for item in extensions:
        binding = item.binding
        reads, writes = ports[id(item)]
        unknown = set(reads + writes) - base.keys() - state
        if unknown:
            raise ValueError(f'unknown extension fields: {sorted(unknown)}')
        outputs = set(writes)
        if 'coupling' in phases and 'qfrc_coupling' in reads:
            if item.phase in ('pre_step', 'replace_com_pos', 'material', 'post_assembly', *plan.DRIVE_PHASES) or (
                    item.phase == 'coupling' and 'qfrc_coupling' not in writers):
                raise ValueError(f'{item.phase} reads qfrc_coupling before production')
        if item.phase in ('replace_com_pos', 'replace_acceleration', 'post_assembly'):
            if not _OUTPUTS[item.phase] <= outputs:
                raise ValueError(f'missing {item.phase} outputs')
        if item.phase == 'replace_acceleration' and not set(reads).issuperset(
                (*plan.ACCELERATION.reads, 'qfrc_coupling')):
            raise ValueError('replacement acceleration requires applied and coupling loads')
        if item.phase == 'solve_integrate' and not plan.JOINT_OUTPUTS <= outputs:
            raise ValueError('missing solve_integrate outputs')
        if binding.segment == plan.JOINT.segment and binding != plan.JOINT:
            raise ValueError('incomplete tgs_integrated_solve binding')
        if item.phase == 'post_assembly':
            targets = set(reads) & {'normal_velocity', 'restitution_target'}
            for source in extensions:
                if source.phase == 'material':
                    targets.difference_update(ports[id(source)][1])
            if targets:
                raise ValueError(f'missing same-frame material outputs: {sorted(targets)}')
        if item.phase in ('replace_com_pos', 'material'):
            for source in extensions:
                if source is item or source.phase == 'pre_step':
                    continue
                if source.phase == item.phase and set(ports[id(source)][1]) <= writers:
                    continue
                late = set(reads).intersection(state, ports[id(source)][1])
                if late:
                    raise ValueError(f'{item.phase} reads fields before production: {sorted(late)}')
        if item.phase == 'solve' and not {'qacc', 'qfrc_constraint'} <= outputs:
            raise ValueError('solver must produce qacc and qfrc_constraint')
        if item.phase == 'integrated' and not plan.INTEGRATED_OUTPUTS <= outputs:
            raise ValueError('integrated step must produce qpos, qvel and time')
        if item.phase == 'replace_actuation':
            required = {'qfrc_actuator', 'actuator_force'}
            if model.na and 'act' not in outputs:
                required.add('act_dot')
            if required - outputs:
                raise ValueError(f'missing replacement drive outputs: {sorted(required - outputs)}')
        if item.phase == 'post_actuation' and not outputs.intersection(plan.DRIVE_OUTPUTS):
            raise ValueError('post_actuation requires a drive output')
        allowed = _OUTPUTS[item.phase]
        if item.phase == 'replace_com_pos':
            # A centre-of-mass pass with body records also publishes the record centre of mass.
            allowed = allowed | plan.COM_POS_EXTRA
        if item.phase in ('post_assembly', 'coupling', 'solve_integrate'):
            allowed = allowed | {spec.name for spec in item.state}
        elif item.phase not in ('material', 'replace_com_pos', 'replace_acceleration'):
            allowed = allowed | state
        if outputs - allowed:
            raise ValueError(f'protected outputs: {sorted(outputs - allowed)}')
        if writers & outputs:
            raise ValueError(f'duplicate commit: {sorted(writers & outputs)}')
        writers.update(outputs)


def with_extensions(model: Model, *extensions: StepExtension | RenderChain) -> Model:
    """Return a new immutable model with its own plan and kernel caches."""
    if not extensions:
        return model
    return _declare(model, (*declarations(model), *extensions), extensions)


def _declare(model, items, extensions):
    """``model`` declaring ``items``, in that order; ``extensions`` are those of them it does not declare yet."""
    stat = {**model.stat, plan.EXTENSION_KEY: items}
    for item in extensions:
        if isinstance(item, StepExtension):
            if not isinstance(item.static_config, tuple):
                raise ValueError('static_config must be a tuple of key/value pairs')
            for key, value in item.static_config:
                if not isinstance(key, str) or not key or key in stat or key == plan.RK4_LEAVES:
                    raise ValueError(f'invalid or duplicate static key: {key}')
                stat[key] = value.copy() if isinstance(value, np.ndarray) else value
    arrays, sizes = model.arrays, model.sizes
    if any(isinstance(item, StepExtension) and item.phase == 'replace_com_pos' for item in extensions):
        if np.any(model.dof_simplenum):
            rows = np.repeat(np.arange(model.nv, dtype=np.int32), model.M_rownnz)
            stat[_COMPILED_MASS] = np.stack((rows, np.asarray(model.M_colind, np.int32)))
            full = _full_mass_layout(model)
            arrays = {**arrays, **full}
            sizes = {**sizes, 'nC': int(full['M_colind'].size)}
        else:
            arrays = {**arrays, 'dof_simplenum': np.zeros_like(model.dof_simplenum)}
    configured = replace(model, stat=stat, arrays=arrays, sizes=sizes)
    _validate(configured, items)
    return configured


# model.stat key: a (2, nC) array, row and column of every M address of the compiled layout. It is kept
# when a declared centre-of-mass pass replaced the layout, so that a batch placed before can be moved.
_COMPILED_MASS = 'compiled_mass_layout'


def _full_mass_layout(model):
    """The mass-matrix layout of ``model`` with no simple dofs, as the model compiler builds it.

    A simple body (a root body, or a child of a fixed child of the world, whose centre of mass is
    at its origin and whose inertial frame is unrotated) gets diagonal mass-matrix rows. A declared
    centre-of-mass pass may move its centre of mass or rotate its inertia, which couples its own
    dofs, so the whole layout is rebuilt as for ``<body simple="false">``: row ``i`` holds the
    ancestors of dof ``i`` in increasing order, then ``i``. Returns ``dof_simplenum`` (all zero),
    ``M_rownnz``, ``M_rowadr``, ``M_colind`` and the maps ``mapM2D``, ``mapD2M`` and ``mapM2M``.
    """
    nv = model.nv
    parent = np.asarray(model.dof_parentid)
    columns = []
    for dof in range(nv):
        chain, ancestor = [dof], int(parent[dof])
        while ancestor >= 0:
            chain.append(ancestor)
            ancestor = int(parent[ancestor])
        columns.append(chain[::-1])
    rownnz = np.asarray([len(row) for row in columns], np.int32)
    rowadr = np.zeros(nv, np.int32)
    rowadr[1:] = np.cumsum(rownnz)[:-1]
    colind = np.asarray([col for row in columns for col in row], np.int32)
    address = {(row, col): int(rowadr[row]) + index for row in range(nv) for index, col in enumerate(columns[row])}
    # mapD2M: for each M address, its entry of the full symmetric layout D (mju_sparseMap).
    d_entries = [(row, int(model.D_colind[k])) for row in range(nv)
                 for k in range(int(model.D_rowadr[row]), int(model.D_rowadr[row] + model.D_rownnz[row]))]
    full = {entry: k for k, entry in enumerate(d_entries)}
    map_d2m = np.asarray([full[row, col] for row in range(nv) for col in columns[row]], np.int32)
    # mapM2D: for each D address, its M entry of the lower triangle (mju_lower2SymMap; every entry is present).
    map_m2d = np.asarray([address[max(row, col), min(row, col)] for row, col in d_entries], np.int32)
    # mapM2M: for each M address, its entry of the legacy layout (copyM2Sparse): diagonal at dof_Madr,
    # then the ancestors from the parent upward.
    madr = np.asarray(model.dof_Madr)
    map_m2m = np.empty(colind.size, np.int32)
    for row in range(nv):
        for offset, col in enumerate(reversed(columns[row])):
            map_m2m[address[row, col]] = int(madr[row]) + offset
    return {'dof_simplenum': np.zeros_like(model.dof_simplenum), 'M_rownnz': rownnz, 'M_rowadr': rowadr,
            'M_colind': colind, 'mapM2D': map_m2d, 'mapD2M': map_d2m, 'mapM2M': map_m2m}


def _fit_mass_layout(model, data):
    """``data`` with its ``M`` and ``qLD`` moved to the mass-matrix layout of ``model``.

    A declared centre-of-mass pass rebuilds the layout (:func:`_full_mass_layout`); a batch placed
    before that holds the compiled one. Every compiled entry keeps its value and the new entries,
    which couple the dofs of a simple body, start at zero: that is exact for both the matrix and its
    factor, because a simple body's dofs have no ancestors outside the body. The next forward or step
    recomputes both. ``data`` is returned unchanged when it already fits; it is never changed in place.
    """
    compiled = model.stat.get(_COMPILED_MASS)
    if compiled is None or data is None:
        return data
    rows, cols = compiled
    target = (int(model.nC),)
    resident = hasattr(data, 'tensors')
    if resident and getattr(data, 'shards', ()):
        return data                     # bind_batch refuses topic extensions on state split across cores
    current = data.fields['M'][0] if resident else data.M.shape[1:]
    if tuple(current) == target:
        return data
    if tuple(current) != (rows.size,):
        raise ValueError(f'the batch mass matrix has {current} entries; expected {rows.size} or {target[0]}')
    columns = {}
    for row in range(model.nv):
        start = int(model.M_rowadr[row])
        for address in range(start, start + int(model.M_rownnz[row])):
            columns[row, int(model.M_colind[address])] = address
    index = np.asarray([columns[int(row), int(col)] for row, col in zip(rows, cols, strict=True)], np.intp)

    def moved(values):
        result = np.zeros((values.shape[0], *target), values.dtype)
        result[:, index] = values
        return result

    if not resident:
        changed = {}
        for name in ('M', 'qLD'):
            values = getattr(data, name)
            if not values.flags.writeable and not any(values.strides) and values.size and values.flat[0] == 0:
                changed[name] = np.broadcast_to(loader._initial(values.dtype, 0), (data.nenv, *target))
            else:
                changed[name] = moved(np.asarray(values))
        return data.replace(**changed)
    from neuron_sim.runtime import device as _device

    placed = data.replace(fields=data.fields.copy(), tensors=data.tensors.copy(), initial=data.initial.copy(),
                          written=set(data.written))
    size = placed.batch_rows
    for name in ('M', 'qLD'):
        values = moved(_device.read_field(data, name))
        placed.fields[name] = (target, data.fields[name][1])
        placed.initial.pop(name, None)
        placed.written.discard(name)
        batches = placed.tensors[name] = []
        for start in range(0, placed.nenv, size):
            batch = values[start:start + size]
            if len(batch) < size:
                batch = np.concatenate((batch, np.broadcast_to(values[0], (size - len(batch), *target))))
            batches.append(_device._upload_local(placed, batch, name, None))
    return placed


def _host_initial(items, initial):
    """The host reset table: ``{field: initial value}`` of every declared field that ``Sim.reset`` restores.

    That is the state of every step extension (its initial array, or the zero of its spec) and every input of
    a render chain (``raster_uv``, ``geom_matid`` and the render state of the terms). On device "trainium"
    ``bind_batch`` keeps the same fields in the device reset table, so a plain ``Sim.reset`` restores the same
    fields on every device.
    """
    table = {spec.name: initial[spec.name].copy() if spec.name in initial else spec.zero
             for item in items if isinstance(item, StepExtension) for spec in item.state}
    for spec in input_specs(items):
        table[spec.name] = initial[spec.name].copy() if spec.name in initial else spec.zero
    return table


def input_specs(items):
    """``FieldSpec`` of every render chain input of ``items`` (or of a model's declarations), in order, once each.

    Render chain inputs (``raster_uv``, ``geom_matid``, the render state of the terms) are per-environment
    batch fields, like step extension state, but ``bind_batch`` requires their values: they have no zero
    start.
    """
    if isinstance(items, Model):
        items = declarations(items)
    specs = {}
    for item in items:
        if isinstance(item, RenderChain):
            for spec in item.inputs:
                specs.setdefault(spec.name, spec)
    return tuple(specs.values())


def read_inputs(sim):
    """Snapshot the render chain inputs of ``sim``: ``{field: (nenv, ...) array}``, copies.

    These are the arrays ``bind_batch`` requires besides the step extension state that :func:`read_state`
    returns, so ``bind_batch(model, data, **read_state(sim), **read_inputs(sim))`` binds a batch that holds
    the live values of every declared field.
    """
    names = [spec.name for spec in input_specs(sim._model)]
    if not names:
        return {}
    if sim._adapter:
        return sim._read(*names)
    return {name: getattr(sim._data, name).copy() for name in names}


def enable(sim, *extensions: StepExtension | RenderChain, **initial: np.ndarray):
    """Configure a public Sim once, before its first extended forward or step."""
    if declarations(sim._model):
        raise ValueError('Sim extensions already enabled')
    model = with_extensions(sim._model, *extensions)
    plan.build_plan(model)
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
    sim._model, sim._data = model, bind_batch(model, _fit_mass_layout(model, sim._data), **initial)
    if sim._device != 'trn':
        sim._step_initial = _host_initial(extensions, initial)


def compose(sim, model, items, **initial: np.ndarray):
    """Declare ``items`` on ``model`` in the given order and bind one batch for all of them (``Sim.attach``).

    ``model`` may already declare some of ``items`` (topic ``prepare`` hooks do); ``items`` holds
    every item, declared already or not, in the order the step advances them, so the whole
    sequence is checked once. ``initial`` gives initial arrays by field name for all of them;
    ``sim.reset`` restores those (and the zero of every other declared field) on the host.
    """
    present = declarations(model)
    items = tuple(items)
    new = tuple(item for item in items if not any(item is old for old in present))
    if len(items) - len(new) != len(present) or len({id(item) for item in items}) != len(items):
        raise ValueError('the composed extensions must hold every declared item once')
    if new or any(item is not old for item, old in zip(items, present, strict=False)):
        model = _declare(model, items, new)
    plan.build_plan(model)
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
    sim._model, sim._data = model, bind_batch(model, _fit_mass_layout(model, sim._data), **initial)
    if sim._device != 'trn':
        sim._step_initial = _host_initial(items, initial)


def reset(sim, env_ids=None, **kwargs):
    """Restore the selected environments, including declared history and inputs.

    ``Sim.reset`` already restores the declared state from the reset table on every device, then draws the
    new random episode and runs the reset-mode terms, so nothing is written back after it.
    """
    sim.reset(sim._env_ids(env_ids), **kwargs)


def qualified_names(sim, topic):
    """``{name: field}`` of the fields of ``topic`` that ``Sim.attach`` stores under a topic-qualified name."""
    return dict(getattr(sim, '_qualified', {}).get(topic, {}))


def read_state(sim, topic=None, names=None):
    """Snapshot declared state, excluding render inputs (:func:`read_inputs`) and implementation scratch.

    With ``topic``, the fields of that topic stored under a topic-qualified name (``Sim.attach``) are
    returned under the names the topic declared. With ``names`` (declared names), only those fields are read
    (on trainium each field is a copy from the device, so a term that reads one field does not copy them all).
    """
    specs = [spec for item in declarations(sim._model) if isinstance(item, StepExtension) for spec in item.state]
    if names is not None:
        stored = qualified_names(sim, topic) if topic is not None else {}
        wanted = {stored.get(name, name) for name in names}
        specs = [spec for spec in specs if spec.name in wanted]
    if sim._adapter:
        # The stored values, piece geom ids included: a snapshot must restore what the step stores.
        result = sim._read(*(spec.name for spec in specs))
        for spec in specs:
            if spec.kind == 'uint64':
                result[spec.name] = result[spec.name].view(np.uint64)[..., 0]
    else:
        result = {spec.name: getattr(sim._data, spec.name).copy() for spec in specs}
    if topic is None:
        return result
    short = {field: name for name, field in qualified_names(sim, topic).items()}
    return {short.get(name, name): value for name, value in result.items()}


def write_uv(sim, raster_uv: np.ndarray):
    """Replace the texture input for subsequent steps; never modify a published image.

    On the host a value that is not an array of the batch dtype raises InvalidTypeError (also a TypeError) and a
    wrong shape raises ShapeError (also a ValueError), the classes ``Sim.write`` raises on trainium.
    """
    if not any(isinstance(item, RenderChain) and UV in item.inputs for item in declarations(sim._model)):
        raise ValueError('no raster_uv input declared')
    if sim._adapter:
        sim.write(raster_uv=raster_uv)
        return
    current = sim._data.raster_uv
    if not isinstance(raster_uv, np.ndarray) or raster_uv.dtype != current.dtype:
        from neuron_sim.errors import InvalidTypeError

        what = type(raster_uv).__name__ if not isinstance(raster_uv, np.ndarray) else f'dtype {raster_uv.dtype}'
        raise InvalidTypeError(f'raster_uv must be a NumPy array with dtype {current.dtype}; got {what}')
    if raster_uv.shape != current.shape:
        from neuron_sim.errors import ShapeError

        raise ShapeError(f'raster_uv must have shape {current.shape}, got {raster_uv.shape}')
    sim._data = sim._data.replace(raster_uv=raster_uv.copy())
