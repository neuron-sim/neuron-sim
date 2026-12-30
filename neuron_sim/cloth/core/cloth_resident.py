"""G=1 cloth leaves over private cloth device fields and material-order controls.

``build(..., applied=True)`` adds the optional cloth field ``cloth_applied_force`` (node, 3) to the program, as the
wired cloth step takes it: the nodes leaf adds it, on the live node slots, to the external force of the step and
commits it as zero. Without it (the default) the program and its SBUF use are those of the plain cloth step, so a
scene without a cloth load term pays nothing. The simulator runs these leaves too (``cloth_step_entry.build``).

One environment lives in one SBUF partition. The leaves read faces, hinges and seams by slot number with gathers
and sum their endpoint forces back onto the node slots over the material fans (``cloth_batch_state._gather``,
``_fan_sums``), so a leaf needs a few hundred bytes per face or hinge, and evaluates them in blocks when the whole
sheet does not fit (``cloth_batch_state._fit``). A parameter with the same value on every face, hinge or seam is
packed once. The step runs as four leaves (faces, history, sums, nodes) with their intermediate fields in device
memory. A sheet of up to 20 x 20 vertices keeps every table in the partition; a larger one leaves its tables in
HBM (``cloth_batch_state.Table``), read and written a block at a time, so the bytes per partition stop growing
with the sheet (64 x 64 and 128 x 128 build) and the instructions grow instead.
"""

from dataclasses import dataclass, replace
from functools import partial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime import conv as _conv, device as _device
from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
from neuron_sim.cloth.core import cloth_step_state as state

OPERATOR = Operator(
    name="cloth_resident",
    summary="Resident cloth advance as G=1 leaves over private device fields and material-order controls.",
    reference=(),
    kernel=("build", "BINDING", "APPLIED", "binding", "Plan", "public_plan"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

BINDING = replace(entry.BINDING, segment='cloth_resident')
APPLIED = 'cloth_applied_force'
# slot tables of node numbers that the leaves read only through batch._flat
_COLUMNS = frozenset(('faces', 'hinges', 'seam_edges'))
# material parameters the kernels read only through gathers by element (batch._gather), so one row stands for all
# when every element has the same value
# the most values ``_prepare`` passes through SBUF at a time
_COPY = 4096
_UNIFORM = frozenset((*entry._FACE, *('hinge_' + name for name in batch._CREASE),
                     *('seam_' + name for name in batch._SEAM)))


def binding(base=BINDING, applied=False):
    """``base`` with ``cloth_applied_force`` read and written when ``applied``."""
    if not applied:
        return base
    return replace(base, reads=base.reads + (APPLIED,), writes=base.writes + (APPLIED,))


def _store(cx, integers=()):
    """The ``store`` of ``batch._blocks`` for a leaf: an output of more rows than ``cx.block`` is written to HBM a
    block at a time (``batch._output``); ``integers`` names the int32 outputs. None when every table is in SBUF."""
    block = batch._block(cx)
    if block is None:
        return None

    def store(name, rows, width):
        return batch._output(cx, rows, width, name in integers) if rows > block else None

    return store


def _slots(cx, ids, chunk=None):
    """The storage slot of each material element (``batch._inverse``), for the sums leaf: one tile, or a kernel
    output written ``chunk`` material rows at a time when it has more rows than ``cx.block``."""
    total = ids.shape[0]
    store = _store(cx)
    table = store and store('slot', total, 1)
    if table is None:
        return batch._inverse(cx, ids)
    for start, count in batch._chunks(total, chunk):
        part = batch._inverse(cx, ids, start, count)
        batch._store(cx, table, start, part)
        cx.release(part)
    return table


def _faces(cx, model, chunk=None):
    """The faces leaf: membrane and air forces at the face corners, in storage order, and the slot of each
    material face; the sums leaf adds them onto the nodes."""
    store = _store(cx)
    outputs, _, ids = entry._face_pass(cx, model, chunk, cx.fields['face_live'], store)
    return dict(triangle_force=outputs['corners'], face_air=outputs['air'], face_slot=_slots(cx, ids, chunk))


def _history(cx, model, chunk=None):
    """The history leaf: crease history and seam damage of each hinge and seam, their endpoint forces in storage
    order and the slot of each material hinge and seam; the sums leaf adds the forces onto the nodes."""
    fields = cx.fields
    enable = None
    if model.nhinge:
        sides = np.asarray(model.binding.initial.sides)[:, :, 0]
        tables = [batch._constant(cx, sides[:, side]) for side in range(2)]

        def enable(part):
            # a hinge bends only while both of its material faces are live; the two sides' faces are gathered
            # together (batch._gather_many) and their liveness in one gather of both columns
            count = part.shape[0]
            faces = cx.temp(2 * count, 1)
            for side, face in enumerate(batch._gather_many(cx, tables, part)):
                cx.issue('copy', faces.rows(side * count, count), face)
                cx.release(face)
            lives = batch._gather(cx, fields['face_live'], faces)
            cx.release(faces)
            live = cx.binary('mul', lives.rows(0, count), lives.rows(count, count))
            cx.release(lives)
            return live

    stores = {group: _store(cx, ('active',) if group == 'seam' else ()) for group in ('hinge', 'seam')}
    store = None if stores['hinge'] is None else (lambda group, name, rows, width: stores[group](name, rows, width))
    passes = batch._load_pass(cx, model.binding, batch._STEP_LOADS, chunk, enable, store)
    result = {}
    if 'hinge' in passes:
        outputs, _, ids = passes['hinge']
        result.update(bending_force=outputs['force'], rest_angle=outputs['rest_angle'],
                      hinge_end=outputs['node_force'], hinge_slot=_slots(cx, ids, chunk))
    if 'seam' in passes:
        outputs, _, ids = passes['seam']
        result.update(point_force=outputs['point_force'], seam_active=outputs['active'],
                      seam_damage=outputs['damage'], seam_end=outputs['node_force'], seam_slot=_slots(cx, ids, chunk))
    return result


# the node sums of the sums leaf: (group, endpoint slot table, slot of each material element, endpoint values, sums)
# the sums leaf's count of the used rows its block schedule left out (``_sums``), one value per environment
_MISSED = 'sums_missed'
_SUMS = (('face', 'faces', 'face_slot', ('face_air', 'triangle_force'), ('wind_force', 'membrane_force')),
         ('hinge', 'hinges', 'hinge_slot', ('hinge_end',), ('hinge_force',)),
         ('seam', 'seam_edges', 'seam_slot', ('seam_end',), ('seam_force',)))


def _sums(cx, model, chunk=None, scheduled=True):
    """The sums leaf: the endpoint forces of the faces, hinges and seams summed onto the node slots over the
    material fans (``batch._fan_sums``), ``chunk`` nodes at a time.

    With tables in HBM and ``scheduled``, each gather reads only the blocks the reference layout reaches
    (``batch._fan_schedule``) when that leaves blocks out, and the leaf also writes ``_MISSED``: per environment the
    number of used rows the schedule did not cover (0.0 for a state in a reference layout). The runtime runs the
    leaf's full version (``scheduled=False``) on a batch where it is not 0 (``resident_plan.Leaf.repair``)."""
    fields = cx.fields
    groups = [(group, batch._endpoints(cx, fields[references]), fields[slots], [fields[name] for name in values],
               sums) for group, references, slots, values, sums in _SUMS if references in fields]
    schedule, saved = ({}, 0) if batch._block(cx) is None or not scheduled else \
        batch._fan_schedule(model.binding, model.nnode, chunk, batch._block(cx))
    missed = cx.binary('fill', cx.temp(1, 1), 0.) if saved else None

    def emit(start, count):
        vertex, known, nodes = batch._node_rows(cx, fields['node_id'], start, count)
        rows = cx.binary('fill', nodes, 0.) if saved else None
        result = {}
        for group, endpoints, slots, values, sums in groups:
            def site(column, name, group=group):
                return schedule.get((group, start, column, name))

            totals = batch._fan_sums(cx, model.binding, group, values, endpoints, slots, vertex, known, nodes,
                                     site if saved else None, rows)
            result.update(zip(sums, totals, strict=True))
        if saved:
            # the rows' misses summed into the leaf's count: (count, 1) read as one row, then its sum
            across = batch._issue(cx, 'reshape', cx.temp(1, count), rows)
            total = cx.temp(1, 1)
            cx.issue('sum_cols', total, across)
            cx.issue('add', missed, missed, total)
            batch._release(cx, rows, across, total)
        return result

    result = batch._blocks(cx, model.nnode, chunk, emit, _store(cx))
    if saved:
        result[_MISSED] = missed
    return result


def _nodes(cx, model, chunk=None):
    """The nodes leaf: external and total force and the semi-implicit node step, ``chunk`` nodes at a time."""
    fields = cx.fields

    def emit(start, count):
        block = {name: batch._rows(cx, tile, start, count) if name != 'count' else tile
                 for name, tile in fields.items() if not name.endswith('_params')}
        nodes = batch._index(cx, count)
        if start:
            cx.issue('offset', nodes, nodes, float(start))
        live = batch._prefix(cx, nodes, block['count'])
        external = block['wind_force'] if model.nface else cx.binary('fill', block['position'], 0.)
        if model.nseam:
            external = cx.binary('add', external, block['seam_force'])
        applied = {}
        if APPLIED in block:
            # the wired host step adds the accumulator on the live slots after the stitch and air forces, then
            # zeroes it
            external = cx.binary('add', external, batch._choose(cx, live, block[APPLIED], 0.))
            applied[APPLIED] = cx.binary('fill', block[APPLIED], 0.)
        total = cx.binary('add', external, block['membrane_force']) if model.nface else external
        if model.nhinge:
            total = cx.binary('add', total, block['hinge_force'])
        cx.fields = dict(block, external_force=total, fixed=cx.select(live, block['fixed'], 1.),
                         velocity=batch._choose(cx, live, block['velocity'], 0.),
                         target_position=block['position'], target_velocity=cx.binary('fill', block['velocity'], 0.))
        empty = np.empty((0, 3), int)
        motion = cloth_node_step.emit(cx, (count, empty, empty))
        result = dict(zip(cloth_node_step.BINDING.writes, motion, strict=True))
        result['velocity'] = batch._choose(cx, live, result['velocity'], block['velocity'])
        cx.fields = fields
        return dict(external_force=external, **result, **applied)

    return batch._blocks(cx, model.nnode, chunk, emit, _store(cx))


def _kernel(name, model, inputs, constants, emit, *, cast_integers=True, block=None):
    """One leaf kernel: ``inputs`` {port: (rows, width, integer)} (the packed ``<name>_params`` last, which holds
    ``constants`` in turn) and ``emit(cx, model)`` -> {port: tile or ``batch.Table`` output}.

    With ``block`` (``batch._CHUNKS``) an input of more rows than ``block`` stays in HBM as a ``batch.Table``, and
    so does every constant of more rows; the leaf reads them a block at a time. The kernel's ``cloth_outputs``
    gives the shape and type of each output: {port: (rows, width, integer)}."""
    cx = _conv.Context(1)
    cx.block = block
    loads = []
    packed = name + '_params'
    for index, (port, (rows, width, integer)) in enumerate(inputs.items()):
        source = batch._hbm(cx, ('input', index))
        if block is not None and (rows > block or port == packed):
            cx.fields[port] = batch.Table(source, 0, rows, width, integer)
            continue
        cx.fields[port] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
        loads.append((index, cx.fields[port].slot))
    for port, (_, width, integer) in inputs.items():
        # the slot tables the leaves read only as one column (batch._flat) become float in that copy
        if (integer and cast_integers and not (port in _COLUMNS and width > 1)
                and isinstance(cx.fields[port], _conv.Tile)):
            cx.fields[port] = cx.binary('copy', cx.fields[port])
    offset = 0
    for port, (rows, width, _) in constants.items():
        source = cx.fields[packed]
        if isinstance(source, batch.Table):
            table = batch.Table(source.source, offset, rows, width)
            cx.fields[port] = table if rows > block else batch._load(cx, table)
        else:
            cx.fields[port] = batch._flat(cx, source.rows(offset, rows * width), width)
        offset += rows * width
    outputs = emit(cx, model)
    if 'seam_active' in outputs and isinstance(outputs['seam_active'], _conv.Tile):
        active = cx.temp(model.nseam, 1, nl.int32)
        cx.issue('copy', active, outputs['seam_active'])
        outputs['seam_active'] = active
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    entries = tuple(getattr(cx, 'hbm', ()))
    results = tuple((tile.slot, None) if isinstance(tile, _conv.Tile) else (None, tile.source)
                    for tile in outputs.values())
    count = len(inputs)
    if count > 16:
        raise ValueError(f'cloth_{name}: {count} inputs, the kernel takes at most 16')
    cx.instructions['DMA'] += len(loads) + sum(slot is not None for slot, _ in results)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'cloth_{name}: {cx.slot_bytes} bytes per partition exceed {_conv.CAPACITY}')

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        tensors = batch._hbm_tensors(entries, args)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, slot in loads:
            nisa.dma_copy(dst=slots[slot], src=args[index])
        batch._execute_ops(slots, ops, tensors)
        values = []
        for slot, source in results:
            if slot is None:
                values.append(tensors[source])
                continue
            out = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            values.append(out)
        return tuple(values)

    result = _conv.Kernel('cloth_' + name, tuple(f'arg{index}' for index in range(count)), tuple(outputs), 1,
                          cx.instructions, cx.slot_bytes, kernel,
                          tuple((128, 1, rows, width) for rows, width, _ in inputs.values()),
                          tuple(np.int32 if integer else np.float32 for _, _, integer in inputs.values()),
                          input_names=tuple(inputs))
    result.cloth_layout = (getattr(emit, 'keywords', {}).get('chunk'), block)
    result.cloth_outputs = {port: (tile.shape[0], tile.shape[1],
                                   (cx.dtypes[tile.slot] == nl.int32) if isinstance(tile, _conv.Tile) else tile.integer)
                            for port, tile in outputs.items()}
    return result


@dataclass(frozen=True)
class Plan:
    model: state.ClothModel
    program: resident.Program
    parameters: dict
    binding: object = BINDING

    def upload(self, snapshot, face_live=True, applied=None):
        """One initial transfer. face_live is a material-order, per-environment input; ``applied`` the
        ``cloth_applied_force`` (nenv, nnode, 3) of a program built with it (zero when None)."""
        state._check(self.model, snapshot)
        if not snapshot.nenv:
            raise ValueError('expected nonempty cloth snapshot')
        data = _device.DeviceData(snapshot.nenv, snapshot.dtype, {}, {}, {})
        arrays = dict(vars(snapshot), **self.parameters, face_live=np.asarray(face_live, bool))
        rows = np.arange(snapshot.nenv + (-snapshot.nenv) % 128).reshape(-1, 128)
        rows[rows >= snapshot.nenv] = 0
        extra = (APPLIED,) if APPLIED in self.binding.reads else ()
        if extra:
            value = np.zeros_like(snapshot.position) if applied is None else applied
            arrays[APPLIED] = np.asarray(value, np.float32).reshape(snapshot.position.shape)
        elif applied is not None:
            raise ValueError('this cloth program takes no cloth_applied_force; build it with applied=True')
        for name in (*state.STATE, *state.SCRATCH, *extra, *self.parameters, 'face_live'):
            array = arrays[name]
            if name in self.parameters or name == 'face_live':
                shape = (self.model.nface,) if name == 'face_live' else array.shape
                array = np.broadcast_to(array, (snapshot.nenv, *shape))
            data.fields[name] = (array.shape[1:], array.dtype)
            tensors = data.tensors[name] = []
            if array.size:
                for indices in rows:
                    tensors.append(None if name in state.SCRATCH else _device._upload_batch(array[indices], name, None))
        return resident.Bound(self.program, data)


def build(m, G=1, *, applied=False, uniform=True):
    """Specialize the formal emitters without registering private fields in layout.table.

    ``m`` is a bound material (``cloth_step_entry.kernel.bind``) or a cloth model (bound with the default
    parameters); either gives this module's ``Plan``, which ``Plan.upload`` runs on its own batch. The
    model of a Sim with cloth attached gives instead the public ``resident_plan.Plan`` of the attached
    cloth advance (``public_plan`` of its frozen material), the root that
    ``ns.ops.run('cloth_resident', model, data, device='trainium')`` runs on the Sim's device batch.
    With ``applied`` the program also takes and commits ``cloth_applied_force`` (module docstring). With
    ``uniform=False`` every parameter keeps one row per element even when all rows are equal, so the kernels
    depend on the model's sizes only and any parameter values may be written to their packed inputs (each
    kernel's ``cloth_params`` lists the packing).
    """
    if not isinstance(m, (batch.Bound, state.ClothModel)):
        return entry.build_resident(m, G)
    model, params = (m if isinstance(m, batch.Bound) else entry.bind(m)).model
    if G != 1 or not model.nnode:
        raise ValueError('resident cloth requires G=1 and positive node capacity')
    public = binding(BINDING, applied)
    sizes = batch._specs(model.binding)
    loads = batch._load_specs(model.binding)
    sizes.update(loads, dt=sizes['mass'], damping=sizes['mass'], face_live=(model.nface, 1, True))
    params = dict(params)
    specs, slots, commits, parameters, steps = {}, {}, {}, {}, []
    produced = {}
    for field in state.FIELDS:
        shape = layout.field_shapes(field, model)[0]
        if 0 not in shape:
            specs[field.name] = resident.Tensor(shape, np.float32 if field.kind == 'real' else np.int32)
    if applied:
        sizes[APPLIED] = sizes['position']
        specs[APPLIED] = specs['position']

    def stage(name, emit, ports, layouts=None):
        constants = {key: sizes[key] for key in ports if key in params}
        inputs = {key: sizes[key] for key in ports if key not in constants}
        values = {}
        for key, (rows, width, integer) in constants.items():
            value = np.broadcast_to(params[key], (rows, width) if width != 1 else (rows,)).reshape(rows, width)
            if uniform and key in _UNIFORM and rows > 1 and (value == value[:1]).all():
                # the same value for every element: one row, which the kernel's gathers copy to every row
                value = value[:1]
                constants[key] = (1, width, integer)
            values[key] = value.ravel()
        packed = name + '_params'
        if values:
            parameters[packed] = np.concatenate(list(values.values()))
            parameters[packed].setflags(write=False)
            inputs[packed] = (parameters[packed].size, 1, False)
            specs[packed] = resident.Tensor(parameters[packed].shape)
        kernel = batch._fit(lambda layout: _kernel(name, model, inputs, constants, partial(emit, chunk=layout[0]),
                                                   block=layout[1]), layouts)
        kernel.cloth_params = tuple((key, rows, width) for key, (rows, width, _) in constants.items())
        if _MISSED in kernel.writes:
            # the leaf's full version, which the runtime runs on a batch whose state the block schedule does not
            # cover (resident_plan.repair_of): the same inputs, every output but the count, in the layout of the
            # other leaves (``_CHUNKS``)
            full = batch._fit(lambda layout: _kernel(name, model, inputs, constants,
                                                     partial(emit, chunk=layout[0], scheduled=False),
                                                     block=layout[1]))
            full.cloth_params = kernel.cloth_params
            full.repairs = kernel.segment
            kernel.repair = _MISSED, full
        # a field an earlier leaf of this program wrote is read in its new version
        sources = {key: produced.get(key, key if key in specs else 'next_' + key) for key in inputs}
        outputs = {}
        for port in kernel.writes:
            value = 'next_' + port
            rows, width, integer = sizes[port] = kernel.cloth_outputs[port]
            if port in public.writes:
                commits[port] = value
                specs[value] = specs[port]
            else:
                specs[value] = resident.Tensor((rows, width), np.int32 if integer else np.float32)
            outputs[port] = slots[value] = produced[port] = value
        steps.append(resident.Leaf(name, model, kernel, sources, outputs))

    if model.nface:
        specs['face_live'] = resident.Tensor((model.nface,), np.int32)
        tables = entry._reference_tables(model)
        params.update(tables)
        sizes.update({key: (len(table), 1, False) for key, table in tables.items()})
        for key in entry._FACE:
            sizes[key] = (model.nface, 3 if key == 'wind' else 1, False)
        stage('faces', _faces, ('position', 'velocity', 'face_id', 'faces', 'face_live', *tables, *entry._FACE))
    if model.nhinge or model.nseam:
        history = [key for key in loads if key != 'node_id' and (key != 'fixed' or model.nhinge)]
        if model.nhinge:
            history.append('face_live')
        stage('history', _history, history)
    sums = [port for group, references, slot, values, _ in _SUMS if references in sizes and sizes[references][0]
            for port in (references, slot, *values)]
    if sums:
        stage('sums', _sums, ('node_id', *sums), batch._sums_layouts())
    forces = [key for key in ('wind_force', 'membrane_force', 'hinge_force', 'seam_force') if key in sizes]
    stage('nodes', _nodes, ('position', 'velocity', 'mass', 'fixed', 'count', 'dt', 'damping', *forces,
                            *((APPLIED,) if applied else ())))
    for key in state.SCRATCH:
        specs.pop(key, None)
    return Plan(model, resident.Program(tuple(steps), specs, slots, commits), parameters, public)


def _prepare(plan, unchanged):
    """The first leaf of the public plan: ``unchanged`` {port: (rows, width, integer)} passed through, and the
    packed parameters and ``face_live`` (all live) written from the kernel's constants: runs of ``_COPY`` values
    through one SBUF tile, so it fits a partition whatever the size of the sheet."""
    cx = _conv.Context(1)
    copies = {}
    for index, (port, (rows, width, integer)) in enumerate(unchanged.items()):
        copies[port] = (batch._output(cx, rows * width, 1, integer),
                        batch.Table(batch._hbm(cx, ('input', index)), 0, rows * width, 1, integer))
    constants = {key: np.asarray(array, np.float32) for key, array in plan.parameters.items()}
    if plan.model.nface:
        constants['face_live'] = np.ones(plan.model.nface, np.float32)
    for key, array in constants.items():
        copies[key] = (batch._output(cx, array.size, 1, key == 'face_live'),
                       batch.Table(batch._hbm(cx, ('constant', array)), 0, array.size, 1))
    for target, source in copies.values():
        for start, count in batch._chunks(target.rows, _COPY):
            tile = batch._load(cx, source, start, count, convert=False)
            batch._store(cx, target, start, tile)
            cx.release(tile)
    entries, slots, ops = tuple(cx.hbm), (tuple(cx.shapes), tuple(cx.dtypes)), tuple(cx.ops)
    targets = tuple(target.source for target, _ in copies.values())

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        tensors = batch._hbm_tensors(entries, args)
        tiles = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(*slots, strict=True)]
        batch._execute_ops(tiles, ops, tensors)
        return tuple(tensors[index] for index in targets)

    if len(unchanged) > 16:
        raise ValueError(f'cloth_prepare: {len(unchanged)} inputs, the kernel takes at most 16')
    result = _conv.Kernel('cloth_prepare', tuple(f'arg{index}' for index in range(len(unchanged))), tuple(copies), 1,
                          cx.instructions, cx.slot_bytes, kernel,
                          tuple((128, 1, rows, width) for rows, width, _ in unchanged.values()),
                          tuple(np.int32 if integer else np.float32 for _, _, integer in unchanged.values()),
                          input_names=tuple(unchanged))
    result.cloth_outputs = {port: (target.rows, 1, target.integer) for port, (target, _) in copies.items()}
    return result


def public_plan(plan):
    """Keep packed materials private and publish all nonempty cloth state writes."""
    program = plan.program
    ports = plan.binding
    specs = program.specs
    sizes = batch._specs(plan.model.binding)
    unchanged = {key: sizes[key] for key in ports.writes if key in specs and key not in program.commits}

    kernel = _prepare(plan, unchanged)
    commits = dict(program.commits)
    commits.update({key: 'next_' + key for key in unchanged})
    outputs = {key: commits.get(key, key) for key in kernel.writes}
    constants = {key: specs[key] for key in outputs if key not in commits}
    steps = [resident.Stage('prepare', kernel, {key: key for key in unchanged}, outputs, auxiliary=constants)]
    values = {key: specs[key] for key in program.slots}
    values.update(constants)
    values.update({commits[key]: specs[key] for key in unchanged})
    for leaf in program.steps:
        auxiliary = {port: specs[value] for port, value in (leaf.inputs | leaf.outputs).items()
                     if port not in ports.reads + ports.writes}
        steps.append(resident.Stage(leaf.path, leaf.kernel, leaf.inputs, leaf.outputs, auxiliary=auxiliary))
    inputs = {key: key for key in ports.reads if key in specs}
    return resident.Plan(inputs, values, tuple(steps), commits)
