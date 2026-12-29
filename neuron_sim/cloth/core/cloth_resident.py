"""G=1 cloth leaves over private cloth device fields and material-order controls.

``build(..., applied=True)`` adds the optional cloth field ``cloth_applied_force`` (node, 3) to the program, as the
wired cloth step takes it: the nodes leaf adds it, on the live node slots, to the external force of the step and
commits it as zero. Without it (the default) the program and its SBUF use are those of the plain cloth step, so a
scene without a cloth load term pays nothing. The simulator runs these leaves too (``cloth_step_entry.build``).

One environment lives in one SBUF partition. The leaves read faces, hinges and seams by slot number with gathers
and sum their endpoint forces back onto the node slots over the material fans (``cloth_batch_state._gather``,
``_fan_sums``), so a leaf needs a few hundred bytes per face or hinge, and evaluates them in blocks when the whole
sheet does not fit (``cloth_batch_state._fit``). A parameter with the same value on every face, hinge or seam is
packed once. A flat sheet of 18 x 18 vertices fits; 19 x 19 is refused with ``CapacityError`` when the
program is built (the first step of a Sim).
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
_UNIFORM = frozenset((*entry._FACE, *('hinge_' + name for name in batch._CREASE),
                     *('seam_' + name for name in batch._SEAM)))


def binding(base=BINDING, applied=False):
    """``base`` with ``cloth_applied_force`` read and written when ``applied``."""
    if not applied:
        return base
    return replace(base, reads=base.reads + (APPLIED,), writes=base.writes + (APPLIED,))


def _faces(cx, model, chunk=None):
    corners, wind, membrane = entry._faces(cx, model, batch._index(cx, model.nnode), chunk, cx.fields['face_live'])
    return dict(triangle_force=corners, wind_force=wind, membrane_force=membrane)


def _history(cx, model, chunk=None):
    fields = cx.fields
    if model.nhinge:
        enabled = cx.temp(model.nhinge, 1)
        for index, (first, second) in enumerate(model.binding.initial.sides[:, :, 0]):
            cx.issue('mul', enabled.rows(index, 1), fields['face_live'].rows(int(first), 1),
                     fields['face_live'].rows(int(second), 1))
        fields['active'] = cx.binary('mul', fields['active'], batch._gather(cx, enabled, fields['hinge_id']))
    loads = batch._emit_loads(cx, model.binding, batch._STEP_LOADS, chunk)
    result = {}
    if model.nhinge:
        result.update(bending_force=loads['hinge_force'], rest_angle=loads['hinge_rest_angle'],
                      hinge_force=loads['hinge_node_force'])
    if model.nseam:
        result.update(point_force=loads['seam_point_force'], seam_active=loads['seam_active'],
                      seam_damage=loads['seam_damage'], seam_force=loads['seam_node_force'])
    return result


def _nodes(cx, model, chunk=None):
    fields = cx.fields
    live = batch._prefix(cx, batch._index(cx, model.nnode), fields['count'])
    external = fields['wind_force'] if model.nface else cx.binary('fill', fields['position'], 0.)
    if model.nseam:
        external = cx.binary('add', external, fields['seam_force'])
    applied = {}
    if APPLIED in fields:
        # the wired host step adds the accumulator on the live slots after the stitch and air forces, then zeroes it
        external = cx.binary('add', external, batch._choose(cx, live, fields[APPLIED], 0.))
        applied[APPLIED] = cx.binary('fill', fields[APPLIED], 0.)
    total = cx.binary('add', external, fields['membrane_force']) if model.nface else external
    if model.nhinge:
        total = cx.binary('add', total, fields['hinge_force'])
    cx.fields = dict(fields, external_force=total, fixed=cx.select(live, fields['fixed'], 1.),
                     velocity=batch._choose(cx, live, fields['velocity'], 0.), target_position=fields['position'],
                     target_velocity=cx.binary('fill', fields['velocity'], 0.))
    empty = np.empty((0, 3), int)
    motion = cloth_node_step.emit(cx, (model.nnode, empty, empty))
    result = dict(zip(cloth_node_step.BINDING.writes, motion, strict=True))
    result['velocity'] = batch._choose(cx, live, result['velocity'], fields['velocity'])
    return dict(external_force=external, **result, **applied)


def _kernel(name, model, inputs, constants, emit, *, cast_integers=True):
    cx = _conv.Context(1)
    for port, (rows, width, integer) in inputs.items():
        cx.fields[port] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    for port, (_, width, integer) in inputs.items():
        # the slot tables the leaves read only as one column (batch._flat) become float in that copy
        if integer and cast_integers and not (port in _COLUMNS and width > 1):
            cx.fields[port] = cx.binary('copy', cx.fields[port])
    offset = 0
    for port, (rows, width, _) in constants.items():
        source = cx.fields[name + '_params'].rows(offset, rows * width)
        cx.fields[port] = batch._flat(cx, source, width)
        offset += rows * width
    outputs = emit(cx, model)
    if 'seam_active' in outputs:
        active = cx.temp(model.nseam, 1, nl.int32)
        cx.issue('copy', active, outputs['seam_active'])
        outputs['seam_active'] = active
    indices = tuple(tile.slot for tile in outputs.values())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(inputs)
    if count > 16:
        raise ValueError(f'cloth_{name}: {count} inputs, the kernel takes at most 16')
    cx.instructions['DMA'] = count + len(indices)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'cloth_{name}: {cx.slot_bytes} bytes per partition exceed {_conv.CAPACITY}')

    @nki.jit
    def kernel(arg0, arg1, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        batch._execute_ops(slots, ops)
        results = []
        for index in indices:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel('cloth_' + name, tuple(f'arg{index}' for index in range(count)), tuple(outputs), 1,
                        cx.instructions, cx.slot_bytes, kernel, shapes[:count],
                        tuple(np.int32 if integer else np.float32 for _, _, integer in inputs.values()),
                        input_names=tuple(inputs))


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


def build(m, G=1, *, applied=False):
    """Specialize the formal emitters without registering private fields in layout.table.

    ``m`` is a bound material (``cloth_step_entry.kernel.bind``) or a cloth model (bound with the default
    parameters); either gives this module's ``Plan``, which ``Plan.upload`` runs on its own batch. The
    model of a Sim with cloth attached gives instead the public ``resident_plan.Plan`` of the attached
    cloth advance (``public_plan`` of its frozen material), the root that
    ``ns.ops.run('cloth_resident', model, data, device='trainium')`` runs on the Sim's device batch.
    With ``applied`` the program also takes and commits ``cloth_applied_force`` (module docstring).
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
    for field in state.FIELDS:
        shape = layout.field_shapes(field, model)[0]
        if 0 not in shape:
            specs[field.name] = resident.Tensor(shape, np.float32 if field.kind == 'real' else np.int32)
    if applied:
        sizes[APPLIED] = sizes['position']
        specs[APPLIED] = specs['position']

    def stage(name, emit, ports):
        constants = {key: sizes[key] for key in ports if key in params}
        inputs = {key: sizes[key] for key in ports if key not in constants}
        values = {}
        for key, (rows, width, integer) in constants.items():
            value = np.broadcast_to(params[key], (rows, width) if width != 1 else (rows,)).reshape(rows, width)
            if key in _UNIFORM and rows > 1 and (value == value[:1]).all():
                # the same value for every element: one row, which the kernel's gathers copy to every row
                value = value[:1]
                constants[key] = (1, width, integer)
            values[key] = value.ravel()
        packed = name + '_params'
        parameters[packed] = np.concatenate(list(values.values()))
        parameters[packed].setflags(write=False)
        inputs[packed] = (parameters[packed].size, 1, False)
        specs[packed] = resident.Tensor(parameters[packed].shape)
        kernel = batch._fit(lambda chunk: _kernel(name, model, inputs, constants, partial(emit, chunk=chunk)))
        outputs = {}
        for port in kernel.writes:
            value = 'next_' + port
            if port in public.writes:
                commits[port] = value
                specs[value] = specs[port]
            else:
                sizes[port] = sizes['position']
                specs[value] = specs['position']
            outputs[port] = slots[value] = value
        sources = {key: key if key in specs else 'next_' + key for key in inputs}
        steps.append(resident.Leaf(name, model, kernel, sources, outputs))

    if model.nface:
        specs['face_live'] = resident.Tensor((model.nface,), np.int32)
        tables = entry._reference_tables(model)
        params.update(tables)
        sizes.update({key: (len(table), 1, False) for key, table in tables.items()})
        for key in entry._FACE:
            sizes[key] = (model.nface, 3 if key == 'wind' else 1, False)
        stage('faces', _faces, ('position', 'velocity', 'node_id', 'face_id', 'faces', 'face_live', *tables,
                                *entry._FACE))
    if model.nhinge or model.nseam:
        history = [key for key in loads if key != 'fixed' or model.nhinge]
        if model.nhinge:
            history.append('face_live')
        stage('history', _history, history)
    forces = [key for key in ('wind_force', 'membrane_force', 'hinge_force', 'seam_force') if key in sizes]
    stage('nodes', _nodes, ('position', 'velocity', 'mass', 'fixed', 'count', 'dt', 'damping', *forces,
                            *((APPLIED,) if applied else ())))
    for key in state.SCRATCH:
        specs.pop(key, None)
    return Plan(model, resident.Program(tuple(steps), specs, slots, commits), parameters, public)


def public_plan(plan):
    """Keep packed materials private and publish all nonempty cloth state writes."""
    program = plan.program
    ports = plan.binding
    specs = program.specs
    sizes = batch._specs(plan.model.binding)
    unchanged = {key: sizes[key] for key in ports.writes if key in specs and key not in program.commits}

    def prepare(cx, model):
        result = dict(cx.fields)
        for key, array in plan.parameters.items():
            tile = cx.temp(array.size, 1)
            for index, value in enumerate(array):
                row = tile.rows(index, 1)
                cx.issue('fill', row, row, float(value))
            result[key] = tile
        if model.nface:
            live = cx.temp(model.nface, 1, nl.int32)
            cx.issue('fill', live, live, 1.)
            result['face_live'] = live
        return result

    kernel = _kernel('prepare', plan.model, unchanged, {}, prepare, cast_integers=False)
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
