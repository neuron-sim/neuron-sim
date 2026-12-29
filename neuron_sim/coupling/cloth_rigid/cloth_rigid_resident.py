"""Resident cloth loads, post-failure exchange and a single coupled commit.

The loads are the leaves of the resident cloth program (``cloth_resident``: faces, history, sums, nodes) between a
leaf that copies the packed material parameters into their inputs and one that keeps a disabled row's state; the
exchange and the commit keep the sheet's node, face and exchange tables in HBM and read them a block at a time.
So the link takes the sheets the cloth program takes (64 x 64 vertices checked). A sheet without seams (every
sheet ``add_deformable`` makes) has no seam ports: the boundary takes no seam command and the exchange runs its
kernel without seam ports (``cloth_rigid_exchange.kernel._ports``), as the simulator does.
"""

from dataclasses import replace
from inspect import signature
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cloth.core import cloth_step_state
from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel as exchange
from neuron_sim.coupling.wiring import _finite
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.plan import StepExtension, declarations
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cloth_rigid_resident",
    summary="Resident cloth loads, post-failure exchange and a single coupled commit.",
    reference=(),
    kernel=("build", "BINDING", "STEP", "parameters", "extension", "build_resident", "program"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

_HISTORY = ('seam_active', 'seam_damage', 'point_force', 'triangle_force', 'external_force',
            'rest_angle', 'bending_force')
_MOTION = cloth_node_step.BINDING.writes
_WRITES = tuple('cloth_' + name for name in _HISTORY + _MOTION) + ports.WRITES
_READS = ('cloth_enabled', 'cloth_material', 'cloth_dt', 'cloth_mass', 'cloth_fixed', 'cloth_seam_edges',
          'cloth_hinge_id', 'cloth_hinges', 'cloth_active', 'cloth_node_id') + ports.READS + _WRITES
BINDING = Binding('cloth_rigid_resident', tuple(dict.fromkeys(_READS)), _WRITES)
_BOUNDARY = ('exchange_xpos', 'exchange_xquat', 'exchange_body_velocity', 'exchange_omega')
STEP = Binding('cloth_rigid_step_trn', ('xipos', 'xquat', 'cvel', 'cdof', 'subtree_com',
                                      'cloth_seam_command', *(name for name in BINDING.reads if name not in _BOUNDARY)),
               (*_BOUNDARY, *_WRITES, 'qfrc_coupling'))
# the body fields the resident step reads; a NaN or an Inf in one of them holds the environment (as on cpu)
_POSE = ('xipos', 'xquat', 'cvel', 'subtree_com', 'cdof')
# a (1, 1) local flag per environment: 1.0 where every field of _POSE is finite
_FLAG = resident.Tensor(())


def _material(model):
    specs = {name: (rows, width) for name, (rows, width, _) in batch._load_specs(model.binding).items()
             if name not in batch._STATE}
    specs.update(damping=(model.nnode, 1))
    specs.update({name: (len(table), 1) for name, table in entry._reference_tables(model).items()})
    for name in entry._FACE:
        specs[name] = (model.nface, 3 if name == 'wind' else 1)
    return specs


def parameters(bound, nenv):
    """Initial resident material ports from cloth_step_entry.bind, in material order."""
    model, params = bound.model
    values = dict(params, **entry._reference_tables(model))
    pieces = []
    for name, (rows, width) in _material(model).items():
        shape = (rows,) if width == 1 else (rows, width)
        pieces.append(np.broadcast_to(values[name], shape).reshape(-1))
    material = np.concatenate(pieces)
    return dict(cloth_material=np.broadcast_to(material, (nenv, material.size)),
                cloth_dt=np.broadcast_to(params['dt'], (nenv, model.nnode)))


def _schema(model, nbody, nattachment):
    """Resolve static port metadata without constructing a host extension."""
    if min(model.nface, nbody, nattachment) < 1 or model.nseam < 0:
        raise ValueError('expected positive face, body and attachment capacities')
    cloth = tuple(replace(spec, name='cloth_' + spec.name, put='cloth_' + spec.name,
                          stage='advance', shape=field_shapes(spec, model)[0])
                  for spec in cloth_step_state.FIELDS)
    width = sum(map(prod, _material(model).values()))
    extra = (FieldSpec('cloth_enabled', (), 'bool', 'advance', 'cloth_enabled', zero=1),
             FieldSpec('cloth_material', (width,), 'real', 'advance', 'cloth_material'),
             FieldSpec('cloth_dt', (model.nnode,), 'real', 'advance', 'cloth_dt'))
    state = cloth + tuple(ports._exchange_specs(model, nbody, nattachment)) + extra
    valid = {item.name for item in state if prod(item.shape)}
    reads = tuple(name for name in BINDING.reads if name in valid)
    writes = tuple(name for name in BINDING.writes if name in valid)
    return Binding(BINDING.segment, reads, writes), state


def extension(model, nbody, nattachment):
    """Extend the exchange ports with the step parameters and an independent environment mask."""
    binding, state = _schema(model, nbody, nattachment)
    return StepExtension(binding, 'advance', state)


def _execute(args, shapes, types, ops, outputs):
    slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
    for index in range(len(args)):
        nisa.dma_copy(dst=slots[index], src=args[index])
    batch._execute_ops(slots, ops)
    results = []
    for index in outputs:
        out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[index])
        results.append(out)
    return tuple(results)


def _leaf(segment, fields, kernel, emit):
    cx = _conv.Context(1)
    reads = tuple(name for name, param in signature(kernel).parameters.items()
                  if param.default is not None or name in fields)
    dtypes = []
    for name in reads:
        spec = fields[name]
        rows = spec.shape[0] if spec.shape else 1
        width = prod(spec.shape[1:])
        if name == 'cloth_triangle_force':
            rows, width = rows * spec.shape[1], 3
        dtypes.append(np.float32 if spec.kind == 'real' else np.int32)
        cx.fields[name] = cx.temp(rows, width, nl.float32 if spec.kind == 'real' else nl.int32)
    values = emit(cx)
    outputs = tuple(tile.slot for tile in values.values())
    cx.instructions['DMA'] = len(reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)
    metadata = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), outputs
    return metadata, _conv.Kernel(segment, reads, tuple(values), 1, cx.instructions, cx.slot_bytes,
                                  nki.jit(kernel), tuple(cx.shapes[:len(reads)]), tuple(dtypes))


def _masked(cx, fields, name, value):
    old = fields[name]
    result = cx.temp(*old.shape, cx.dtypes[old.slot])
    cx.issue('copy', result, old)
    return batch._issue(cx, 'commit', result, value, fields['cloth_enabled'])


# The cloth stage's loads are the leaves of the resident cloth step (``cloth_resident.build``, faces, history,
# sums and nodes), the very kernels the cloth step runs on the simulator, so a sheet as large as the cloth step
# takes fits here too: each leaf holds a block of a large sheet at a time, its tables in HBM. Built with
# ``uniform=False`` they depend on the mesh only; ``_material_leaf`` writes their packed parameters from the
# ``cloth_material`` and ``cloth_dt`` ports each frame, and ``_mask_leaf`` keeps a disabled row's history.
_LOADS = 'loads_'
# the most elements ``_mask_leaf`` holds of one field at a time
_MASK_BLOCK = 4096


def _loads(model):
    from neuron_sim.cloth.core import cloth_resident

    return cloth_resident.build(entry.bind(model, dt=1.), uniform=False)


def _material_leaf(model, loads):
    """Each cloth leaf's packed parameters (``cloth_params``) from ``cloth_material`` (packed as ``_material``)
    and ``cloth_dt``, and ``face_live`` all live: runs of ``_MASK_BLOCK`` values through one SBUF tile."""
    cx = _conv.Context(1)
    sources = {}
    offset = 0
    for name, (rows, width) in _material(model).items():
        sources[name] = offset, rows * width
        offset += rows * width
    material = batch.Table(batch._hbm(cx, ('input', 0)), 0, offset, 1)
    dt = batch.Table(batch._hbm(cx, ('input', 1)), 0, model.nnode, 1)
    outputs = {}

    def copy(target, first, source, start, size):
        for part, count in batch._chunks(size, _MASK_BLOCK):
            tile = batch._load(cx, source, start + part, count, convert=False)
            batch._store(cx, target, first + part, tile)
            cx.release(tile)

    for leaf in loads.program.steps:
        params = getattr(leaf.kernel, 'cloth_params', ())
        if not params:
            continue
        target = outputs[leaf.path + '_params'] = batch._output(cx, sum(rows * width for _, rows, width in params), 1)
        first = 0
        for key, rows, width in params:
            if key != 'dt' and sources[key][1] != rows * width:
                raise ValueError(f'cloth parameter {key}: {rows * width} values, the material port has '
                                 f'{sources[key][1]}')
            copy(target, first, *((dt, 0) if key == 'dt' else (material, sources[key][0])), rows * width)
            first += rows * width
    if model.nface:
        target = outputs['face_live'] = batch._output(cx, model.nface, 1, True)
        ones = batch.Table(batch._hbm(cx, ('constant', np.ones(model.nface, np.float32))), 0, model.nface, 1)
        copy(target, 0, ones, 0, model.nface)
    entries, slots, ops = tuple(cx.hbm), (tuple(cx.shapes), tuple(cx.dtypes)), tuple(cx.ops)
    sources = tuple(table.source for table in outputs.values())

    @nki.jit
    def kernel(cloth_material, cloth_dt):
        tensors = batch._hbm_tensors(entries, (cloth_material, cloth_dt))
        tiles = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(*slots, strict=True)]
        batch._execute_ops(tiles, ops, tensors)
        return tuple(tensors[index] for index in sources)

    result = _conv.Kernel('resident_cloth_material', ('cloth_material', 'cloth_dt'), tuple(outputs), 1,
                          cx.instructions, cx.slot_bytes, kernel, ((128, 1, offset, 1), (128, 1, model.nnode, 1)),
                          (np.float32, np.float32))
    result.cloth_outputs = {port: table.shape + (table.integer,) for port, table in outputs.items()}
    return result


def _mask_leaf(names, sizes):
    """``cloth_<name>`` of each of ``names``: the new value (port ``name``) where ``cloth_enabled``, else the old
    one (port ``cloth_<name>``), a block of ``_MASK_BLOCK`` elements at a time through SBUF. ``sizes`` gives the
    elements and int32 flag of each."""
    cx = _conv.Context(1)
    ports = ['cloth_enabled']
    enabled = batch._load(cx, batch.Table(batch._hbm(cx, ('input', 0)), 0, 1, 1, integer=True))
    tables = []
    for name in names:
        size, integer = sizes[name]
        old, new = (batch.Table(batch._hbm(cx, ('input', len(ports) + index)), 0, size, 1, integer)
                    for index in range(2))
        ports.extend(('cloth_' + name, name))
        result = batch._output(cx, size, 1, integer)
        tables.append(result)
        for start, count in batch._chunks(size, _MASK_BLOCK):
            kept = batch._load(cx, old, start, count, convert=False)
            value = batch._load(cx, new, start, count, convert=False)
            batch._issue(cx, 'commit', kept, value, enabled)
            batch._store(cx, result, start, kept)
            _release(cx, kept, value)
    if len(ports) > 16:
        raise ValueError(f'resident_cloth_mask: {len(ports)} inputs, the kernel takes at most 16')
    entries, slots = tuple(cx.hbm), (tuple(cx.shapes), tuple(cx.dtypes))
    ops, outputs = tuple(cx.ops), tuple(table.source for table in tables)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        tensors = batch._hbm_tensors(entries, args)
        tiles = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(*slots, strict=True)]
        batch._execute_ops(tiles, ops, tensors)
        return tuple(tensors[index] for index in outputs)

    shapes = [(128, 1, 1, 1)] + [(128, 1, sizes[name][0], 1) for name in names for _ in range(2)]
    dtypes = [np.int32] + [np.int32 if sizes[name][1] else np.float32 for name in names for _ in range(2)]
    return _conv.Kernel('resident_cloth_mask', tuple(f'arg{index}' for index in range(len(ports))),
                        tuple('cloth_' + name for name in names), 1, cx.instructions, cx.slot_bytes, kernel,
                        tuple(shapes), tuple(dtypes), input_names=tuple(ports))


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _cloth_stages(model, specs):
    """The stages of the cloth loads (the comment above ``_LOADS``) and the scratch values they define.

    ``specs`` maps the cloth stage's fields to their tensors. The loads read the ``cloth_`` fields, write the
    history fields to ``next_cloth_<name>`` (the old value in a disabled row) and the predicted total force to
    ``internal``; every other value they make is a ``loads_`` scratch value. Each stage declares every port's
    tensor (``auxiliary``)."""
    loads = _loads(model)
    program = loads.program
    material = _material_leaf(model, loads)
    values, local = {}, {}
    for port in material.writes:
        rows, width, integer = material.cloth_outputs[port]
        local[port] = _LOADS + port
        values[local[port]] = resident.Tensor((rows,) if width == 1 else (rows, width),
                                              np.int32 if integer else np.float32)
    for leaf in program.steps:
        for value in leaf.outputs.values():
            local[value] = 'internal' if value == 'next_total_force' else _LOADS + value.removeprefix('next_')
            if local[value] != 'internal':
                values[local[value]] = program.specs[value]

    def rename(value):
        return local.get(value, 'cloth_' + value)

    def stage(name, kernel, inputs, outputs):
        tensors = {**specs, **values}
        return resident.Stage(name, kernel, inputs, outputs,
                              auxiliary={port: tensors[value] for port, value in (inputs | outputs).items()})

    stages = [stage('material', material, {port: port for port in material.reads},
                    {port: local[port] for port in material.writes})]
    for leaf in program.steps:
        stages.append(stage(leaf.path, leaf.kernel, {port: rename(value) for port, value in leaf.inputs.items()},
                            {port: rename(value) for port, value in leaf.outputs.items()}))
    names = [name for name in _HISTORY if 'next_' + name in local]
    sizes = {name: (values[local['next_' + name]].size // (128 * 4), values[local['next_' + name]].dtype == np.int32)
             for name in names}
    mask = _mask_leaf(names, sizes)
    inputs = {'cloth_enabled': 'cloth_enabled'}
    for name in names:
        inputs.update({'cloth_' + name: 'cloth_' + name, name: local['next_' + name]})
    outputs = {'cloth_' + name: 'next_cloth_' + name for name in names}
    stages.append(stage('mask', mask, inputs, outputs))
    return stages, values


# node blocks the commit leaf tries, in order, until it fits a partition (None: every node at once)
_COMMIT_BLOCKS = (None, 2048, 1024, 512, 256)


def _commit_emit(model, cx, tables, block):
    """The commit of ``_commit`` on the input ``tables`` (port -> ``batch.Table``): returns the outputs, tables in
    HBM. The motion of each node block (``cloth_node_step``, node by node) and the exchange ports are written a
    block at a time, each the new value where the row is enabled, else the old one."""
    enabled = batch._load(cx, tables['cloth_enabled'])
    count = batch._load(cx, tables['cloth_count'])
    outputs = {}

    def write(name, start, old, value):
        table = tables[name]
        if name not in outputs:
            outputs[name] = batch._output(cx, table.rows, table.width, table.integer)
        batch._issue(cx, 'commit', old, value, enabled)
        batch._store(cx, outputs[name], start, old)

    empty = np.empty((0, 3), int)
    for start, rows in batch._chunks(model.nnode, block):
        borrowed = set(range(len(cx.shapes))) - cx.free
        part = {name: batch._load(cx, tables[name], start, rows)
                for name in ('cloth_fixed', 'cloth_position', 'cloth_velocity', 'cloth_mass', 'cloth_dt', 'internal',
                             'new_exchange_node_force')}
        nodes = batch._index(cx, rows)
        if start:
            cx.issue('offset', nodes, nodes, float(start))
        live = batch._prefix(cx, nodes, count)
        position, velocity = part['cloth_position'], part['cloth_velocity']
        force = cx.binary('add', part['internal'], part['new_exchange_node_force'])
        cx.fields = dict(position=position, velocity=batch._choose(cx, live, velocity, 0.),
                         fixed=cx.select(live, part['cloth_fixed'], 1.), mass=part['cloth_mass'],
                         dt=part['cloth_dt'], target_position=position, target_velocity=cx.binary('fill', velocity, 0.),
                         external_force=force, damping=cx.binary('fill', part['cloth_mass'], 0.))
        motion = dict(zip(_MOTION, cloth_node_step.emit(cx, (rows, empty, empty)), strict=True))
        motion['velocity'] = batch._choose(cx, live, motion['velocity'], velocity)
        for name, value in motion.items():
            write('cloth_' + name, start, batch._load(cx, tables['cloth_' + name], start, rows), value)
        batch._release_except(cx, borrowed)
    for name in ports.WRITES:
        table, new = tables[name], tables['new_' + name]
        flat, column = table.column(), new.column()
        for start, size in batch._chunks(flat.rows, _MASK_BLOCK):
            old = batch._load(cx, flat, start, size, convert=False)
            value = batch._load(cx, column, start, size, convert=False)
            if name not in outputs:
                outputs[name] = batch._output(cx, flat.rows, 1, table.integer)
            batch._issue(cx, 'commit', old, value, enabled)
            batch._store(cx, outputs[name], start, old)
            _release(cx, old, value)
    cx.fields = {}
    return outputs


def _commit(model, fields):
    """The coupled commit: the cloth motion under the predicted and exchange forces, and the exchange ports; a
    disabled row keeps its old values. Its tables stay in HBM, read a block of nodes at a time
    (``_COMMIT_BLOCKS``), so it fits a partition for any sheet the cloth leaves take."""
    def kernel(cloth_enabled, cloth_count, cloth_fixed, cloth_position, cloth_velocity, cloth_mass, cloth_dt,
               cloth_total_force, cloth_reaction, internal, exchange_active_id, exchange_point_position,
               exchange_point_velocity, exchange_target_position, exchange_target_velocity, exchange_point_force,
               exchange_node_force, exchange_body_force, exchange_body_torque, new_exchange_active_id,
               new_exchange_point_position, new_exchange_point_velocity, new_exchange_target_position,
               new_exchange_target_velocity, new_exchange_point_force, new_exchange_node_force,
               new_exchange_body_force, new_exchange_body_torque):
        args = (cloth_enabled, cloth_count, cloth_fixed, cloth_position, cloth_velocity, cloth_mass, cloth_dt,
                cloth_total_force, cloth_reaction, internal, exchange_active_id, exchange_point_position,
                exchange_point_velocity, exchange_target_position, exchange_target_velocity, exchange_point_force,
                exchange_node_force, exchange_body_force, exchange_body_torque, new_exchange_active_id,
                new_exchange_point_position, new_exchange_point_velocity, new_exchange_target_position,
                new_exchange_target_velocity, new_exchange_point_force, new_exchange_node_force,
                new_exchange_body_force, new_exchange_body_torque)
        tensors = batch._hbm_tensors(entries, args)
        tiles = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(*slots, strict=True)]
        batch._execute_ops(tiles, ops, tensors)
        return tuple(tensors[index] for index in results)

    reads = tuple(signature(kernel).parameters)
    shapes, dtypes = [], []
    for name in reads:
        spec = fields[name]
        rows = spec.shape[0] if spec.shape else 1
        shapes.append((128, 1, rows, prod(spec.shape[1:])))
        dtypes.append(np.float32 if spec.kind == 'real' else np.int32)
    for block in _COMMIT_BLOCKS:
        cx = _conv.Context(1)
        tables = {name: batch.Table(batch._hbm(cx, ('input', index)), 0, shape[2], shape[3], dtype == np.int32)
                  for index, (name, shape, dtype) in enumerate(zip(reads, shapes, dtypes, strict=True))}
        try:
            outputs = _commit_emit(model, cx, tables, block)
        except _conv.CapacityError as error:
            failure = error
            continue
        if cx.slot_bytes <= _conv.CAPACITY:
            break
        failure = _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    else:
        raise failure
    entries, slots, ops = tuple(cx.hbm), (tuple(cx.shapes), tuple(cx.dtypes)), tuple(cx.ops)
    results = tuple(table.source for table in outputs.values())
    result = _conv.Kernel('resident_cloth_commit', reads, tuple(outputs), 1, cx.instructions, cx.slot_bytes,
                          nki.jit(kernel), tuple(shapes), tuple(dtypes))
    result.cloth_block = block
    return result


def build(model, nbody, nattachment):
    """Return a typed resident child plan; local extension fields are not global layout entries."""
    binding, state = _schema(model, nbody, nattachment)
    fields = {spec.name: spec for spec in state if prod(spec.shape)}
    link = exchange.build((model.nnode, model.nface, model.nseam, nbody, nattachment))
    named = dict(zip(exchange.BINDING.reads, ports.READS, strict=True))
    link = replace(link, input_names=tuple(named[name] for name in link.reads), output_names=ports.WRITES)
    scratch = {'internal': 'cloth_total_force', **{'new_' + name: name for name in ports.WRITES}}
    commit = _commit(model, {**fields, **{key: fields[name] for key, name in scratch.items()}})
    specs = {name: resident.Tensor(spec.shape, np.float32 if spec.kind == 'real' else np.int32)
             for name, spec in fields.items()}
    inputs = {name: specs[name] for name in binding.reads}
    outputs = {name: 'next_' + name for name in binding.writes}
    values = {key: specs[name] for key, name in scratch.items()}
    values.update({value: specs[name] for name, value in outputs.items()})
    loads, scratch = _cloth_stages(model, {**specs, **values})
    values.update(scratch)
    steps = (
        resident.Stage('exchange', link, {name: outputs[name] if name == 'cloth_seam_active' else name
                                          for name in link.input_names},
                       {name: 'new_' + name for name in ports.WRITES}),
        resident.Stage('commit', commit, {name: name for name in commit.reads},
                       {name: outputs[name] for name in commit.writes}),
    )
    local = {**specs, **values}
    steps = tuple(replace(step, auxiliary={name: local[name] for name in step.inputs.keys() | step.outputs.keys()})
                  for step in steps)
    return resident.Plan(inputs, values, (*loads, *steps), outputs)


def _boundary(model, fields):
    """The rigid frame ports, the commanded seams, and the hold of an environment whose body pose is not finite.

    ``body_finite`` is 1.0 where every field of ``_POSE`` is finite. ``stepping`` is ``cloth_enabled`` there and
    0 elsewhere: the cloth stage reads it as its enable flag, so a held row keeps its cloth state, as the host step
    keeps it on cpu and simulator. A held row takes no seam command this frame (a command persists, so it applies
    at the first frame the row steps again). The rigid frame ports show the row's own bodies. A sheet without seams
    has no seam ports (``fields`` holds no ``cloth_seam_command``): the stage then reads no seam and writes no
    ``commanded``.
    """
    def emit(cx):
        source = cx.fields
        finite = _finite.finite_all(cx, [source[name] for name in _POSE])
        stepping = cx.temp(1, 1, nl.int32)
        cx.issue('fill', stepping, stepping, 0)
        cx.issue('copy_if', stepping, source['cloth_enabled'], finite)
        center = _conv.gather_static(cx, source['subtree_com'], model.body_rootid)
        arm = cx.binary('sub', source['xipos'], center)
        omega = cx.binary('copy', source['cvel'].cols(0, 3))
        speed = _math.emit_cross(cx, omega, arm)
        cx.issue('add', speed, speed, source['cvel'].cols(3, 3))
        result = dict(exchange_xpos=source['xipos'], exchange_xquat=source['xquat'], exchange_body_velocity=speed,
                      exchange_omega=omega)
        if 'cloth_seam_command' in source:
            command = source['cloth_seam_command']
            active = cx.temp(*command.shape, nl.int32)
            cx.issue('copy', active, source['cloth_seam_active'])
            apply = cx.binary('ge', command, 0)
            cx.issue('mul_rows', apply, apply, finite)
            cx.issue('copy_if', active, command, apply)
            result.update(commanded=active)
        return dict(result, stepping=stepping, body_finite=finite)

    def kernel(xipos, xquat, cvel, subtree_com, cdof, cloth_enabled, cloth_seam_active=None, cloth_seam_command=None):
        seams = () if cloth_seam_command is None else (cloth_seam_active, cloth_seam_command)
        return _execute((xipos, xquat, cvel, subtree_com, cdof, cloth_enabled, *seams), shapes, types, ops, outputs)

    (shapes, types, ops, outputs), leaf = _leaf('cloth_rigid_boundary', fields, kernel, emit)
    return leaf


def _project(model, fields, dt):
    """Load the bodies with the exchange; a held row (``body_finite`` 0) shows no exchange.

    The load is the one the host step computes on cpu and simulator: the link reactions merged per body over the
    step (``coupling_wrench_merge.emit``, the cloth source of ``from_exchange``: ``-exchange_point_force`` at
    ``exchange_target_position`` over ``[0, dt]``), then projected onto the degrees of freedom
    (``coupling_generalized_load.emit``) with the same operations, so the simulator and trainium give the same
    bits. ``cloth_enabled`` is the boundary stage's ``stepping``, so a held row puts no load on its bodies. Its
    exchange outputs read ``exchange_active_id`` -1 and zero vectors, as the host step writes them on cpu and
    simulator.
    """
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as project
    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as merge

    fixed = ~body_dof_mask(model).any(axis=1)

    def column(cx, values, dtype):
        tile = cx.temp(len(values), 1, dtype)
        for row, value in enumerate(values):
            cx.issue('fill', tile.rows(row, 1), tile.rows(row, 1), value)
        return tile

    def fill(cx, rows, width, value, dtype=nl.float32):
        tile = cx.temp(rows, width, dtype)
        cx.issue('fill', tile, tile, value)
        return tile

    def emit(cx):
        source = cx.fields
        result = {}
        if model.nv:
            links = source['exchange_body'].shape[0]
            bodies = column(cx, [int(flag) for flag in fixed], nl.int32)
            cx.fields = dict(xipos=source['xipos'], fixed=bodies, step_start=fill(cx, 1, 1, 0.),
                             step_end=fill(cx, 1, 1, dt), body_id=source['exchange_body'],
                             active=source['exchange_active'], start=fill(cx, links, 1, 0.),
                             end=fill(cx, links, 1, dt), point=source['exchange_target_position'],
                             reaction=source['exchange_point_force'], moment=fill(cx, links, 3, 0.),
                             gate=source['exchange_active_id'])
            merge.emit(cx, (model.nbody, (('cloth', True, links, 1),)))
            merged = cx.fields
            ids = column(cx, list(range(model.nbody)), nl.int32)
            cx.fields = dict(cdof=source['cdof'], subtree_com=source['subtree_com'], body_id=ids, source_id=ids,
                             linear_impulse=merged['body_impulse'], angular_impulse=merged['angular_impulse'],
                             reference_point=source['xipos'], dt=fill(cx, 1, 1, dt),
                             valid=fill(cx, model.nbody, 1, 1, nl.int32), fixed=bodies,
                             kinematic=fill(cx, model.nbody, 1, 0, nl.int32))
            project.emit(cx, model)
            total = cx.fields['qfrc_coupling']
            cx.fields = source
            enabled = cx.binary('mul_rows', cx.binary('fill', total, 1.), source['cloth_enabled'])
            # a diverged environment (a non-finite load on any degree of freedom) puts no load on its bodies
            cx.issue('mul_rows', enabled, enabled, _finite.finite_rows(cx, total))
            result['qfrc_coupling'] = cx.select(enabled, total, 0.)
        # a held row shows no exchange; the outputs are the input tiles, overwritten in place in that row only
        held = cx.binary('lt', source['body_finite'], .5)
        blanks = {}
        for name in ports.WRITES:
            tile = source[name]
            dtype = cx.dtypes[tile.slot]
            key = tile.shape[1], dtype
            if key not in blanks or name == 'exchange_active_id':
                blank = cx.temp(1, tile.shape[1], dtype)
                cx.issue('fill', blank, blank, -1 if name == 'exchange_active_id' else 0.)
                if name != 'exchange_active_id':
                    blanks[key] = blank
            else:
                blank = blanks[key]
            batch._issue(cx, 'commit', tile, blank, held)
            result[name] = tile
        return result

    def kernel(xipos, subtree_com, cdof, exchange_body, exchange_active, cloth_enabled, body_finite,
               exchange_active_id, exchange_point_position, exchange_point_velocity, exchange_target_position,
               exchange_target_velocity, exchange_point_force, exchange_node_force, exchange_body_force,
               exchange_body_torque):
        return _execute((xipos, subtree_com, cdof, exchange_body, exchange_active, cloth_enabled, body_finite,
                         exchange_active_id, exchange_point_position, exchange_point_velocity,
                         exchange_target_position, exchange_target_velocity, exchange_point_force,
                         exchange_node_force, exchange_body_force, exchange_body_torque), shapes, types, ops, outputs)

    (shapes, types, ops, outputs), leaf = _leaf('cloth_rigid_project', fields, kernel, emit)
    return leaf


def _refuse_com_pass(model):
    """Refuse the resident link next to a centre-of-mass pass.

    The resident boundary stage places each attachment from ``xipos`` and an offset measured from the model's
    centre of mass, so a drawn or overridden centre of mass would move every tie point off its body. The host
    step (cpu and simulator) follows the record instead.
    """
    from neuron_sim.errors import UnsupportedSettingError

    if any(isinstance(item, StepExtension) and item.phase == 'replace_com_pos' for item in declarations(model)):
        raise UnsupportedSettingError(
            'coupling Options.links: the cloth-rigid link on device "trainium" places its attachments from the '
            'model\'s '
            'centre of mass; it cannot run with per-environment body records (any ns.randomize.Options, which '
            'declares them even with material ranges only, or ns.rigid.Options(body_override=True)); use device '
            '"cpu" or "simulator"')


def build_resident(model, G=1, rows=None):
    """The resident program of the link; with ``rows`` (the environments of a Sim of fewer than 128) its leaves
    move and gather only those partitions (``cloth_batch_state.live_rows``), with the same bits."""
    with batch.live_rows(rows):
        return _build_resident(model, G)


def _build_resident(model, G):
    if G != 1:
        raise ValueError('cloth coupling uses G=1')
    _refuse_com_pass(model)
    item, = (item for item in declarations(model) if item.binding == STEP)
    fields = {spec.name: spec for spec in item.state}
    mesh, params = model.stat[entry.BINDING.segment]
    child = build(mesh, model.nbody, fields['exchange_active'].shape[0])
    child = replace(child, steps=tuple(replace(stage, auxiliary={key: spec for key, spec in stage.auxiliary.items()
                                                               if key not in fields}) for stage in child.steps))
    for name, shape in dict(xipos=(model.nbody, 3), xquat=(model.nbody, 4), cvel=(model.nbody, 6),
                            subtree_com=(model.nbody, 3), cdof=(model.nv, 6)).items():
        fields[name] = FieldSpec(name, shape, 'real', 'coupling', name)
    inputs = {key: key for key in STEP.reads if prod(fields[key].shape)}
    outputs = {key: 'next_' + key for key in STEP.writes if prod(fields[key].shape)}
    fields['body_finite'] = FieldSpec('body_finite', (), 'real', 'coupling', 'body_finite')
    # a sheet without seams has no seam port (shape (0,)): the boundary then reads and commands no seam
    present = {name: spec for name, spec in fields.items() if prod(spec.shape)}
    boundary, project = _boundary(model, present), _project(model, present, float(params['dt']))
    values = {value: key for key, value in outputs.items()}
    # the boundary stage's commanded seams, enable flag (cloth_enabled and a finite body pose) and pose flag; the
    # cloth stage's exchange outputs, before the project stage clears them in a held row
    linked = {key: 'linked_' + key for key in ports.WRITES}
    flags = {'stepping': 'cloth_enabled', 'body_finite': _FLAG}
    if 'commanded' in boundary.writes:
        flags['commanded'] = 'cloth_seam_active'
    values.update(flags)
    values.update({value: key for key, value in linked.items()})
    incoming = {key: outputs[key] if key in _BOUNDARY else key for key in child.inputs}
    incoming.update(cloth_enabled='stepping', **({'cloth_seam_active': 'commanded'} if 'commanded' in flags else {}))
    reads = {key: linked.get(key, 'stepping' if key == 'cloth_enabled' else key) for key in project.reads}
    steps = (
        resident.Stage('boundary', boundary, {key: key for key in boundary.reads},
                       {key: outputs.get(key, key) for key in boundary.writes}, auxiliary=flags),
        resident.Stage('cloth', child, incoming, {key: linked.get(key, outputs[key]) for key in child.outputs}),
        resident.Stage('project', project, reads, {key: outputs[key] for key in project.writes},
                       auxiliary={'body_finite': _FLAG}),
    )
    return resident.Plan(inputs, values, steps, outputs)


def program(model, plan):
    """Bind a flat local root to resident leaves without registering extension state globally."""
    item, = (item for item in declarations(model) if item.binding.segment == BINDING.segment)
    resident._ports(item.binding.reads, plan.inputs)
    resident._ports(item.binding.writes, plan.outputs)
    for field in item.state:
        if field.name in plan.inputs:
            expected = resident.Tensor(field.shape, np.float32 if field.kind == 'real' else np.int32)
            resident._check(field.name, plan.inputs[field.name], expected)
    if plan.workspace or plan.inputs.keys() & plan.values.keys():
        raise ValueError('local root requires distinct resident storage')
    specs = {**plan.inputs, **plan.values}
    defined = set(plan.inputs)
    leaves = []
    for stage in plan.steps:
        targets = set(stage.outputs.values())
        if (not set(stage.inputs.values()) <= defined or len(targets) != len(stage.outputs)
                or not targets <= plan.values.keys() - defined):
            raise ValueError(f'invalid resident versions in {stage.name}')
        leaves.append(resident._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs))
        defined.update(targets)
    if defined != specs.keys() or len(set(plan.outputs.values())) != len(plan.outputs):
        raise ValueError('incomplete or aliased plan')
    for name, value in plan.outputs.items():
        if value not in plan.values or plan.inputs[name] != specs[value]:
            raise ValueError(f'invalid commit: {name}')
    return resident.Program(tuple(leaves), specs, {name: name for name in plan.values}, plan.outputs)
