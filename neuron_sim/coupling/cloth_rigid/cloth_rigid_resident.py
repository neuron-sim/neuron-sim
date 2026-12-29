"""Resident cloth loads, post-failure exchange and a single coupled commit."""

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
    if min(model.nface, model.nseam, nbody, nattachment) < 1:
        raise ValueError('expected positive face, seam, body and attachment capacities')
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


def _cloth(model, fields):
    def emit(cx):
        original = cx.fields
        cx.fields = {name.removeprefix('cloth_'): tile for name, tile in original.items()}
        for name, tile in tuple(cx.fields.items()):
            if cx.dtypes[tile.slot] == nl.int32:
                cx.fields[name] = cx.binary('copy', tile)
        offset = 0
        for name, (rows, width) in _material(model).items():
            source = original['cloth_material'].rows(offset, rows * width)
            cx.fields[name] = batch._issue(cx, 'reshape', cx.temp(rows, width), source)
            offset += rows * width
        predicted = entry.emit(cx, model)
        result = {'cloth_total_force': predicted['total_force']}
        for name in _HISTORY:
            if name in predicted:
                value = predicted[name]
                if name == 'seam_active':
                    integer = cx.temp(*value.shape, nl.int32)
                    cx.issue('copy', integer, value)
                    value = integer
                result['cloth_' + name] = _masked(cx, original, 'cloth_' + name, value)
        return result

    def kernel(cloth_enabled, cloth_material, cloth_dt, cloth_position, cloth_velocity, cloth_count,
               cloth_fixed, cloth_mass, cloth_node_id, cloth_face_id, cloth_faces, cloth_seam_edges, cloth_seam_id,
               cloth_seam_active, cloth_seam_damage, cloth_point_force, cloth_triangle_force,
               cloth_external_force, cloth_hinge_id=None, cloth_hinges=None, cloth_active=None,
               cloth_rest_angle=None, cloth_bending_force=None):
        args = (cloth_enabled, cloth_material, cloth_dt, cloth_position, cloth_velocity, cloth_count,
                cloth_fixed, cloth_mass, cloth_node_id, cloth_face_id, cloth_faces, cloth_seam_edges,
                cloth_seam_id, cloth_seam_active, cloth_seam_damage, cloth_point_force, cloth_triangle_force,
                cloth_external_force)
        if cloth_hinge_id is not None:
            args = args + (cloth_hinge_id, cloth_hinges, cloth_active, cloth_rest_angle, cloth_bending_force)
        return _execute(args, shapes, types, ops, outputs)

    (shapes, types, ops, outputs), leaf = _leaf('resident_cloth_loads', fields, kernel, emit)
    return leaf


def _commit(model, fields):
    def emit(cx):
        old = cx.fields
        live = batch._prefix(cx, batch._index(cx, model.nnode), cx.binary('copy', old['cloth_count']))
        fixed = cx.select(live, cx.binary('copy', old['cloth_fixed']), 1.)
        position, velocity = old['cloth_position'], old['cloth_velocity']
        force = cx.binary('add', old['internal'], old['new_exchange_node_force'])
        cx.fields = dict(position=position, velocity=batch._choose(cx, live, velocity, 0.), fixed=fixed,
                         mass=old['cloth_mass'], dt=old['cloth_dt'], target_position=position,
                         target_velocity=cx.binary('fill', velocity, 0.), external_force=force,
                         damping=cx.binary('fill', old['cloth_mass'], 0.))
        empty = np.empty((0, 3), int)
        motion = cloth_node_step.emit(cx, (model.nnode, empty, empty))
        result = dict(zip(('cloth_' + name for name in _MOTION), motion, strict=True))
        result['cloth_velocity'] = batch._choose(cx, live, result['cloth_velocity'], velocity)
        result.update({name: old['new_' + name] for name in ports.WRITES})
        return {name: _masked(cx, old, name, tile) for name, tile in result.items()}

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
        return _execute(args, shapes, types, ops, outputs)

    (shapes, types, ops, outputs), leaf = _leaf('resident_cloth_commit', fields, kernel, emit)
    return leaf


def build(model, nbody, nattachment):
    """Return a typed resident child plan; local extension fields are not global layout entries."""
    binding, state = _schema(model, nbody, nattachment)
    fields = {spec.name: spec for spec in state if prod(spec.shape)}
    cloth = _cloth(model, fields)
    link = exchange.build((model.nnode, model.nface, model.nseam, nbody, nattachment))
    link = replace(link, input_names=ports.READS, output_names=ports.WRITES)
    scratch = {'internal': 'cloth_total_force', **{'new_' + name: name for name in ports.WRITES}}
    commit = _commit(model, {**fields, **{key: fields[name] for key, name in scratch.items()}})
    specs = {name: resident.Tensor(spec.shape, np.float32 if spec.kind == 'real' else np.int32)
             for name, spec in fields.items()}
    inputs = {name: specs[name] for name in binding.reads}
    outputs = {name: 'next_' + name for name in binding.writes}
    values = {key: specs[name] for key, name in scratch.items()}
    values.update({value: specs[name] for name, value in outputs.items()})
    steps = (
        resident.Stage('loads', cloth, {name: name for name in cloth.reads},
                       {name: 'internal' if name == 'cloth_total_force' else outputs[name] for name in cloth.writes}),
        resident.Stage('exchange', link, {name: outputs[name] if name == 'cloth_seam_active' else name
                                          for name in ports.READS}, {name: 'new_' + name for name in ports.WRITES}),
        resident.Stage('commit', commit, {name: name for name in commit.reads},
                       {name: outputs[name] for name in commit.writes}),
    )
    local = {**specs, **values}
    steps = tuple(replace(step, auxiliary={name: local[name] for name in step.inputs.keys() | step.outputs.keys()})
                  for step in steps)
    return resident.Plan(inputs, values, steps, outputs)


def _boundary(model, fields):
    """The rigid frame ports, the commanded seams, and the hold of an environment whose body pose is not finite.

    ``body_finite`` is 1.0 where every field of ``_POSE`` is finite. ``stepping`` is ``cloth_enabled`` there and
    0 elsewhere: the cloth stage reads it as its enable flag, so a held row keeps its cloth state, as the host step
    keeps it on cpu and simulator. A held row takes no seam command this frame (a command persists, so it applies
    at the first frame the row steps again). The rigid frame ports show the row's own bodies.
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
        command = source['cloth_seam_command']
        active = cx.temp(*command.shape, nl.int32)
        cx.issue('copy', active, source['cloth_seam_active'])
        apply = cx.binary('ge', command, 0)
        cx.issue('mul_rows', apply, apply, finite)
        cx.issue('copy_if', active, command, apply)
        return dict(exchange_xpos=source['xipos'], exchange_xquat=source['xquat'], exchange_body_velocity=speed,
                    exchange_omega=omega, commanded=active, stepping=stepping, body_finite=finite)

    def kernel(xipos, xquat, cvel, subtree_com, cdof, cloth_enabled, cloth_seam_active, cloth_seam_command):
        return _execute((xipos, xquat, cvel, subtree_com, cdof, cloth_enabled, cloth_seam_active, cloth_seam_command),
                        shapes, types, ops, outputs)

    (shapes, types, ops, outputs), leaf = _leaf('cloth_rigid_boundary', fields, kernel, emit)
    return leaf


def _project(model, fields):
    """Load the bodies with the exchange wrenches; a held row (``body_finite`` 0) shows no exchange.

    ``cloth_enabled`` is the boundary stage's ``stepping``, so a held row puts no load on its bodies. Its exchange
    outputs read ``exchange_active_id`` -1 and zero vectors, as the host step writes them on cpu and simulator.
    """
    def emit(cx):
        source = cx.fields
        center = _conv.gather_static(cx, source['subtree_com'], model.body_rootid)
        force = source['exchange_body_force']
        moment = _math.emit_cross(cx, cx.binary('sub', source['xipos'], center), force)
        cx.issue('add', moment, moment, source['exchange_body_torque'])
        total = cx.temp(model.nv, 1)
        cx.issue('fill', total, total, 0.)
        for body, dof in zip(*np.nonzero(body_dof_mask(model)), strict=True):
            axis = source['cdof'].rows(int(dof), 1)
            load = total.rows(int(dof), 1)
            for offset, wrench in ((0, moment), (3, force)):
                work = _math.emit_dot3(cx, axis.cols(offset, 3), wrench.rows(int(body), 1))
                cx.issue('add', load, load, work)
                cx.release(work)
        enabled = cx.binary('mul_rows', cx.binary('fill', total, 1.), source['cloth_enabled'])
        # a diverged environment (a non-finite load on any degree of freedom) puts no load on its bodies
        cx.issue('mul_rows', enabled, enabled, _finite.finite_rows(cx, total))
        coupling = cx.select(enabled, total, 0.)
        result = dict(qfrc_coupling=coupling)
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

    def kernel(xipos, subtree_com, cdof, exchange_body_force, exchange_body_torque, cloth_enabled, body_finite,
               exchange_active_id, exchange_point_position, exchange_point_velocity, exchange_target_position,
               exchange_target_velocity, exchange_point_force, exchange_node_force):
        return _execute((xipos, subtree_com, cdof, exchange_body_force, exchange_body_torque, cloth_enabled,
                         body_finite, exchange_active_id, exchange_point_position, exchange_point_velocity,
                         exchange_target_position, exchange_target_velocity, exchange_point_force,
                         exchange_node_force), shapes, types, ops, outputs)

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


def build_resident(model, G=1):
    if G != 1:
        raise ValueError('cloth coupling uses G=1')
    _refuse_com_pass(model)
    item, = (item for item in declarations(model) if item.binding == STEP)
    fields = {spec.name: spec for spec in item.state}
    mesh, _ = model.stat[entry.BINDING.segment]
    child = build(mesh, model.nbody, fields['exchange_active'].shape[0])
    child = replace(child, steps=tuple(replace(stage, auxiliary={key: spec for key, spec in stage.auxiliary.items()
                                                               if key not in fields}) for stage in child.steps))
    for name, shape in dict(xipos=(model.nbody, 3), xquat=(model.nbody, 4), cvel=(model.nbody, 6),
                            subtree_com=(model.nbody, 3), cdof=(model.nv, 6)).items():
        fields[name] = FieldSpec(name, shape, 'real', 'coupling', name)
    inputs = {key: key for key in STEP.reads if prod(fields[key].shape)}
    outputs = {key: 'next_' + key for key in STEP.writes if prod(fields[key].shape)}
    fields['body_finite'] = FieldSpec('body_finite', (), 'real', 'coupling', 'body_finite')
    boundary, project = _boundary(model, fields), _project(model, fields)
    values = {value: key for key, value in outputs.items()}
    # the boundary stage's commanded seams, enable flag (cloth_enabled and a finite body pose) and pose flag; the
    # cloth stage's exchange outputs, before the project stage clears them in a held row
    linked = {key: 'linked_' + key for key in ports.WRITES}
    values.update(commanded='cloth_seam_active', stepping='cloth_enabled', body_finite=_FLAG)
    values.update({value: key for key, value in linked.items()})
    incoming = {key: outputs[key] if key in _BOUNDARY else key for key in child.inputs}
    incoming.update(cloth_seam_active='commanded', cloth_enabled='stepping')
    reads = {key: linked.get(key, 'stepping' if key == 'cloth_enabled' else key) for key in project.reads}
    steps = (
        resident.Stage('boundary', boundary, {key: key for key in boundary.reads},
                       {key: outputs.get(key, key) for key in boundary.writes},
                       auxiliary={'commanded': 'cloth_seam_active', 'stepping': 'cloth_enabled', 'body_finite': _FLAG}),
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
