"""Post-solve through advance, or through the immutable RK4 entry snapshot."""

from dataclasses import replace
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
from neuron_sim.sensors.core.sensor_acc_scalar import kernel as sensor_acc_scalar
from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact
from neuron_sim.runtime.resident_plan import Plan, Stage
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="integrate_finish_fused",
    summary="Post-solve stages through the advance, or through the immutable RK4 entry snapshot.",
    reference=(),
    kernel=("build", "MODULES", "BINDING", "segments", "build_resident"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

MODULES = {module.BINDING.segment: module for module in (
    rne_postconstraint, sensor_acc_scalar, sensor_acc_frame, sensor_contact,
    check_state, integrate_euler, integrate_implicit, integrate_rk4,
)}
BINDING = Binding('integrate_finish_fused',
                  tuple(dict.fromkeys(name for module in MODULES.values() for name in module.BINDING.reads)),
                  tuple(dict.fromkeys(name for module in MODULES.values() for name in module.BINDING.writes))
                  + ('act_dot',), calls=tuple(MODULES))


def segments(model):
    """The contiguous suffix after the last constraint step; advance extensions follow it."""
    steps = plan.build_plan(model).steps
    start = max(index for index, step in enumerate(steps) if step.group == 'constraints') + 1
    end = next(index for index, step in enumerate(steps) if step.group == 'integrate')
    suffix = steps[start:end + 1]
    if any(step.kind != 'segment' or step.name not in MODULES for step in suffix):
        raise plan.UnsupportedPlanError('cannot fuse across a render or unknown post-solve step')
    return tuple(step.name for step in suffix)


def _leaf(model, group, modules, snapshot):
    context = integrate_euler.EulerContext(group)
    table = layout.table(model)
    inputs, outputs, constants = {}, {}, {}

    def allocate(name):
        if name not in context.fields:
            spec = table[name]
            tail = layout.field_shapes(spec, model)[0]
            dtype = nl.float32 if spec.kind == 'real' else nl.int32
            context.fields[name] = context.temp(tail[0] if tail else 1, prod(tail[1:]), dtype)
        return context.fields[name].slot

    for module in modules:
        kernel = snapshot if module is integrate_rk4 else module.build(model, group)
        for name in kernel.reads if kernel.input_names is None else kernel.input_names:
            if name not in outputs:
                inputs[name] = allocate(name)
        for name in kernel.writes if kernel.output_names is None else kernel.output_names:
            outputs[name] = allocate(name)

    static = model.cast(np.float32)
    loads = []
    if sensor_contact in modules and 'contact_dist' in inputs:
        metadata = sensor_contact.candidate_table(static)
        tile = constants['candidates'] = context.temp(*metadata.shape)
        loads.append((tile.slot, np.broadcast_to(metadata, context.shapes[tile.slot]).copy()))
    advance_constants = ()
    if modules[-1] is integrate_euler and 'M' in inputs:
        damping = context.temp(model.nv, 1)
        advance_constants = (damping,)
        offsets = integrate_euler._damping(model).reshape(model.nv, 1)
        loads.append((damping.slot, np.broadcast_to(offsets, context.shapes[damping.slot]).copy()))
    for module in modules[:-2]:
        module.emit(context, static, constants if module is sensor_contact else {})
    post = tuple(context.ops)
    context.ops.clear()
    original = context.fields.copy()
    views = []
    for name in check_state.BINDING.reads[:-1]:
        if name not in original:
            context.fields[name] = context.temp(1, 0)
            continue
        tile = original[name]
        width = prod(tile.shape)
        views.append((tile.slot, (128, group, 1, width)))
        context.fields[name] = _conv.Tile(tile.slot, 0, 1, 0, width)
    check_state.emit(context, model, {})
    checks = tuple(context.ops)
    context.ops.clear()
    context.fields = original
    if snapshot is None:
        modules[-1].emit(context, model, advance_constants)
    blocks = context.blocks()
    aliases, coefficients = tuple(views), tuple(loads)
    shapes, types = tuple(context.shapes), tuple(context.dtypes)
    sources, targets = tuple(inputs.values()), tuple(outputs.values())
    context.instructions['DMA'] += len(sources) + len(targets) + len(loads)

    @nki.jit
    def finish(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None,
               arg32=None, arg33=None, arg34=None, arg35=None, arg36=None, arg37=None, arg38=None, arg39=None,
               arg40=None, arg41=None, arg42=None, arg43=None, arg44=None, arg45=None, arg46=None, arg47=None,
               arg48=None, arg49=None, arg50=None, arg51=None, arg52=None, arg53=None, arg54=None, arg55=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26,
                arg27, arg28, arg29, arg30, arg31, arg32, arg33, arg34, arg35, arg36, arg37, arg38, arg39,
                arg40, arg41, arg42, arg43, arg44, arg45, arg46, arg47, arg48, arg49, arg50, arg51, arg52,
                arg53, arg54, arg55)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[-1] else None
                 for index, shape in enumerate(shapes)]
        for number, index in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=args[number])
        for index, value in coefficients:
            nisa.dma_copy(dst=slots[index], src=_conv.shared_constant(value))
        sensor_contact.execute_ops(slots, post)
        for index, shape in aliases:
            slots[index] = slots[index].reshape(shape)
        _conv.execute_ops(slots, checks)
        for index, _shape in aliases:
            slots[index] = slots[index].reshape(shapes[index])
        integrate_euler.execute_blocks(slots, blocks)
        results = []
        for index in targets:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.float32 if table[name].kind == 'real' else np.int32 for name in inputs)
    return _conv.Kernel(BINDING.segment, tuple(inputs), tuple(outputs), group, context.instructions,
                        context.peak, finish, tuple(shapes[index] for index in sources), dtypes)


def _build(model, group):
    modules = tuple(MODULES[name] for name in segments(model))
    if modules[-2] is not check_state:
        raise plan.UnsupportedPlanError('expected check_state immediately before integration')
    if modules[-1] is not integrate_rk4:
        return _leaf(model, group, modules, None)
    resident = integrate_rk4.build_resident(model, group)
    initial, *remaining = resident.steps
    if initial.name != 'initial' or initial.target.segment != 'rk4_snapshot':
        raise ValueError('expected resident RK4 snapshot')
    fused = _leaf(model, group, modules, initial.target)
    extra = {name: 'post_' + name for name in fused.writes if name not in initial.outputs}
    reads = {name: name for name in fused.reads}
    entry = replace(initial, target=fused, inputs=reads, outputs=initial.outputs | extra)
    tail = tuple(replace(step, inputs={port: extra.get(value, value) for port, value in step.inputs.items()})
                 for step in remaining)
    return replace(resident, inputs=resident.inputs | reads, steps=(entry, *tail),
                   values=resident.values | {value: name for name, value in extra.items()},
                   outputs=resident.outputs | extra)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def build_resident(m, G=1):
    if type(G) is not int or G != 1:
        raise ValueError('resident integration requires G=1')
    target = build(m, G)
    if isinstance(target, Plan):
        return target
    reads = {name: name for name in target.reads}
    writes = {name: 'out_' + name for name in target.writes}
    return Plan(reads, {value: name for name, value in writes.items()},
                (Stage('finish', target, reads, writes),), writes)
