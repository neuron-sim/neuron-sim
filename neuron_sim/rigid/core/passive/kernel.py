"""Resident joint, tendon and body loads in generalized coordinates."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.core.passive_fluid import kernel as passive_fluid
from neuron_sim.rigid.core.passive_gravcomp import kernel as passive_gravcomp
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.rigid.core.passive.static import BINDING, tables
from neuron_sim.types import DisableBit, EnableBit, JointType


def _joints(cx, model, groups, spring):
    for kind, joints, positions, dofs in groups:
        if not len(joints):
            continue
        rotate = kind in (JointType.FREE, JointType.BALL)
        linear = 3 if kind == JointType.FREE else int(not rotate)
        if rotate:
            current = cx.temp(len(joints), 4)
            rest = cx.temp(len(joints), 4)
        for index, joint in enumerate(joints):
            start = int(positions[index, 0])
            stiffness = -float(model.jnt_stiffness[joint])
            for axis in range(linear):
                target = spring.rows(int(dofs[index, axis]), 1)
                position = cx.fields["qpos"].cols(start + axis)
                cx.issue("offset", target, position, -float(model.qpos_spring[start + axis]))
                cx.issue("scale", target, target, stiffness)
            if rotate:
                start += linear
                cx.issue("copy", current.rows(index, 1), cx.fields["qpos"].cols(start, 4))
                for axis in range(4):
                    entry = rest.rows(index, 1).cols(axis)
                    cx.issue("fill", entry, entry, float(model.qpos_spring[start + axis]))
        if rotate:
            unit = _math._normalize_quat(cx, current)
            rotation = _math.emit_quat_sub(cx, unit, rest)
            for index, joint in enumerate(joints):
                for axis in range(3):
                    cx.issue("scale", spring.rows(int(dofs[index, linear + axis]), 1),
                             rotation.rows(index, 1).cols(axis), -float(model.jnt_stiffness[joint]))
            for tile in (current, rest, unit, rotation):
                cx.release(tile)


def _cable(cx, spring, damping, active):
    """Return the signed damper correction, not the full cable tension."""
    zero = cx.binary("fill", spring, 0.)
    positive = cx.binary("greater", damping, zero)
    safe = cx.select(active, spring, 1.)
    ratio = emit_div(cx, damping, safe)
    half = cx.binary("scale", ratio, .5)
    scaled = cx.select(positive, half, ratio)
    magnitude = cx.binary("mask_bits", scaled, 0x7fffffff)
    band = cx.binary("lt", magnitude, 4096.)
    bounded = cx.select(band, scaled, 0.)
    square = cx.binary("mul", bounded, bounded)
    cx.issue("offset", square, square, 1.)
    inverse = emit_rsqrt(cx, square)
    lower = cx.binary("scale", spring, -2.)
    limit = cx.select(positive, lower, spring)
    negative = cx.binary("neg", damping)
    correction = cx.binary("mul", negative, inverse)
    below = cx.binary("greater", lower, correction)
    above = cx.binary("greater", correction, spring)
    cx.issue("copy_if", correction, lower, below)
    cx.issue("copy_if", correction, spring, above)
    cx.issue("copy_if", limit, correction, band)
    result = cx.select(active, limit, 0.)
    for tile in (zero, positive, safe, ratio, half, scaled, magnitude, band, bounded, square,
                 inverse, lower, limit, negative, correction, below, above):
        cx.release(tile)
    return result


def _tendons(cx, model, cables, springs, dampers):
    sums = {}
    for tendon in range(model.ntendon):
        stiffness = float(model.tendon_stiffness[tendon]) if springs else 0.
        damping = float(model.tendon_damping[tendon]) if dampers else 0.
        cable = cables[tendon]
        if not stiffness and (not damping or cable):
            continue
        loads = {}
        if damping:
            velocity = cx.fields["ten_velocity"].rows(tendon, 1)
            loads["qfrc_damper"] = cx.binary("scale", velocity, damping if cable else -damping)
        if stiffness:
            length = cx.fields["ten_length"].rows(tendon, 1)
            lower, upper = model.tendon_lengthspring[tendon]
            stretch = cx.binary("offset", length, -float(upper))
            zero = cx.binary("fill", length, 0.)
            active = cx.binary("greater", stretch, zero)
            displacement = cx.select(active, stretch, 0.)
            if cable:
                magnitude = cx.binary("scale", displacement, stiffness)
                cx.issue("greater", active, magnitude, zero)
                force = cx.select(active, magnitude, 0.)
                if damping:
                    raw = loads["qfrc_damper"]
                    loads["qfrc_damper"] = _cable(cx, force, raw, active)
                    cx.release(raw)
                loads["qfrc_spring"] = cx.binary("neg", force)
                cx.release(force)
                cx.release(magnitude)
            else:
                under = cx.binary("offset", length, -float(lower))
                compressed = cx.binary("lt", under, 0.)
                cx.issue("copy_if", displacement, under, compressed)
                loads["qfrc_spring"] = cx.binary("scale", displacement, -stiffness)
                cx.release(under)
                cx.release(compressed)
            for tile in (stretch, zero, active, displacement):
                cx.release(tile)
        jacobian = cx.fields["ten_J"]
        flattened = jacobian.shape == (model.ntendon * model.nv, 1)
        if flattened:
            direction = jacobian.rows(tendon * model.nv, model.nv)
        else:
            row = jacobian.rows(tendon, 1)
            direction = cx.temp(model.nv, 1)
            for dof in range(model.nv):
                cx.issue("copy", direction.rows(dof, 1), row.cols(dof))
        for name, load in loads.items():
            projected = cx.binary("mul_rows", direction, load)
            if name in sums:
                cx.issue("add", sums[name], sums[name], projected)
                cx.release(projected)
            else:
                sums[name] = projected
            cx.release(load)
        if not flattened:
            cx.release(direction)
    for name, result in sums.items():
        cx.issue("add", cx.fields[name], cx.fields[name], result)
        cx.release(result)


def emit(cx, model, constants):
    """Append to resident fields. Coefficient keys and ordering follow coefficients()."""
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("passive: enableflags SLEEP")
    if not model.nv:
        return
    spring, damper, gravity, fluid, total = (cx.fields[name] for name in BINDING.writes)
    springs = not model.opt.disableflags & DisableBit.SPRING
    dampers = not model.opt.disableflags & DisableBit.DAMPER
    if not (springs or dampers):
        for field in (spring, damper, gravity, fluid, total):
            cx.issue("fill", field, field, 0.)
        return
    groups, cables, _ = tables(model)
    cx.issue("fill", spring, spring, 0.)
    if springs:
        _joints(cx, model, groups, spring)
    if "damping" in constants:
        cx.issue("mul", damper, cx.fields["qvel"], constants["damping"])
        for index in np.flatnonzero(model.dof_damping == 0):
            field = damper.rows(int(index), 1)
            cx.issue("fill", field, field, 0.)
    else:
        cx.issue("fill", damper, damper, 0.)
    _tendons(cx, model, cables, springs, dampers)
    passive_gravcomp.emit(cx, model, (constants["gravity"],) if "gravity" in constants else ())
    passive_fluid.emit(cx, model, tuple(constants[key] for key in ("fluid0", "fluid1", "fluid2") if key in constants))
    cx.issue("add", total, spring, damper)
    cx.issue("add", total, total, fluid)
    if "gravity" in constants:
        masked = cx.binary("mul", gravity, constants["mask"])
        cx.issue("add", total, total, masked)
        cx.release(masked)


def coefficients(model):
    flags = model.opt.disableflags
    values = {}
    if not flags & DisableBit.DAMPER and model.dof_damping.any():
        values["damping"] = -model.dof_damping[:, None]
    bodies = passive_gravcomp._bodies(model)
    if len(bodies):
        weights = model.body_mass[bodies] * model.body_gravcomp[bodies]
        values["gravity"] = -model.opt.gravity * weights[:, None]
        values["mask"] = tables(model)[2][:, None]
    if not (flags & DisableBit.SPRING and flags & DisableBit.DAMPER):
        for index, value in enumerate(passive_fluid.coefficients(model)):
            values[f"fluid{index}"] = value
    return values


def _build(model, group):
    model = model.cast(np.float32)
    cx = conv.Context(group)
    values = coefficients(model)
    tails = {}
    springs = not model.opt.disableflags & DisableBit.SPRING
    dampers = not model.opt.disableflags & DisableBit.DAMPER
    if model.nv and (springs or dampers):
        groups, cables, _ = tables(model)
        if springs and any(len(joints) for _, joints, _, _ in groups):
            tails["qpos"] = (1, model.nq)
        if "damping" in values:
            tails["qvel"] = (model.nv, 1)
        if springs and model.tendon_stiffness.any():
            tails["ten_length"] = (model.ntendon, 1)
        if dampers and (model.tendon_damping * (~cables | (springs & (model.tendon_stiffness != 0)))).any():
            tails["ten_velocity"] = (model.ntendon, 1)
        if "ten_length" in tails or "ten_velocity" in tails:
            tails["ten_J"] = (model.ntendon * model.nv, 1)
        if "gravity" in values or "fluid0" in values:
            tails["xipos"] = (model.nbody, 3)
            if "fluid0" in values:
                tails.update(ximat=(model.nbody, 9), cvel=(model.nbody, 6))
            tails.update(subtree_com=(model.nbody, 3), cdof=(model.nv, 6))
    for name, shape in tails.items():
        cx.fields[name] = cx.temp(*shape)
    inputs = tuple(tails)
    external = {"qpos": (model.nq,), "qvel": (model.nv,), "ten_length": (model.ntendon,),
                "ten_velocity": (model.ntendon,), "ten_J": (model.ntendon, model.nv), "ximat": (model.nbody, 3, 3)}
    input_shapes = tuple((128, group, *external.get(name, tails[name])) for name in inputs)
    constants = {name: cx.temp(*value.shape) for name, value in values.items()}
    indices = tuple(tile.slot for tile in constants.values())
    packed = tuple(np.broadcast_to(values[name], cx.shapes[tile.slot]).astype(np.float32)
                   for name, tile in constants.items())
    outputs = BINDING.writes if model.nv else ("_empty",)
    for name in outputs:
        cx.fields[name] = cx.temp(max(1, model.nv), 1)
    emit(cx, model, constants)
    if not model.nv:
        empty = cx.fields["_empty"]
        cx.issue("fill", empty, empty, 0.)
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    out_shape = (128, group, max(1, model.nv))
    cx.instructions["DMA"] += len(inputs) + len(indices) + len(outputs)

    @nki.jit
    def passive_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None,
                       seventh=None, eighth=None, ninth=None, tenth=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        for index in range(len(indices)):
            nisa.dma_copy(dst=slots[indices[index]], src=conv.shared_constant(packed[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            result = nl.ndarray(out_shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(out_shape))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                       passive_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
