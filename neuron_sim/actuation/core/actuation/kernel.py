"""Scalar actuator dynamics and dense per-environment force projection."""

from math import exp

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.actuation.core import muscle as _muscle
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.actuation.core.actuation.static import BINDING, tables
from neuron_sim.types import BiasType, DisableBit, DynType, GainType


def _clip(cx, value, limits):
    for sign, bound in zip((1, -1), limits, strict=True):
        edge = cx.binary("fill", value, float(bound))
        mask = cx.binary("greater", edge, value) if sign == 1 else cx.binary("greater", value, edge)
        cx.issue("copy_if", value, edge, mask)
        cx.release(mask)
        cx.release(edge)


def _reduce_rows(cx, tile, op):
    count = tile.shape[0]
    while count > 1:
        half = (count + 1) // 2
        left = tile.rows(0, count - half)
        cx.issue(op, left, left, tile.rows(half, count - half))
        count = half
    return tile.rows(0, 1)


def _wrap(cx, value, reference, period):
    if not period:
        return
    ratio = cx.binary("sub", value, reference)
    cx.issue("scale", ratio, ratio, 1. / period)
    magnitude = cx.binary("abs", ratio)
    rounded = cx.binary("offset", magnitude, 2.**23)
    cx.issue("offset", rounded, rounded, -2.**23)
    large = cx.binary("ge", magnitude, 2.**23)
    cx.issue("copy_if", rounded, magnitude, large)
    cx.release(large)
    cx.issue("sub", magnitude, magnitude, rounded)
    cx.issue("ge", magnitude, magnitude, .5)
    cx.issue("add", rounded, rounded, magnitude)
    cx.release(magnitude)
    negative = cx.binary("lt", ratio, 0.)
    cx.issue("neg", ratio, rounded)
    cx.issue("copy_if", rounded, ratio, negative)
    cx.release(negative)
    cx.release(ratio)
    cx.issue("scale", rounded, rounded, period)
    cx.issue("sub", value, value, rounded)
    cx.release(rounded)


def _affine(cx, params, length, velocity):
    result = cx.binary("scale", length, float(params[1]))
    cx.issue("offset", result, result, float(params[0]))
    term = cx.binary("scale", velocity, float(params[2]))
    cx.issue("add", result, result, term)
    cx.release(term)
    return result


def _control(cx, model, groups):
    control = cx.binary("copy", cx.fields["ctrl"])
    if not model.opt.disableflags & DisableBit.CLAMPCTRL:
        for idx in groups["ctrl_limit"]:
            _clip(cx, control.rows(int(model.actuator_ctrladr[idx]), 1), model.actuator_ctrlrange[idx])
    valid = cx.binary("abs", control)
    cx.issue("le", valid, valid, 1e10)
    good = _reduce_rows(cx, valid, "mul")
    for idx in range(model.nu):
        column = control.rows(idx, 1)
        clean = cx.select(good, column, 0.)
        cx.issue("copy", column, clean)
        cx.release(clean)
    cx.release(valid)
    return control


def _forces(cx, model, groups, force, constants):
    control = _control(cx, model, groups)
    muscles = _muscle.emit(cx, model, control, _muscle.coefficients(model, groups), constants)
    for idx in range(model.nactuator):
        out = int(model.actuator_outadr[idx])
        length = cx.fields["actuator_length"].rows(out, 1)
        velocity = cx.fields["actuator_velocity"].rows(out, 1)
        value = cx.binary("copy", control.rows(int(model.actuator_ctrladr[idx]), 1))
        period = float(groups["period"][idx])
        dyn = model.actuator_dyntype[idx]
        if dyn != DynType.NONE:
            adr = int(model.actuator_actadr[idx])
            state = cx.fields["act"].rows(adr, 1)
            deriv = cx.fields["act_dot"].rows(adr, 1)
            step = float(model.opt.timestep)
            if dyn == DynType.INTEGRATOR:
                cx.issue("copy", deriv, value)
            elif dyn != DynType.MUSCLE:
                tau = max(float(model.actuator_dynprm[idx, 0]), 1e-15)
                _wrap(cx, value, state, period)
                cx.issue("sub", deriv, value, state)
                cx.issue("scale", deriv, deriv, 1. / tau)
                if dyn == DynType.FILTEREXACT:
                    step = tau * (1. - exp(-step / tau))
            if model.actuator_actearly[idx]:
                cx.issue("scale", value, deriv, step)
                cx.issue("add", value, state, value)
                if model.actuator_actlimited[idx]:
                    _clip(cx, value, model.actuator_actrange[idx])
            else:
                cx.issue("copy", value, state)
        dst = force.rows(out, 1)
        if groups["disabled"][idx]:
            cx.issue("fill", dst, dst, 0.)
        else:
            _wrap(cx, value, length, period)
            gain = model.actuator_gainprm[idx]
            if model.actuator_gaintype[idx] == GainType.AFFINE:
                factor = _affine(cx, gain, length, velocity)
                cx.issue("mul", dst, value, factor)
                cx.release(factor)
            elif model.actuator_gaintype[idx] == GainType.MUSCLE:
                cx.issue("mul", dst, value, muscles["gain"][1][idx])
            else:
                cx.issue("scale", dst, value, float(gain[0]))
            if model.actuator_biastype[idx] == BiasType.AFFINE:
                bias = _affine(cx, model.actuator_biasprm[idx], length, velocity)
                cx.issue("add", dst, dst, bias)
                cx.release(bias)
            elif model.actuator_biastype[idx] == BiasType.MUSCLE:
                cx.issue("add", dst, dst, muscles["bias"][1][idx])
        cx.release(value)
    cx.release(control)
    for tile, _ in muscles.values():
        cx.release(tile)


def _limit_forces(cx, model, groups, force, forcerange=True):
    for tendon in sorted(set(groups["tendon_id"])):
        indices = groups["tendon"][groups["tendon_id"] == tendon]
        rows = [force.rows(int(model.actuator_outadr[idx]), 1) for idx in indices]
        total = cx.binary("copy", rows[0])
        for row in rows[1:]:
            cx.issue("add", total, total, row)
        clipped = cx.binary("copy", total)
        _clip(cx, clipped, model.tendon_actfrcrange[tendon])
        size = cx.binary("abs", total)
        zero = cx.binary("fill", total, 0.)
        nonzero = cx.binary("greater", size, zero)
        denom = cx.select(nonzero, total, 1.)
        quotient = emit_div(cx, clipped, denom)
        scale = cx.select(nonzero, quotient, 1.)
        for row in rows:
            cx.issue("mul", row, row, scale)
        for tile in (total, clipped, size, zero, nonzero, denom, quotient, scale):
            cx.release(tile)
    if not forcerange:
        return
    for idx in groups["force_limit"]:
        _clip(cx, force.rows(int(model.actuator_outadr[idx]), 1), model.actuator_forcerange[idx])


def _gravity(model, groups):
    return bool(groups["has_gravcomp"] and not model.opt.disableflags & DisableBit.GRAVITY and any(model.opt.gravity))


def _zero_outputs(cx):
    for name in ("actuator_force", "qfrc_actuator"):
        if name in cx.fields:
            dst = cx.fields[name]
            cx.issue("fill", dst, dst, 0.)


def emit(cx, model, constants=()):
    model = model.cast(np.float32)
    groups = tables(model)
    if not model.nactuator or model.opt.disableflags & DisableBit.ACTUATION:
        _zero_outputs(cx)
        return
    force = cx.fields["actuator_force"]
    _forces(cx, model, groups, force, constants)
    _limit_forces(cx, model, groups, force)
    _project(cx, model, groups, force)


def _project(cx, model, groups, force):
    """``qfrc_actuator``: ``actuator_moment^T force``, gravity compensation, the joints' ``actfrcrange``."""
    if model.nv:
        moment = cx.fields["actuator_moment"]
        products = cx.temp(model.nout, model.nv)
        for col in range(model.nv):
            cx.issue("mul", products.cols(col), moment.cols(col), force)
        reduced = _reduce_rows(cx, products, "add")
        grav = _gravity(model, groups)
        generalized = cx.fields["qfrc_actuator"]
        for col in range(model.nv):
            dst = generalized.rows(col, 1)
            if grav and groups["gravcomp"][col]:
                cx.issue("add", dst, reduced.cols(col), cx.fields["qfrc_gravcomp"].rows(col, 1))
            else:
                cx.issue("copy", dst, reduced.cols(col))
        cx.release(products)
        for idx in groups["joint_limit"]:
            _clip(cx, generalized.rows(int(model.jnt_dofadr[idx]), 1), model.jnt_actfrcrange[idx])


def _build(model, group):
    cx = conv.Context(group)
    sizes = dict(ctrl=(model.nu,), act=(model.na,), actuator_length=(model.nout,), actuator_velocity=(model.nout,),
                 actuator_moment=(model.nout, model.nv), qfrc_gravcomp=(model.nv,), act_dot=(model.na,),
                 actuator_force=(model.nout,), qfrc_actuator=(model.nv,))
    enabled = model.nactuator and not model.opt.disableflags & DisableBit.ACTUATION
    needed = BINDING.reads[:-1] if enabled else ("act_dot",)
    inputs = tuple(name for name in needed if all(sizes[name]))
    outputs = tuple(name for name in BINDING.writes if all(sizes[name]))
    for name in dict.fromkeys(inputs + outputs):
        rows, *width = sizes[name]
        cx.fields[name] = cx.temp(rows, width[0] if width else 1)
    static_model = model.cast(np.float32)
    plans = _muscle.coefficients(static_model, tables(static_model)) if enabled else {}
    constants = {mode: cx.temp(*values.shape) for mode, (_, values) in plans.items()}
    loads = tuple((tile.slot, np.broadcast_to(plans[mode][1], cx.shapes[tile.slot]).copy())
                  for mode, tile in constants.items())
    emit(cx, model, constants)
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    input_shapes = tuple((128, group, *sizes[name]) for name in inputs)
    cx.instructions["DMA"] += len(inputs) + len(outputs) + len(loads)

    @nki.jit
    def actuation_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        arguments = (first, second, third, fourth, fifth, sixth, seventh)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=arguments[index].reshape(shapes[index]))
        for slot, values in loads:
            nisa.dma_copy(dst=slots[slot], src=conv.shared_constant(values))
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            shape = shapes[index][:3]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shape))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, bound,
                       actuation_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak


_TRANSMIT_SEGMENT = "actuation_transmit"
_TRANSMIT_READS = ("actuator_force", "actuator_moment", "qfrc_gravcomp")
_TRANSMIT_WRITES = ("actuator_force", "qfrc_actuator")


def emit_transmit(cx, model, forcerange=False):
    """The transmission of the force in ``cx.fields["actuator_force"]``, as ``reference.transmit`` computes it.

    With ``forcerange`` the actuators of groups turned off by ``opt.disableactuator`` get zero force first. Then the
    forces on a force-limited tendon are scaled so the tendon total is in its ``actfrcrange``, with ``forcerange``
    the force-limited actuators are clipped to their ``forcerange``, and ``qfrc_actuator`` is the joint load of the
    result (``_project``: moment, gravity compensation, joint ``actfrcrange``). The same instructions as the
    corresponding part of :func:`emit`. Both outputs are zero when the model has no actuators or actuation is
    disabled.
    """
    model = model.cast(np.float32)
    groups = tables(model)
    if not model.nactuator or model.opt.disableflags & DisableBit.ACTUATION:
        _zero_outputs(cx)
        return
    force = cx.fields["actuator_force"]
    if forcerange:
        for idx in np.flatnonzero(groups["disabled"]):
            dst = force.rows(int(model.actuator_outadr[idx]), 1)
            cx.issue("fill", dst, dst, 0.)
    _limit_forces(cx, model, groups, force, forcerange)
    _project(cx, model, groups, force)


def _build_transmit(model, forcerange, group):
    cx = conv.Context(group)
    sizes = dict(actuator_force=(model.nout,), actuator_moment=(model.nout, model.nv), qfrc_gravcomp=(model.nv,),
                 qfrc_actuator=(model.nv,))
    static_model = model.cast(np.float32)
    enabled = model.nactuator and not model.opt.disableflags & DisableBit.ACTUATION
    needed = _TRANSMIT_READS if enabled and _gravity(static_model, tables(static_model)) else _TRANSMIT_READS[:2]
    # with actuators enabled every input but qfrc_gravcomp (nv = 0) has elements, so the inputs are a prefix of
    # _TRANSMIT_READS and a launch passes them in the order of the kernel's parameters
    inputs = tuple(name for name in (needed if enabled else ()) if all(sizes[name]))
    outputs = tuple(name for name in _TRANSMIT_WRITES if all(sizes[name]))
    for name in dict.fromkeys(inputs + outputs):
        rows, *width = sizes[name]
        cx.fields[name] = cx.temp(rows, width[0] if width else 1)
    emit_transmit(cx, model, forcerange)
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    input_shapes = tuple((128, group, *sizes[name]) for name in inputs)
    cx.instructions["DMA"] += len(inputs) + len(outputs)

    @nki.jit
    def actuation_transmit_kernel(actuator_force=None, actuator_moment=None, qfrc_gravcomp=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        arguments = (actuator_force, actuator_moment, qfrc_gravcomp)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=arguments[index].reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            shape = shapes[index][:3]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shape))
            results.append(result)
        return tuple(results)

    return conv.Kernel(_TRANSMIT_SEGMENT, _TRANSMIT_READS, _TRANSMIT_WRITES, group, cx.instructions, bound,
                       actuation_transmit_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build_transmit(m, forcerange=False, G=1):
    """The kernel of :func:`transmit` for model ``m``: with ``forcerange`` or without, ``G`` environments per
    partition. Cached on the model."""
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, "transmit", bool(forcerange), G), lambda: _build_transmit(m, bool(forcerange), G))


def transmit(m, d, force, moment=None, *, forcerange=False):
    """Kernel form of ``reference.transmit``: ``(actuator_force, qfrc_actuator)`` of the (nenv, nu) ``force``.

    ``moment`` defaults to ``d.actuator_moment``; ``d`` also gives ``qfrc_gravcomp`` and the shapes. One lane per
    environment; the kernel runs on the device ``runtime.executor`` selects (``ops.entry('actuation', 'transmit',
    'transmit')(..., device=...)`` selects the Sim's). Both results are float32, cast to ``d``'s dtypes.
    """
    from neuron_sim.types import make_data_class

    kernel = build_transmit(m, forcerange)
    nenv = d.nenv
    moment = d.actuator_moment if moment is None else moment
    arrays = dict(actuator_force=np.ascontiguousarray(force, dtype=np.float32),
                  actuator_moment=np.ascontiguousarray(moment, dtype=np.float32),
                  qfrc_gravcomp=np.ascontiguousarray(d.qfrc_gravcomp, dtype=np.float32),
                  qfrc_actuator=np.zeros(np.shape(d.qfrc_actuator), np.float32))
    data = make_data_class(tuple(arrays))(nenv, np.float32, **arrays)
    result = kernel.simulate(data)
    return (result.actuator_force.astype(d.actuator_force.dtype, copy=False),
            result.qfrc_actuator.astype(d.qfrc_actuator.dtype, copy=False))
