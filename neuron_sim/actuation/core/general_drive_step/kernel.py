"""Resident drive frame: condition valves, project combined forces, then commit history."""

from math import isfinite

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.core import muscle as _muscle
from neuron_sim.actuation.core.actuation import kernel as actuation
from neuron_sim.actuation.drives.dual_chamber_drive import kernel as dual_chamber_drive
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.core.general_drive_step.static import BINDING, scalar_view
from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.types import DisableBit, DynType


def _parameters(model, groups):
    values = {mode: table for mode, (_, table) in _muscle.coefficients(model, groups).items()}
    if hasattr(model, 'chamber_id'):
        count = len(model.chamber_id)
        for array, tail in ((model.chamber_area, (2,)), (model.chamber_volume0, (2,)), (model.chamber_bounds, (2,)),
                            (model.chamber_bulk, ()), (model.chamber_valve, ()), (model.chamber_leak, ())):
            if array.shape != (count, *tail) or not all(isfinite(value) for value in array.flat):
                raise ValueError('invalid chamber parameter')
        if (any(value <= 0 for array in (model.chamber_area, model.chamber_bulk) for value in array.flat)
                or any(value < 0 for array in (model.chamber_valve, model.chamber_leak) for value in array)
                or any(low > high for low, high in model.chamber_bounds)):
            raise ValueError('invalid chamber coefficients or force range')
        values.update(area=model.chamber_area, volume0=model.chamber_volume0, bulk_modulus=model.chamber_bulk,
                      valve_coef=model.chamber_valve, leak_coef=model.chamber_leak, forcerange=model.chamber_bounds,
                      supply_pressure=model.chamber_supply, return_pressure=model.chamber_return,
                      enabled=~groups['disabled'][model.chamber_id])
    return values


def _chambers(cx, model, constants):
    fields = cx.fields
    ids = model.chamber_id
    outputs = model.actuator_outadr[ids]
    starts = model.actuator_actadr[ids]
    pairs = starts[:, None] + np.arange(2)
    control = actuation._control(cx, model, tables(model))
    command = _conv.gather_static(cx, control, model.actuator_ctrladr[ids])
    cx.release(control)
    old = integrate_euler._packed(cx, fields['act'], pairs)
    chamber = dict(constants, pressure=old, ctrl=command,
                   timestep=cx.binary('fill', command, float(model.opt.timestep)))
    for name in ('actuator_length', 'actuator_velocity'):
        chamber[name] = _conv.gather_static(cx, fields[name], outputs)
    chamber['actuator_moment'] = (_conv.gather_static(cx, fields['actuator_moment'], outputs) if model.nv
                                  else cx.binary('fill', command, 0.))
    cx.fields = chamber
    dual_chamber_drive.emit(cx, model.chamber_substeps)
    cx.fields = fields
    _conv.scatter_static(cx, fields['act'], starts, chamber['actuator_force'])
    for name, tile in chamber.items():
        if name not in constants and name != 'pressure':
            cx.release(tile)
    return pairs, old, chamber['pressure']


def emit(cx, model, constants):
    mixed = hasattr(model, 'chamber_id')
    scalar = scalar_view(model) if mixed else model
    if not model.na or model.opt.disableflags & DisableBit.ACTUATION:
        actuation.emit(cx, scalar, constants)
        return
    if mixed:
        pairs, old, pressure = _chambers(cx, scalar, constants)
    actuation.emit(cx, scalar, constants)
    cx.model = model
    groups = [group for group in integration_tables(model)[1] if group[0] != DynType.USER]
    step = float(model.opt.timestep)
    rate = cx.fields['act_dot']
    integrate_euler._advance_activation(cx, rate, groups, step)
    if mixed:
        cx.issue('sub', old, pressure, old)
        cx.issue('scale', old, old, 1. / step)
        for side in range(2):
            _conv.scatter_static(cx, cx.fields['act'], pairs[:, side], pressure.cols(side))
            _conv.scatter_static(cx, rate, pairs[:, side], old.cols(side))
        cx.release(old)
        cx.release(pressure)


def _build(model, group):
    cx = _conv.Context(group)
    model = model.cast(np.float32)
    sizes = dict(ctrl=(model.nu,), act=(model.na,), act_dot=(model.na,), actuator_length=(model.nout,),
                 actuator_velocity=(model.nout,), actuator_moment=(model.nout, model.nv),
                 qfrc_gravcomp=(model.nv,), actuator_force=(model.nout,), qfrc_actuator=(model.nv,))
    enabled = model.nactuator and not model.opt.disableflags & DisableBit.ACTUATION
    needed = BINDING.reads[:-1] if enabled else ('act', 'act_dot')
    inputs = tuple(name for name in needed if all(sizes[name]))
    outputs = tuple(name for name in BINDING.writes if all(sizes[name]))
    for name in dict.fromkeys(inputs + outputs):
        cx.fields[name] = cx.temp(sizes[name][0], sizes[name][-1] if len(sizes[name]) == 2 else 1)
    constants = {}
    loads = []
    if enabled:
        scalar = scalar_view(model) if hasattr(model, 'chamber_id') else model
        for name, values in _parameters(scalar, tables(scalar)).items():
            integer = name == 'enabled'
            table = np.asarray(values, np.int32 if integer else np.float32).reshape(len(values), -1)
            tile = cx.temp(*table.shape, nl.int32 if integer else nl.float32)
            constants[name] = tile
            loads.append((tile.slot, np.broadcast_to(table, cx.shapes[tile.slot]).copy()))
    emit(cx, model, constants)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    input_shapes = tuple((128, group, *sizes[name]) for name in inputs)
    cx.instructions['DMA'] += len(inputs) + len(loads) + len(outputs)

    @nki.jit
    def kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        arguments = (first, second, third, fourth, fifth, sixth)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=arguments[index].reshape(shapes[index]))
        for slot, values in loads:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _conv.execute_ops(slots, ops)
        results = []
        for slot in destinations:
            shape = shapes[slot][:3]
            result = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot].reshape(shape))
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
