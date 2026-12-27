# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups.
"""Net force readouts sharing one decode of the current solve's fixed-slot rows."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.forces import contact_force_row_ranges as ranges
from neuron_sim.sensors.contact import contact_sensor_oriented_net as oriented
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
from neuron_sim.sensors.contact.sensor_net_from_rows import BINDING as ROW_BINDING
from neuron_sim.sensors.contact.sensor_net_from_rows import execute_ops
from neuron_sim.types import Binding, ConeType, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_netforce_step",
    summary="Write force-only net contact sensors from one decode of the current solve's fixed-slot rows.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('contact_netforce_step', ROW_BINDING.reads, ROW_BINDING.writes)


def emit(cx, model, candidate, address, dim, geom, frame, friction, force):
    """Update the force-only CONTACT net triples, borrowing all step tiles."""
    ids = [sensor for sensor, kind in enumerate(model.sensor_type) if kind == SensorType.CONTACT
           and tuple(model.sensor_intprm[sensor, :2]) == (2, 3) and model.sensor_dim[sensor] == 3]
    if not ids:
        return
    sensors = SimpleNamespace(**{name: getattr(model, name)[ids] for name in
                                 ('sensor_objtype', 'sensor_objid', 'sensor_reftype', 'sensor_refid', 'sensor_adr')})
    slots = candidate.shape[0]
    dest = cx.fields['sensordata']
    if not slots or not force.shape[0]:
        for start in sensors.sensor_adr:
            triple = dest.rows(int(start), 3)
            cx.issue('fill', triple, triple, 0.)
        return
    cone = model.opt.cone
    index, valid = ranges.emit(cx, candidate, address, dim, cone)
    safe = cx.temp(*index.shape, nl.uint32)
    cx.issue('offset', safe, index, 1)
    cx.release(index)
    padded = cx.temp(force.shape[0] + 1, 1)
    cx.issue('copy', padded.rows(1, force.shape[0]), force)
    sentinel = padded.rows(0, 1)
    cx.issue('fill', sentinel, sentinel, 0.)
    raw = cx.temp(*safe.shape)
    cx.ops.append(('contact_gather', raw.ref(), padded.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(padded)
    cx.release(safe)

    local = cx.temp(slots, 6)
    if cone == ConeType.PYRAMIDAL:
        cx.issue('sum_cols', local.cols(0), raw)
        for axis in (1, 2):
            second = 2 * axis - 1
            delta = cx.binary('sub', raw.cols(second - 1), raw.cols(second))
            cx.issue('mul', delta, delta, friction.cols(axis - 1))
            component = local.cols(axis)
            cx.issue('fill', component, component, 0.)
            cx.issue('copy_if', component, delta, valid.cols(second))
            cx.release(delta)
    else:
        cx.issue('copy', local.cols(0, 3), raw.cols(0, 3))
    cx.release(raw)
    source = model.arrays.get('geom_source')
    selected = _sensor_contact_match.emit(cx, sensors, geom, valid.cols(0), geom_source=source)
    cx.release(valid)
    result = oriented.emit(cx, sensors, geom, selected, frame, local, geom_source=source)
    for index, start in enumerate(sensors.sensor_adr):
        for axis in range(3):
            cx.issue('copy', dest.rows(int(start) + axis, 1), result.rows(index, 1).cols(axis))
    for tile in (result, selected, local):
        cx.release(tile)


def _build(model, group):
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    cx = _conv.Context(group)
    specs = ((model.nsensordata, 1), (count, 1), (count, 1), (count, 1), (count, 2),
             (count, 9), (count, 5), (layout.nefc_max, 1))
    kinds = (np.float32, np.int32, np.int32, np.int32, np.int32, np.float32, np.float32, np.float32)
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(specs, kinds, strict=True)]
    cx.fields['sensordata'] = inputs[0]
    emit(cx, model, *inputs[1:])
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(initial, candidate, address, dim, geom, frame, friction, force):
        tiles = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, source in enumerate((initial, candidate, address, dim, geom, frame, friction, force)):
            nisa.dma_copy(dst=tiles[idx], src=source)
        execute_ops(tiles, ops)
        result = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[0])
        return result

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], kinds)


def build(m, G=1):
    """Build the private physical-batch kernel; no CG or contact forces on the host."""
    return m.cache((__name__, G), lambda: _build(m, G))
