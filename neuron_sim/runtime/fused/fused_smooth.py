"""One smooth forward launch per physical batch; no inter-stage HBM traffic."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime import conv
from neuron_sim.rigid.tendons import tendon_path_from_pose as _tendon_path_from_pose, tendon_path_store as _tendon_path_store
from neuron_sim.rigid.core.acceleration import kernel as acceleration
from neuron_sim.actuation.core.actuation import kernel as actuation
from neuron_sim.rigid.core.camlight import kernel as camlight
from neuron_sim.rigid.core.com_pos import kernel as com_pos
from neuron_sim.rigid.core.com_vel import kernel as com_vel
from neuron_sim.rigid.core.crb import kernel as crb
from neuron_sim.rigid.core.factor_m import kernel as factor_m
from neuron_sim.rigid.core.kinematics import kernel as kinematics
from neuron_sim.rigid.core.passive import kernel as passive
from neuron_sim.rigid.core.rne import kernel as rne
from neuron_sim.rigid.tendons.tendon import kernel as tendon
from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias
from neuron_sim.actuation.core.transmission import kernel as transmission
from neuron_sim.rigid.core.velocity import kernel as velocity
from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame
from neuron_sim.sensors.core.sensor_pos_scalar import kernel as sensor_pos_scalar
from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame
from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar
from neuron_sim.types import Binding, DisableBit

OPERATOR = Operator(
    name="fused_smooth",
    summary="One smooth forward launch per physical batch, with no inter-stage HBM traffic.",
    reference=(),
    kernel=("build", "MODULES", "BINDING", "SENSORS", "segments", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

MODULES = {module.BINDING.segment: module for module in (
    kinematics, com_pos, camlight, tendon, crb, factor_m, transmission, velocity,
    com_vel, passive, rne, tendon_bias, actuation, acceleration,
)}
BINDING = Binding('fused_smooth', ('qpos', 'mocap_pos', 'mocap_quat', 'qvel', 'ctrl', 'act', 'act_dot',
                                   'qfrc_applied', 'qfrc_actuator', 'xfrc_applied'),
                  tuple(dict.fromkeys(field for module in MODULES.values() for field in
                                      (tendon.KERNEL_WRITES if module is tendon else module.BINDING.writes))),
                  calls=tuple(MODULES))
# Position and velocity sensor families the whole fused step evaluates inside its smooth phase. They read
# only smooth-phase fields and write their own rows of sensordata, so they run where the plan puts them among
# the smooth stages; the standalone fused_smooth launch leaves them to their own segments.
SENSORS = {module.BINDING.segment: module for module in (
    sensor_pos_scalar, sensor_pos_frame, sensor_vel_scalar, sensor_vel_frame,
)}


def segments(model):
    return tuple(step.name for step in plan.build_plan(model, through='acceleration').steps
                 if step.kind == 'segment' and step.name in MODULES)


def _coefficients(module, model):
    if module is kinematics:
        names = ('body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis',
                 'qpos0', 'geom_pos', 'geom_quat', 'site_pos', 'site_quat')
        return {name: value.reshape(len(value), -1) for name in names if len(value := getattr(model, name))}
    if module is com_pos:
        inverse = np.asarray([1 / max(mass, np.float32(1e-15)) for mass in model.body_subtreemass], np.float32)
        return {key: np.broadcast_to(value.reshape(model.nbody, -1), (model.nbody, 3))
                for key, value in enumerate((model.body_mass, inverse, model.body_inertia))}
    if module in (camlight, passive):
        return module.coefficients(model)
    if module is crb:
        simple = crb.indices(model)[3]
        return {name: array[:, None] for name, array in (('armature', model.dof_armature),
                                                        ('simple', model.dof_M0[simple])) if len(array)}
    if module is actuation and model.nactuator and not model.opt.disableflags & DisableBit.ACTUATION:
        plans = actuation._muscle.coefficients(model, actuation.tables(model))
        return {mode: values for mode, (_, values) in plans.items()}
    return {}


def _view_shape(module, name, shape, leaf=None):
    if module in SENSORS.values():
        return tuple(leaf.shapes[leaf.input_names.index(name)][2:])
    if (name == 'qpos' and module is not kinematics) or (name == 'qvel' and module is velocity):
        return 1, prod(shape)
    if name == 'ten_J' and module is passive:
        return prod(shape), 1
    return shape


def _build(model, group):
    cx = conv.Context(group)
    static = model.cast(np.float32)
    table = layout.table(model)
    resident, inputs, outputs, stages = {}, {}, {}, []
    for name in segments(model):
        module = MODULES[name]
        if not model.nv and module in (factor_m, passive, rne, tendon_bias, acceleration):
            continue
        leaf = module.build(model, group)
        reads = leaf.reads if leaf.input_names is None else leaf.input_names
        writes = leaf.writes if leaf.output_names is None else leaf.output_names
        paths = tuple(field for field in writes if field in tendon.PATH_WRITES) if module is tendon else ()
        cx.fields = {}
        views, sources = [], []
        for field in dict.fromkeys(reads + writes):
            if field == '_empty' or field in paths:
                continue
            tail = layout.field_shapes(table[field], model)[0]
            if field not in resident:
                resident[field] = cx.temp(tail[0], prod(tail[1:]))
                if field in reads:
                    sources.append((len(inputs), resident[field].slot))
                    inputs[field] = resident[field].slot
            tile = resident[field]
            rows, width = _view_shape(module, field, tile.shape)
            if tile.shape != (rows, width):
                views.append((tile.slot, (128, group, rows, width)))
                tile = conv.Tile(tile.slot, 0, rows, 0, width)
            cx.fields[field] = tile
        constants, loads = {}, []
        for key, value in _coefficients(module, static).items():
            tile = constants[key] = cx.temp(*value.shape)
            loads.append((tile.slot, np.broadcast_to(value, cx.shapes[tile.slot]).astype(np.float32)))
        start = len(cx.ops)
        module.emit(cx, static if module in (kinematics, com_pos, passive) else model,
                    tuple(constants.values()) if module is com_pos else constants)
        if paths:
            generated = dict(zip(tendon.PATH_WRITES, _tendon_path_from_pose.emit(cx, static), strict=True))
            for field in paths:
                cx.fields[field] = generated[field]
        stages.append((tuple(sources), tuple(views), tuple(loads), tuple(cx.ops[start:]), bool(paths)))
        cx.instructions['DMA'] += len(loads)
        for field in writes:
            if field != '_empty':
                resident[field] = cx.fields[field]
                outputs[field] = resident[field].slot
        keep = {tile.slot for tile in resident.values()}
        for index, (_, _, rows, width) in enumerate(cx.shapes):
            if index not in keep and index not in cx.free:
                cx.release(conv.Tile(index, 0, rows, 0, width))

    def shapes_for(fields):
        return tuple((128, group, *layout.field_shapes(table[field], model)[0]) for field in fields)

    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    destinations = tuple(outputs.values())
    output_shapes = shapes_for(outputs)
    blocks = tuple(stages)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def smooth(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None,
               seventh=None, eighth=None, ninth=None, tenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) if shapes[index][2] else None
                 for index in range(len(shapes))]
        for sources, aliases, coefficients, ops, has_paths in blocks:
            for number, index in sources:
                nisa.dma_copy(dst=slots[index], src=args[number].reshape(shapes[index]))
            for index, value in coefficients:
                nisa.dma_copy(dst=slots[index], src=conv.shared_constant(value))
            for index, shape in aliases:
                slots[index] = slots[index].reshape(shape)
            if has_paths:
                _tendon_path_store.execute_ops(slots, ops)
            else:
                conv.execute_ops(slots, ops)
            for index, _shape in aliases:
                slots[index] = slots[index].reshape(shapes[index])
        results = []
        for number in range(len(destinations)):
            shape = output_shapes[number]
            result = nl.ndarray(shape, dtype=dtypes[destinations[number]], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[destinations[number]].reshape(shape))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, tuple(inputs), tuple(outputs), group, cx.instructions, cx.peak,
                       smooth, shapes_for(inputs), input_names=tuple(inputs), output_names=tuple(outputs))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
