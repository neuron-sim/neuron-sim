# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: per-frame geometry refresh.
"""NKI port of the unreduced sensor rewrite: refresh a resident sensor interval from this frame only."""

from neuron_sim.sensors.contact import unreduced_contact_geom as _unreduced_contact_geom
from neuron_sim.types import DisableBit, SensorType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_unreduced_rewrite",
    summary="Refresh the resident interval of one unreduced contact sensor from this frame on the device.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

execute_ops = _unreduced_contact_geom.execute_ops


def emit(cx, model, sensor_id, matched, *, flip=None):
    """Borrow one [1,K] match row, optional [K,1] flip bits and resident Data fields."""
    if model.opt.disableflags & DisableBit.SENSOR:
        return
    dist, pos, normal = 8, 16, 32
    spec, reduction, capacity = map(int, model.sensor_intprm[sensor_id])
    if model.sensor_type[sensor_id] != SensorType.CONTACT or reduction or not spec or spec & ~(dist | pos | normal):
        raise ValueError('expected an unreduced dist/pos/normal contact sensor')
    source, valid = _unreduced_contact_geom.emit(
        cx, int(model.sensor_adr[sensor_id]), capacity, matched,
        dist=cx.fields['contact_dist'] if spec & dist else None,
        pos=cx.fields['contact_pos'] if spec & pos else None,
        frame=cx.fields['contact_frame'] if spec & normal else None, flip=flip,
    )
    cx.release(valid)
    cx.release(source)
