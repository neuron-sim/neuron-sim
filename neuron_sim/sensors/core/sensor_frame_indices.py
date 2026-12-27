"""Static source rows for the position, velocity and acceleration frame bindings."""

from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.sensors.core.sensor_acc_frame import static as sensor_acc_frame
from neuron_sim.sensors.core.sensor_pos_frame import static as sensor_pos_frame
from neuron_sim.sensors.core.sensor_vel_frame import static as sensor_vel_frame
from neuron_sim.types import ObjType, SensorType

OPERATOR = Operator(
    name="sensor_frame_indices",
    summary="Static source rows for the position, velocity and acceleration frame bindings.",
    reference=(),
    kernel=(),
    static=(),
    host=("FrameIndex", "SensorFrameIndices", "resolve"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

_STAGES = {
    kind: stage
    for stage, segment in enumerate((sensor_pos_frame, sensor_vel_frame, sensor_acc_frame), start=1)
    for kind in segment.BINDING.sensor_types
}
_FIELDS = {
    ObjType.BODY: ("xipos", "ximat", "body_iquat", None, "nbody"),
    ObjType.XBODY: ("xpos", "xmat", None, None, "nbody"),
    ObjType.GEOM: ("geom_xpos", "geom_xmat", "geom_quat", "geom_bodyid", "ngeom"),
    ObjType.SITE: ("site_xpos", "site_xmat", "site_quat", "site_bodyid", "nsite"),
    ObjType.CAMERA: ("cam_xpos", "cam_xmat", "cam_quat", "cam_bodyid", "ncam"),
}


@dataclass(frozen=True)
class FrameIndex:
    """objid indexes pos, mat and optional model local_quat; bodyid indexes xquat and cvel.

    rootid indexes subtree_com. A non-moving frame has zero velocity without a cvel read.
    """

    objtype: ObjType
    objid: int
    pos: str
    mat: str
    local_quat: str | None
    bodyid: int
    rootid: int
    moving: bool


@dataclass(frozen=True)
class SensorFrameIndices:
    """One declaration; only an implicit world reference is represented by None."""

    sensor_id: int
    sensor_type: SensorType
    obj: FrameIndex
    ref: FrameIndex | None


def resolve(model) -> tuple[SensorFrameIndices, ...]:
    """Resolve a loader Model in declaration order, retaining original sensor IDs."""
    def build():
        frames = {}

        def frame(kind, index):
            key = int(kind), int(index)
            if key not in frames:
                if kind not in _FIELDS:
                    raise NotImplementedError(f"frame object type {kind}")
                pos, mat, quat, owner, size = _FIELDS[kind]
                if not 0 <= index < getattr(model, size):
                    raise ValueError(f"frame object id {index} out of range for type {kind}")
                body = int(index if owner is None else getattr(model, owner)[index])
                root = int(model.body_rootid[body])
                moving = bool(model.body_dofnum[model.body_weldid[body]])
                frames[key] = FrameIndex(ObjType(kind), int(index), pos, mat, quat, body, root, moving)
            return frames[key]

        result = []
        for sensor_id, kind in enumerate(model.sensor_type):
            if kind not in _STAGES or model.sensor_needstage[sensor_id] != _STAGES[kind]:
                continue
            obj = frame(model.sensor_objtype[sensor_id], model.sensor_objid[sensor_id])
            reftype = model.sensor_reftype[sensor_id]
            refid = model.sensor_refid[sensor_id]
            ref = None if (reftype, refid) == (ObjType.UNKNOWN, -1) else frame(reftype, refid)
            result.append(SensorFrameIndices(sensor_id, SensorType(kind), obj, ref))
        return tuple(result)

    return model.cache((__name__, "resolve"), build)
