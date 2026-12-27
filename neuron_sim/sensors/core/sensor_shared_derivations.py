"""Stage-local sensor inputs and their producer lifetimes, without output slots."""

from collections.abc import Iterable
from dataclasses import dataclass

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.solver.postconstraint.rne_postconstraint import static as rne_postconstraint
from neuron_sim.types import DisableBit, Model, ObjType, SensorType

OPERATOR = Operator(
    name="sensor_shared_derivations",
    summary="Stage-local sensor inputs and their producer lifetimes, without output slots.",
    reference=(),
    kernel=(),
    static=(),
    host=("Derivation", "Request", "Sources", "Read", "build", "resolve"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

_STAGES = ("position", "velocity", "acceleration")
_FRAMES = {
    ObjType.BODY: ("xipos", "ximat", None),
    ObjType.XBODY: ("xpos", "xmat", None),
    ObjType.SITE: ("site_xpos", "site_xmat", "site_bodyid"),
    ObjType.GEOM: ("geom_xpos", "geom_xmat", "geom_bodyid"),
    ObjType.CAMERA: ("cam_xpos", "cam_xmat", "cam_bodyid"),
}
_SCALARS = {
    SensorType.JOINTPOS: "qpos", SensorType.BALLQUAT: "qpos", SensorType.CLOCK: "time",
    SensorType.TENDONPOS: "ten_length", SensorType.ACTUATORPOS: "actuator_length",
    SensorType.SUBTREECOM: "subtree_com", SensorType.JOINTVEL: "qvel", SensorType.BALLANGVEL: "qvel",
    SensorType.TENDONVEL: "ten_velocity", SensorType.ACTUATORVEL: "actuator_velocity",
    SensorType.SUBTREELINVEL: "subtree_linvel", SensorType.SUBTREEANGMOM: "subtree_angmom",
    SensorType.ACTUATORFRC: "actuator_force", SensorType.TENDONACTFRC: "actuator_force",
    SensorType.JOINTACTFRC: "qfrc_actuator",
}


@dataclass(frozen=True)
class Derivation:
    stage: str
    obj: tuple[int, int]
    ref: tuple[int, int]
    quantity: str
    inputs: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class Request:
    sensor_id: int
    derivation: Derivation


@dataclass(frozen=True)
class Sources:
    """Generations of official forward inputs, not integration trial states.

    Advance position for new kinematics, velocity for new motion and
    postconstraint for new solved inputs (including rne_postconstraint),
    and actuation for new actuator forces before the solve.
    Each generation covers all fields of its phase, not a buffer address.
    """

    position: int
    velocity: int | None = None
    postconstraint: int | None = None
    intermediate: bool = False
    actuation: int | None = None


@dataclass(frozen=True)
class Read:
    request: Request
    versions: tuple[int, ...]
    producer: int
    refresh: bool


def _moving(model, frame):
    kind, index = frame
    owner = _FRAMES[kind][2]
    body = index if owner is None else getattr(model, owner)[index]
    return model.body_dofnum[model.body_weldid[body]] != 0


def _quantities(model, sensor_id, kind, obj, ref):
    if kind in _SCALARS:
        yield kind.name, (_SCALARS[kind],)
    elif kind == SensorType.CONTACT:
        mask, reduction = model.sensor_intprm[sensor_id, :2]
        fields = ("contact_cand", "contact_geom", "contact_dist", "contact_pos", "contact_frame")
        if obj[0] == ObjType.SITE:
            fields += ("site_xpos", "site_xmat")
        yield "contact_match", fields
        if mask & (128 | 256):
            yield "contact_motion", (*fields, "cvel", "subtree_com")
        if mask & (2 | 4) or reduction >= 2:
            yield "contact_wrench", (*fields, "contact_friction", "efc_active", "efc_force")
    elif kind == SensorType.CAMPROJECTION:
        yield "projection", ("site_xpos", "cam_xpos", "cam_xmat")
    elif kind == SensorType.MAGNETOMETER:
        yield "basis", ("site_xmat",)
    elif kind in plan.SENSOR_FAMILIES["sensor_pos_frame"][1]:
        fields = (*_FRAMES[obj[0]][:2], "xquat")
        if ref[1] >= 0:
            fields += _FRAMES[ref[0]][:2]
        yield "pose", fields
    elif kind in plan.SENSOR_FAMILIES["sensor_vel_frame"][1]:
        fields = ()
        for frame in (obj, ref):
            if frame[1] >= 0 and _moving(model, frame):
                fields += (_FRAMES[frame[0]][0], "cvel", "subtree_com")
        if ref[1] >= 0:
            fields += (_FRAMES[ref[0]][1],)
        yield "motion", fields
        if ref[1] >= 0 and kind == SensorType.FRAMELINVEL:
            yield "separation", (_FRAMES[obj[0]][0], _FRAMES[ref[0]][0])
        if kind in (SensorType.GYRO, SensorType.VELOCIMETER):
            yield "basis", ("site_xmat",)
    else:
        if ref[1] >= 0:
            raise ValueError("acceleration sensors do not support reference frames")
        if kind in (SensorType.FORCE, SensorType.TORQUE):
            yield "wrench", ("cfrc_int",)
            if kind == SensorType.TORQUE:
                yield "offset", ("site_xpos", "subtree_com")
        else:
            yield "acceleration", ("cacc",)
            if kind != SensorType.FRAMEANGACC:
                fields = (_FRAMES[obj[0]][0], "subtree_com", "cacc")
                yield "linear_acceleration", fields + (("cvel",) if _moving(model, obj) else ())
        if kind in (SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE):
            yield "basis", ("site_xmat",)


def _sources(schema, inputs):
    if any(field in rne_postconstraint.BINDING.writes or field == "efc_force" for field in inputs):
        return "position", "velocity", "postconstraint"
    if any(schema[field].stage == "acc" for field in inputs):
        return "position", "velocity", "actuation"
    if any(schema[field].stage == "vel" or field == "qvel" for field in inputs):
        return "position", "velocity"
    return ("position",)


def build(model: Model) -> tuple[Request, ...]:
    """Enumerate reads in formal stage/family order, then declaration order."""
    if not model.nsensor or model.opt.disableflags & DisableBit.SENSOR:
        return ()
    families = {kind: name for name, (_, kinds) in plan.SENSOR_FAMILIES.items() for kind in kinds}
    schema = layout.table(model)
    groups = {}
    for sensor_id, value in enumerate(model.sensor_type):
        kind = SensorType(int(value))
        if kind not in families:
            raise plan.UnsupportedPlanError(f"Unsupported sensor type: {kind.name}")
        name = families[kind]
        number = int(model.sensor_needstage[sensor_id])
        if not 1 <= number <= len(_STAGES) or plan.SENSOR_FAMILIES[name][0] not in (None, _STAGES[number - 1]):
            raise ValueError(f"invalid stage for {kind.name}: {number}")
        groups.setdefault((_STAGES[number - 1], name), []).append((sensor_id, kind))

    requests = []
    for stage in _STAGES:
        for name in plan.SENSOR_FAMILIES:
            if (stage, name) not in groups:
                continue
            binding = ops.locate(name, "static").BINDING
            for sensor_id, kind in groups[stage, name]:
                obj = int(model.sensor_objtype[sensor_id]), int(model.sensor_objid[sensor_id])
                ref = int(model.sensor_reftype[sensor_id]), int(model.sensor_refid[sensor_id])
                for quantity, fields in _quantities(model, sensor_id, kind, obj, ref):
                    inputs = tuple(field for field in binding.reads if field in fields)
                    if (kind not in binding.sensor_types or set(fields) != set(inputs)
                            or not set(inputs) <= schema.keys()):
                        raise ValueError(f"undeclared inputs for {name}: {fields}")
                    key = Derivation(stage, obj, ref, quantity, inputs, _sources(schema, inputs))
                    requests.append(Request(sensor_id, key))
    return tuple(requests)


def resolve(reads: Iterable[tuple[Request, Sources]]) -> tuple[Read, ...]:
    """Resolve one model's ordered reads. Producer is the first read's zero-based index.

    A stage transition ends residency. Start a new call at each forward boundary.
    Position changes also invalidate motion; both invalidate post-solve results.
    """
    resident = {}
    result = []
    stage = None
    for index, (request, sources) in enumerate(reads):
        if sources.intermediate:
            raise ValueError("intermediate derivative state cannot supply sensor reads")
        key = request.derivation
        if stage != key.stage:
            resident.clear()
            stage = key.stage
        for dependencies, (previous, _) in tuple(resident.items()):
            if previous != tuple(getattr(sources, name) for name in dependencies):
                del resident[dependencies]
        versions = tuple(getattr(sources, name) for name in key.sources)
        if None in versions:
            raise ValueError(f"missing {stage} source for {key.quantity}")
        _, producers = resident.setdefault(key.sources, (versions, {}))
        producer = producers.setdefault(key, index)
        result.append(Read(request, versions, producer, producer == index))
    return tuple(result)
