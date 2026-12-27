"""Model-only input edges for the three forward sensor stages."""

from dataclasses import dataclass, replace

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.types import DisableBit, Model, ObjType, SensorType

OPERATOR = Operator(
    name="sensor_stage_inputs",
    summary="Model-only input edges for the three forward sensor stages.",
    reference=(),
    kernel=(),
    static=(),
    host=("STAGES", "Sensor", "Entry", "StageInputs", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

STAGES = ("position", "velocity", "acceleration")


@dataclass(frozen=True)
class Sensor:
    sensor_id: int
    sensor_type: SensorType
    objtype: ObjType
    objid: int
    reftype: ObjType
    refid: int


@dataclass(frozen=True)
class Entry:
    """One forward call; producer names align with fields, None denotes resident input."""

    segment: str
    sensors: tuple[Sensor, ...]
    fields: tuple[str, ...]
    producers: tuple[str | None, ...]


@dataclass(frozen=True)
class StageInputs:
    stage: str
    entries: tuple[Entry, ...]

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(field for entry in self.entries for field in entry.fields))


def _declarations(model):
    families = {kind: (name, stage) for name, (stage, kinds) in plan.SENSOR_FAMILIES.items() for kind in kinds}
    declarations = {}
    for index in range(model.nsensor):
        kind = SensorType(model.sensor_type[index])
        name, stage = families[kind]
        need = int(model.sensor_needstage[index])
        if need not in (1, 2, 3) or (stage and stage != STAGES[need - 1]):
            raise ValueError(f"{kind.name}: invalid sensor_needstage {need}")
        sensor = Sensor(index, kind, ObjType(model.sensor_objtype[index]), int(model.sensor_objid[index]),
                        ObjType(model.sensor_reftype[index]), int(model.sensor_refid[index]))
        declarations.setdefault((STAGES[need - 1], name), []).append(sensor)
    return declarations


def _contact_view(model, sensors):
    """CONTACT build groups all rows together; isolate its stage and its table cache."""
    indices = [sensor.sensor_id for sensor in sensors]
    arrays = {name: values[indices] if name.startswith("sensor_") else values
              for name, values in model.arrays.items()}
    return replace(model, arrays=arrays, sizes={**model.sizes, "nsensor": len(indices)})


def _producer(model, specs, writers, field, stage):
    category = specs[field].stage
    if stage == "position" and (field == "qvel" or category == "vel"):
        raise ValueError(f"{stage}: velocity input {field}")
    if stage != "acceleration" and (category == "acc" or field == "efc_force"):
        raise ValueError(f"{stage}: acceleration input {field}")
    if field in writers:
        return writers[field]
    if category == "state" or field == "contact_adhesion" or (field == "qfrc_actuator" and not model.nu):
        return None
    raise ValueError(f"{stage}: no preceding producer for {field}")


def build(model: Model) -> tuple[StageInputs, ...]:
    """Describe direct edges in forward order, including the postconstraint call, without Data.

    The fields are the pruned input ports of each step's built kernel, so this needs the NKI
    toolchain (``ops.ToolchainMissing`` without it). Models without active sensors return early.
    """
    if not model.nsensor or model.opt.disableflags & DisableBit.SENSOR:
        return tuple(StageInputs(stage, ()) for stage in STAGES)

    steps = plan.forward_steps(plan.build_plan(model))
    pending = _declarations(model)
    stages = {stage: [] for stage in STAGES}
    specs = layout.table(model)
    writers = {}
    for step in steps:
        if not pending:
            break
        if step.kind in ("copy", "zero"):
            writers[step.name.split()[0]] = step.name
            continue
        if step.kind == "extension":
            writers.update(dict.fromkeys(step.extension.binding.writes, step.name))
            continue
        module = ops.locate(step.name, "kernel")
        if step.group == "sensors" or step.name == "rne_postconstraint":
            sensors = tuple(pending.pop((step.stage, step.name), ()))
            if step.group == "sensors" and not sensors:
                raise ValueError(f"unexpected sensor step: {step.stage}/{step.name}")
            view = _contact_view(model, sensors) if step.name == "sensor_contact" else model
            inputs = module.build(view).input_names
            fields = tuple(name for name in inputs if name != "sensordata")
            producers = tuple(_producer(model, specs, writers, field, step.stage) for field in fields)
            stages[step.stage].append(Entry(step.name, sensors, fields, producers))
        writers.update(dict.fromkeys(module.BINDING.writes, step.name))
    if pending:
        raise ValueError(f"missing sensor steps: {tuple(pending)}")
    return tuple(StageInputs(stage, tuple(entries)) for stage, entries in stages.items())
