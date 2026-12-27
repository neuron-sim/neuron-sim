"""Versioned dynamics ports for one official forward observation."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan
from neuron_sim.sensors.core import sensor_stage_inputs
from neuron_sim.types import Model

OPERATOR = Operator(
    name="sensor_input_versions",
    summary="Versioned dynamics ports read by the sensors of one forward observation.",
    reference=(),
    kernel=(),
    static=(),
    host=("Call", "Version", "Read", "Inputs", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Call:
    index: int
    stage: str
    segment: str


@dataclass(frozen=True)
class Version:
    """None denotes the incoming snapshot, never the integrated state."""

    generation: Hashable
    producer: Call | None
    field: str


@dataclass(frozen=True)
class Read:
    consumer: Call
    sensors: tuple[sensor_stage_inputs.Sensor, ...]
    inputs: tuple[Version, ...]


@dataclass(frozen=True)
class Inputs:
    producers: tuple[Call, ...]
    reads: tuple[Read, ...]

    def resolve[Tag](self, tags: Mapping[Version, Tag]) -> tuple[tuple[Tag, ...], ...]:
        """Return argument tags per call, with no fallback to another field generation."""
        return tuple(tuple(tags[version] for version in read.inputs) for read in self.reads)


def build(model: Model, generation: Hashable = 0) -> Inputs:
    """Use a distinct generation per forward when sharing a version table.

    Producers are direct writers in schedule order. Reads include the inputs
    of rne_postconstraint and follow physical port order excluding sensordata.
    The ports come from sensor_stage_inputs.build, which needs the NKI toolchain.
    """
    stages = sensor_stage_inputs.build(model)
    pending = {(stage.stage, entry.segment): entry for stage in stages for entry in stage.entries}
    if not pending:
        return Inputs((), ())

    latest = {}
    required = set()
    reads = []
    for index, step in enumerate(plan.forward_steps(plan.build_plan(model))):
        call = Call(index, step.stage, step.name)
        entry = pending.pop((step.stage, step.name), None)
        if entry is not None:
            inputs = []
            for field, name in zip(entry.fields, entry.producers, strict=True):
                producer = None if name is None else latest[name]
                if producer is not None:
                    required.add(producer)
                inputs.append(Version(generation, producer, field))
            reads.append(Read(call, entry.sensors, tuple(inputs)))
        latest[step.name] = call
    if pending:
        raise ValueError(f"missing observation calls: {tuple(pending)}")
    return Inputs(tuple(sorted(required, key=lambda call: call.index)), tuple(reads))
