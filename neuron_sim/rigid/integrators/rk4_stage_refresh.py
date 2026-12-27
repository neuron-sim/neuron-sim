"""Logical forward versions for RK4, before kernel specialization or storage reuse."""

from dataclasses import dataclass

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan
from neuron_sim.runtime.resident_rigid import resident_rk4_effects
from neuron_sim.types import DisableBit, Model

OPERATOR = Operator(
    name="rk4_stage_refresh",
    summary="Describe and check the field versions each of the four RK4 forward evaluations reads and writes.",
    reference=(),
    kernel=(),
    static=(),
    host=("Call", "Stage", "Refresh", "build", "validate"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class Call:
    """Data ports -> local versions. Dependencies are transitive trial fields."""

    step: plan.Step
    inputs: dict[str, str]
    outputs: dict[str, str]
    dependencies: frozenset[str]
    inactive: frozenset[str]


@dataclass(frozen=True)
class Stage:
    index: int
    fraction: float
    state: dict[str, str]
    initialize: dict[str, str]
    invalidate: frozenset[str]
    calls: tuple[Call, ...]
    outputs: dict[str, str]


@dataclass(frozen=True)
class Refresh:
    invariants: frozenset[str]
    stages: tuple[Stage, ...]


def _absent(model, declaration):
    optional = set()
    if not model.ntendon:
        optional.update(('ten_length', 'ten_J', 'ten_velocity'))
    if not model.nu:
        optional.update(('actuator_moment', 'actuator_velocity', 'qfrc_actuator'))
    if not model.na:
        optional.update(('act', 'act_dot'))
    if not any(step.group == 'collision' for step in declaration.steps):
        optional.update(name for name in declaration.inputs if name.startswith('contact_'))
    return optional


def _stage(model, declaration, external, fraction):
    index = declaration.index
    prefix = f'f{index}'
    state = {name: f'{prefix}_{name}' for name in ('qpos', 'qvel', 'time', 'act') if name != 'act' or model.na}
    dependencies = {name: frozenset((name,)) for name in state}
    ignored = declaration.diagnostics | declaration.observations
    optional = _absent(model, declaration)
    late_velocity = any(step.name == 'com_vel' and step.stage == 'velocity' for step in declaration.steps)

    initialize, outputs, calls = {}, {}, []
    for step, binding in zip(declaration.steps, declaration.bindings, strict=True):
        writes = [name for name in binding.writes if name not in ignored and name not in optional]
        if not writes:
            continue
        inputs, inactive = {}, set()
        for name in binding.reads:
            if name in ignored:
                continue
            if name in outputs:
                inputs[name] = outputs[name]
            elif name in state:
                inputs[name] = state[name]
            elif name in optional:
                inactive.add(name)
            elif name in external:
                inputs[name] = name
            elif name in writes and (name.startswith('efc_') or name == 'act_dot'):
                initialize[name] = inputs[name] = f'{prefix}_init_{name}'
            elif late_velocity and step.name == 'constraint_assemble' and name in ('cvel', 'cdof_dot'):
                inactive.add(name)
            else:
                raise ValueError(f'{prefix}.{step.name}: missing producer for {name}')

        roots = frozenset().union(*(dependencies.get(name, ()) for name in inputs))
        versions = {name: f'{prefix}_{len(calls)}_{name}' for name in writes}
        calls.append(Call(step, inputs, versions, roots, frozenset(inactive)))
        outputs.update(versions)
        dependencies.update(dict.fromkeys(writes, roots))
    invalidate = frozenset(name for name in outputs if dependencies[name])
    return Stage(index, fraction, state, initialize, invalidate, tuple(calls), outputs)


def build(model: Model) -> Refresh:
    """Describe F0 (already evaluated at integration entry) and three trial forwards.

    Bind state names to each sample, bare inputs to the step snapshot and
    initialize RMW ports locally, never from the preceding forward. Inactive
    reads are conditional declaration ports without a physical dependency.
    Calls include the smooth-path zero, which has no state invalidation.
    Disabled actuation passes through the snapshot act_dot. Diagnostics,
    observation and commit are outside this plan.
    """
    effects = resident_rk4_effects.build(model)
    external = effects.external
    if model.na and model.opt.disableflags & DisableBit.ACTUATION:
        external = external | {'act_dot'}
    stages = tuple(_stage(model, stage, external, fraction)
                   for stage, fraction in zip(effects.stages, (0., .5, .5, 1.), strict=True))
    invariants = frozenset(name for stage in stages for call in stage.calls for name, source in call.inputs.items()
                           if name == source)
    return Refresh(invariants, stages)


def validate(model: Model, refresh: Refresh) -> None:
    """Check proposed bindings before translating them into resident stages."""
    expected = build(model)
    if refresh.invariants != expected.invariants or len(refresh.stages) != 4:
        raise ValueError('invalid RK4 invariants or stage count')
    for actual, required in zip(refresh.stages, expected.stages, strict=True):
        for call, reference in zip(actual.calls, required.calls, strict=True):
            for name, version in reference.inputs.items():
                if call.inputs.get(name) != version:
                    raise ValueError(f'f{required.index}.{reference.step.name}: expected {name} from {version}')
        if actual != required:
            raise ValueError(f'invalid refresh for f{required.index}')
