"""Read-only external ports for one RK4 step, including the initial forward."""

from dataclasses import dataclass

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan
from neuron_sim.rigid.integrators.integrate_rk4.static import BINDING, stage_model
from neuron_sim.types import DisableBit, IntegratorType, Model

OPERATOR = Operator(
    name="rk4_external_inputs",
    summary="Bind the protected external inputs to their consumers in each of the four RK4 stages.",
    reference=(),
    kernel=(),
    static=(),
    host=("ExternalInput", "Consumer", "Stage", "ExternalInputs", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class ExternalInput:
    """A protected public field, refreshed only at outer step boundaries."""

    field: str
    updates: tuple[str, ...]


@dataclass(frozen=True)
class Consumer:
    """Ordered (port, source) pairs for external reads and their stage dependencies."""

    segment: str
    inputs: tuple[tuple[str, str], ...]
    outputs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Stage:
    index: int
    fraction: float
    consumers: tuple[Consumer, ...]


@dataclass(frozen=True)
class ExternalInputs:
    protected: tuple[ExternalInput, ...]
    stages: tuple[Stage, ...]


def _protected(model):
    writable = ('write', 'reset')
    keyed = (*writable, 'reset(keyframe)')
    for name, width, updates in (
        ('ctrl', model.nu, keyed), ('qfrc_applied', model.nv, writable),
        ('xfrc_applied', model.nbody, writable), ('mocap_pos', model.nmocap, keyed),
        ('mocap_quat', model.nmocap, keyed), ('eq_active', model.neq, ('reset',)),
    ):
        if width:
            yield ExternalInput(name, updates)


def _ports(model, step):
    if step.kind == 'copy':
        target, source = step.name.split(' <- ')
        return (source,), (target,)
    if step.kind == 'zero':
        return (), (step.name,)
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    module = ops.locate(step.name, 'kernel')
    leaf = module.build(model, G=1)
    if isinstance(leaf, _conv.LocalPlan):
        return module.BINDING.reads, module.BINDING.writes
    return _rk4_plan._inputs(leaf), _rk4_plan._outputs(leaf)


def _forward(model, protected):
    geometry = {'xipos', 'subtree_com', 'cdof'} if model.nv else set()
    required = {'acceleration': geometry.union(protected.intersection(('qfrc_applied', 'xfrc_applied')))}
    if model.nmocap:
        required['kinematics'] = {'mocap_pos', 'mocap_quat'}
    if model.nu and not model.opt.disableflags & DisableBit.ACTUATION:
        required['actuation'] = {'ctrl'}
    if model.neq and not model.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY):
        required['constraint_assemble'] = {'eq_active'}

    produced = {'qpos', 'qvel', 'act', 'time'}
    consumers = []
    for step in plan.forward_steps(plan.build_plan(model)):
        reads, writes = _ports(model, step)
        overwritten = protected.intersection(writes)
        if overwritten:
            raise ValueError(f'{step.name} overwrites protected inputs: {sorted(overwritten)}')
        missing = required.pop(step.name, set()).difference(reads)
        if missing:
            raise ValueError(f'{step.name} missing inputs: {sorted(missing)}')
        if step.name == 'acceleration' and not geometry <= produced:
            raise ValueError('acceleration requires current-stage Cartesian projection geometry')
        if protected.intersection(reads):
            inputs = tuple(name for name in reads if name in protected or name in produced)
            consumers.append((step.name, inputs, writes))
        produced.update(writes)
    if required:
        raise ValueError(f'missing RK4 consumers: {sorted(required)}')
    return consumers


def build(model: Model) -> ExternalInputs:
    """Describe G=1 bindings without executing kernels or retaining batch values.

    Bare sources are immutable root inputs for this step. Stage-local names
    distinguish even the two equal-time evaluations. Only ports related to
    external inputs and current-stage values are included, not a full plan.
    """
    if model.opt.integrator != IntegratorType.RK4:
        raise ValueError('external stage bindings require RK4')
    protected = tuple(_protected(model))
    roots = frozenset(item.field for item in protected)
    if roots.intersection(BINDING.writes):
        raise ValueError('RK4 commit overwrites protected inputs')
    initial = _forward(model, roots)
    dynamics = stage_model(model)
    later = initial if dynamics is model else _forward(dynamics, roots)
    stages = []
    for index, fraction in enumerate((0., .5, .5, 1.)):
        consumers = []
        for segment, reads, writes in initial if index == 0 else later:
            inputs = tuple((name, name if name in roots else f'stage{index}_{name}') for name in reads)
            outputs = tuple((name, f'stage{index}_{name}') for name in writes)
            consumers.append(Consumer(segment, inputs, outputs))
        stages.append(Stage(index, fraction, tuple(consumers)))
    return ExternalInputs(protected, tuple(stages))
