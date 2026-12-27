"""Field permissions for the four forward evaluations of a resident RK4 step."""

from dataclasses import dataclass, fields, replace

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.rigid.integrators.integrate_rk4 import static as integrate_rk4
from neuron_sim.solver.postconstraint.rne_postconstraint import static as rne_postconstraint
from neuron_sim.rigid.core.subtree_vel import static as subtree_vel
from neuron_sim.types import Binding, IntegratorType, Model

OPERATOR = Operator(
    name="resident_rk4_effects",
    summary="Describe the field permissions of the four forward evaluations of a resident RK4 step.",
    reference=(),
    kernel=(),
    static=(),
    host=("Names", "Stage", "Effects", "build", "validate"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)

Names = frozenset[str]
_DIAGNOSTICS = frozenset(('flags', 'overflow_count', 'solver_niter'))
_OBSERVATIONS = frozenset(('sensordata', *rne_postconstraint.BINDING.writes, *subtree_vel.BINDING.writes))


@dataclass(frozen=True)
class Stage:
    """Declared forward ports, not pruned DMA ports or RK state construction.

    inputs are reads before a local definition. required is the backward slice
    of writes feeding the rates. publish grants sensor publication only; other
    results stay local until the whole step succeeds.
    """

    index: int
    steps: tuple[plan.Step, ...]
    bindings: tuple[Binding, ...]
    reads: Names
    writes: Names
    inputs: Names
    required: Names
    diagnostics: Names
    observations: Names
    publish: Names
    forbidden: Names


@dataclass(frozen=True)
class Effects:
    """Disjoint exit sources: retained F0, retained F3, and integration commit.

    Unlisted fields pass through unchanged. External state is never writable
    by forward, including the warm start that only integration may update.
    """

    stages: tuple[Stage, ...]
    external: Names
    initial: Names
    last: Names
    commit: Names


def _segment_binding(name):
    """The segment's BINDING from its static role, so describing a plan never imports NKI code.

    The kernel role is consulted only for a segment without a static role (a provided one).
    """
    try:
        return ops.locate(name, 'static').BINDING
    except (ops.MissingOperator, AttributeError):
        return ops.locate(name, 'kernel').BINDING


def _binding(step):
    if step.kind == 'segment':
        binding = _segment_binding(step.name)
        if binding.segment != step.name:
            raise ValueError(f'{step.name}: mismatched segment declaration')
        return binding
    if step.kind == 'copy':
        target, source = step.name.split(' <- ')
        return Binding(step.name, (source,), (target,))
    if step.kind == 'zero':
        return Binding(step.name, (), (step.name,))
    raise plan.UnsupportedPlanError(f'unsupported RK4 forward step: {step}')


def _stage(model, index, names, state):
    steps = tuple(plan.forward_steps(plan.build_plan(model)))
    bindings = tuple(map(_binding, steps))
    reads, writes, inputs = set(), set(), set()
    for binding in bindings:
        inputs.update(set(binding.reads) - writes)
        reads.update(binding.reads)
        writes.update(binding.writes)
    invalid = ((reads | writes) - names) | (writes & state)
    if index:
        invalid.update(writes & _OBSERVATIONS)
    if invalid:
        raise ValueError(f'F{index}: illegal forward ports {sorted(invalid)}')

    needed = {'qacc'}
    if model.na:
        needed.add('act_dot')
    if not needed <= writes:
        raise ValueError(f'F{index}: missing rate producers {sorted(needed - writes)}')
    required = set()
    for binding in reversed(bindings):
        live = needed.intersection(binding.writes)
        if live:
            required.update(live)
            needed.difference_update(live)
            needed.update(set(binding.reads) - _DIAGNOSTICS)

    writes = frozenset(writes)
    publish = writes & {'sensordata'}
    return Stage(index, steps, bindings, frozenset(reads), writes, frozenset(inputs), frozenset(required),
                 writes & _DIAGNOSTICS, writes & _OBSERVATIONS, publish, names - publish)


def build(model: Model) -> Effects:
    """Describe one RK4 step without running kernels or modifying model options."""
    if model.opt.integrator != IntegratorType.RK4:
        raise ValueError('RK4 integrator required')
    table = layout.table(model)
    extra = frozenset(spec.name for item in plan.declarations(model)
                      for spec in getattr(item, 'state', ()))
    names = frozenset(table) | extra
    state = frozenset(name for name, spec in table.items() if spec.stage == 'state') | extra
    first = _stage(model, 0, names, state)
    middle = _stage(integrate_rk4.stage_model(model), 1, names, state)
    stages = (first, middle, replace(middle, index=2), replace(middle, index=3))
    commit = frozenset(integrate_rk4.BINDING.writes)
    initial = first.writes - middle.writes - commit
    _, projection = integrate_rk4.advance_tables(model)
    if projection is not None:
        initial |= {'actuator_length'}
    last = middle.writes - commit - initial
    return Effects(stages, state - {'qpos', 'qvel', 'act', 'time'}, initial, last, commit)


def validate(model: Model, effects: Effects) -> None:
    """Reject a proposed permission table that differs from the formal plan."""
    expected = build(model)
    if len(effects.stages) != len(expected.stages):
        raise ValueError('RK4 requires four forward stages')
    for actual, reference in zip(effects.stages, expected.stages, strict=True):
        for field in fields(Stage):
            got, want = getattr(actual, field.name), getattr(reference, field.name)
            if got != want:
                diff = sorted(got ^ want) if isinstance(want, frozenset) else field.name
                raise ValueError(f'F{reference.index}: invalid {field.name}: {diff}')
    for name in ('external', 'initial', 'last', 'commit'):
        if getattr(effects, name) != getattr(expected, name):
            raise ValueError(f'invalid RK4 {name} fields')
