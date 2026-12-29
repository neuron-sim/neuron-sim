"""Opt-in, single-commit Newton and NoSlip schedule for a non-island model.

Both device roles of this unit resolve to this stateless adapter. Only the selected
entry point imports its backend; activation and kernel caches stay model-local.
"""

from dataclasses import replace
from numbers import Integral

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, plan, step_extension
from neuron_sim.solver.core.iterative_step_state import _RECORD_READS
from neuron_sim.solver.newton.solve_newton.static import BINDING as SOLVE
from neuron_sim.solver.noslip.noslip_step.static import BINDING as CORRECT
from neuron_sim.types import Binding, DisableBit, SolverType

OPERATOR = Operator(
    name="step_noslip",
    summary="Opt-in Newton and NoSlip solve schedule for a model with islands disabled.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "EXTENSION", "with_noslip", "enable", "run", "build", "build_resident"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

BINDING = Binding('step_noslip', SOLVE.reads + tuple(
    name for name in CORRECT.reads if name not in SOLVE.reads + SOLVE.writes
), SOLVE.writes)
EXTENSION = plan.StepExtension(BINDING, 'solve')


def _validate(model):
    if model.opt.solver != SolverType.NEWTON or not model.opt.disableflags & DisableBit.ISLAND:
        raise NotImplementedError('NoSlip requires Newton with islands disabled')
    count = model.opt.noslip_iterations
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError('noslip_iterations must be a nonnegative integer')


def _configure(model, iterations):
    """The model with its NoSlip iteration count set and checked; no extension declared."""
    configured = replace(model, opt=replace(model.opt, noslip_iterations=iterations))
    _validate(configured)
    return configured


def with_noslip(model, iterations=1):
    """Configure a loaded model; zero keeps the ordinary solver path."""
    if EXTENSION in plan.declarations(model):
        raise ValueError('NoSlip already enabled')
    configured = _configure(model, iterations)
    if iterations:
        configured = step_extension.with_extensions(configured, EXTENSION)
    plan.build_plan(configured)
    return configured


def enable(sim, iterations=1):
    """Enable before the first extended Sim.forward or Sim.step."""
    if plan.declarations(sim._model):
        raise ValueError('Sim extensions already enabled')
    model = with_noslip(sim._model, iterations)
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
    sim._model, sim._data = model, step_extension.bind_batch(model, sim._data)


def run(model, data):
    from neuron_sim.solver.newton.solve_newton import reference as solve_newton
    from neuron_sim.solver.noslip.noslip_step import reference as noslip_step

    _validate(model)
    solved = solve_newton.run(model, data)
    return noslip_step.run(model, solved) if model.opt.noslip_iterations else solved


_VARIANTS = 'noslip.variants'


def _variant(hooks, state=(), reads=(), writes=()):
    """Return the Newton and NoSlip extension that runs the reference schedule with selected hooks.

    hooks is ``((keyword, operator name, function), ...)``: the ``correction`` function replaces the
    NoSlip pass (noslip_step) and the ``insert`` functions run after it, in order. Each takes
    ``(model, data)`` after the Newton solve and returns the fields it changes. state holds further
    ``FieldSpec`` fields the hooks read and write; they become ports of the same segment and are
    carried from frame to frame. reads names further fields the hooks read and writes further
    fields they change that no other declared extension commits; names already in state are skipped.
    The extension also reads the fields that carry per-environment body records (``cinert``, ``xpos``,
    ``xmat``), so the body-space correction follows them. It is a host stage on every device; on ``"trainium"`` it
    runs between the resident launches (``plan.Implementation.host_trainium``), and the hooks launch their kernels
    on the core.
    """
    names = tuple(spec.name for spec in state)
    extra = tuple(name for name in dict.fromkeys((*reads, *_RECORD_READS, 'xmat'))
                  if name not in BINDING.reads and name not in names)
    changed = tuple(name for name in dict.fromkeys(writes) if name not in BINDING.writes and name not in names)
    binding = Binding(BINDING.segment, (*BINDING.reads, *extra, *names), (*BINDING.writes, *changed, *names))
    return plan.StepExtension(binding, 'solve', state=tuple(state), static_config=((_VARIANTS, tuple(hooks)),),
                              implementation=plan.Implementation(binding, _run, _build, _build, host=True,
                                                                 host_trainium=True))


def _run(model, data):
    from neuron_sim.solver.newton.solve_newton import reference as solve_newton
    from neuron_sim.solver.noslip.noslip_step import reference as noslip_step

    _validate(model)
    hooks = model.stat[_VARIANTS]
    result = solve_newton.run(model, data)
    corrections = [function for keyword, _, function in hooks if keyword == 'correction']
    if model.opt.noslip_iterations:
        result = (result.replace(**corrections[0](model, result)) if corrections
                  else noslip_step.run(model, result))
    for keyword, _, function in hooks:
        if keyword == 'insert':
            result = result.replace(**function(model, result))
    return result


def _build(model, *args, **kwargs):
    names = ', '.join(name for _, name, _ in model.stat[_VARIANTS])
    raise NotImplementedError(f'{names}: runs in the reference NoSlip schedule, a host stage of the step on '
                              'every device; the noslip kernels have no such variant')


def build(m, G=1):
    from neuron_sim.runtime import conv as _conv

    _validate(m)
    return _conv.Schedule((SOLVE.segment, CORRECT.segment) if m.opt.noslip_iterations else (SOLVE.segment,))


def build_resident(m, G=1):
    from neuron_sim.solver.noslip import noslip_resident

    return noslip_resident.build(m, G, integrate=False)


_this = ops.own_module(__name__)
for role in ('reference', 'kernel'):
    if ops.provide(BINDING.segment, role, _this) is not _this:
        raise ImportError(f'conflicting step implementation: {ops.label(BINDING.segment, role)}')
