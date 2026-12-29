"""Opt in to fixed-round PGS without changing the model's iteration budget."""

from dataclasses import replace

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.solver.core.iterative_step_state import _RECORD_READS
from neuron_sim.solver.pgs.pgs_solve.static import EXTENSION
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_pgs",
    summary="Opt in to fixed-round projected Gauss-Seidel without changing the model's iteration budget.",
    reference=(),
    kernel=(),
    static=(),
    host=("with_pgs", "enable", "read_state"),
    device_entry=None,
    status="chip",
    internal=False,
)


def with_pgs(model):
    """Return a model for launcher.run_plan; carry its returned Data across steps."""
    configured = step_extension.with_extensions(model, EXTENSION)
    plan.build_plan(configured)
    return configured


def enable(sim, **initial):
    """Bind the two PGS histories once, optionally from a read_state snapshot."""
    step_extension.enable(sim, EXTENSION, **initial)


def read_state(sim):
    """Return copies of the last committed history, excluding forward-only solves."""
    return step_extension.read_state(sim)


_VARIANTS = 'pgs.variants'


def _variant(hooks=(), state=(), reads=()):
    """Return the PGS solve extension that runs the reference solve with selected hooks.

    hooks is ``((keyword, operator name, function), ...)``: each function is passed to
    ``pgs_solve.reference.run`` under its keyword, the ``rows`` and ``inserts`` functions together
    in order. state holds further ``FieldSpec`` fields the hooks read and write; they become ports of
    the same segment and are carried from frame to frame. reads names further simulation fields the
    hooks read. With no hooks it is the plain solve in its host form. Like the kernel's binding it
    commits ``efc_force``, the row forces of the step (``pgs_solve.reference.run``), and reads the
    fields that carry per-environment body records (``cinert``, ``xpos``, ``xmat``), so the solve follows them.
    It is a host stage on every device; on ``"trainium"`` it runs between the resident launches on the ports copied
    off the resident batch (``plan.Implementation.host_trainium``), and the hooks launch their kernels on the core.
    """
    names = tuple(spec.name for spec in state)
    extra = tuple(name for name in dict.fromkeys((*reads, *_RECORD_READS, 'xmat'))
                  if name not in EXTENSION.binding.reads and name not in names)
    binding = Binding(EXTENSION.binding.segment, (*EXTENSION.binding.reads, *extra, *names),
                      (*EXTENSION.binding.writes, *(name for name in names if name not in EXTENSION.binding.writes)))
    return replace(EXTENSION, binding=binding, state=(*EXTENSION.state, *state),
                   static_config=(*EXTENSION.static_config, (_VARIANTS, tuple(hooks))),
                   implementation=plan.Implementation(binding, _run, _build, _build, host=True,
                                                      host_trainium=True))


def _run(model, data):
    from neuron_sim.solver.pgs.pgs_solve import reference

    hooks = {}
    for keyword, _, function in model.stat[_VARIANTS]:
        hooks[keyword] = (*hooks.get(keyword, ()), function) if keyword in ('rows', 'inserts') else function
    return reference.run(model, data, **hooks)


def _build(model, *args, **kwargs):
    names = ', '.join(name for _, name, _ in model.stat[_VARIANTS])
    raise NotImplementedError(f'{names}: runs in the reference PGS solve, a host stage of the step on every device; '
                              'the pgs_solve kernel has no such variant')
