"""Opt into TGS as the sole solver and integrator of a formal step."""

from dataclasses import replace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.runtime.extension import step_physics_hooks
from neuron_sim.solver.core.iterative_step_state import _RECORD_READS
from neuron_sim.solver.tgs.tgs_integrated_solve.static import joint_groups
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_tgs",
    summary="Opt in to TGS as the sole solver and integrator of a formal step.",
    reference=(),
    kernel=(),
    static=(),
    host=("tgs", "with_tgs", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)


def _resident(model, G=1):
    from neuron_sim.solver.tgs.tgs_resident_plan import build

    return build(model, G, load_steps=model.stat['tgs.load_steps'],
                 **dict(model.stat['tgs.options']), **dict(model.stat['tgs.response']), free=True)


def _unsupported(*args, **kwargs):
    raise NotImplementedError('TGS load_steps apply xfrc_applied at resident substeps and run on device '
                              '"trainium" only; drop load_steps on devices "cpu" and "simulator"')


def tgs(*, load_steps=(), **options):
    """Apply xfrc_applied at selected zero-based resident substeps instead of through the free velocity.

    The sweeps start from the free velocity of the frame without the xfrc_applied part of qacc_smooth, and
    each selected substep adds the wrench over its duration, so xfrc_applied is counted once. load_steps run
    in the resident plan, so they run on device ``"trainium"`` only; the host and simulator forms raise
    NotImplementedError.
    """
    extension = step_physics_hooks.tgs(**options)
    indices = tuple(load_steps)
    if not indices:
        return extension
    count = options.get('substeps', 1)
    if any(type(index) is not int or not 0 <= index < count for index in indices) or len(set(indices)) != len(indices):
        raise ValueError('invalid TGS load steps')
    config = (*extension.static_config, ('tgs.load_steps', indices))
    return replace(extension, static_config=config,
                   implementation=plan.Implementation(extension.binding, _unsupported, _unsupported, _resident))


def with_tgs(model, **options):
    """Configure a new model for launcher.run_plan, leaving the source untouched."""
    configured = step_extension.with_extensions(model, tgs(**options))
    joint_groups(configured)
    plan.build_plan(configured)
    return configured


def enable(sim, **options):
    """Enable the configured joint solve and integration on an existing Sim."""
    joint_groups(sim._model)
    step_extension.enable(sim, tgs(**options))


_VARIANTS = 'tgs.variants'
_SEGMENT = 'step_tgs'


def _variant(extension, hooks=(), state=(), reads=()):
    """Return the TGS solve-and-integrate extension that runs the reference solve with selected hooks.

    hooks is ``((keyword, operator name, function), ...)``: each function is passed to
    ``tgs_integrated_solve.reference.solve`` under its keyword (``contact``, ``tangential``, ``seed``,
    ``record``); the ``inserts`` entries are passed together, in order, and a ``frictionloss`` entry
    passes its value.
    state holds further ``FieldSpec`` fields the hooks read and write; they become ports of the
    segment ``step_tgs`` and are carried from frame to frame. reads names further simulation fields
    the hooks read. With no hooks it is the plain solve in its host form. It also reads the fields that
    carry per-environment body records (``cinert``, ``xpos``), so the solve follows them, and (through the
    tgs_integrated_solve binding) ``qacc_smooth``: the sweeps start from the free velocity, the entry velocity
    plus timestep * qacc_smooth. It is a host stage on every device; on ``"trainium"`` it runs between the resident
    launches (``plan.Implementation.host_trainium``), and the hooks launch their kernels on the core.
    """
    source = extension.binding
    names = tuple(spec.name for spec in state)
    extra = tuple(name for name in dict.fromkeys((*reads, *_RECORD_READS))
                  if name not in source.reads and name not in names)
    binding = Binding(_SEGMENT, (*source.reads, *extra, *names), (*source.writes, *names))
    return plan.StepExtension(binding, extension.phase, state=tuple(state),
                              static_config=(*extension.static_config, (_VARIANTS, tuple(hooks))),
                              implementation=plan.Implementation(binding, _run, _build, _build, host=True,
                                                                 host_trainium=True))


def _run(model, data):
    from neuron_sim.runtime.layout_constraint import make_constraint_layout
    from neuron_sim.solver.tgs.tgs_integrated_solve import reference

    rows = make_constraint_layout(model)
    data = data.replace(**{name: np.broadcast_to(getattr(rows, name), getattr(data, name).shape).copy()
                           for name in ('efc_type', 'efc_id')})
    hooks = {}
    for keyword, _, function in model.stat[_VARIANTS]:
        hooks[keyword] = (*hooks.get(keyword, ()), function) if keyword == 'inserts' else function
    # the smooth forces of the frame enter as the free velocity the sweeps start from
    free = data.dtype.type(model.opt.timestep) * data.qacc_smooth
    return reference.run(model, data, **dict(model.stat['tgs.options']), **dict(model.stat['tgs.response']),
                         free=free, **hooks)


def _build(model, *args, **kwargs):
    names = ', '.join(dict.fromkeys(name for _, name, _ in model.stat[_VARIANTS]))
    raise NotImplementedError(f'{names}: runs in the reference TGS solve, a host stage of the step on every device; '
                              'the tgs_integrated_solve kernel and resident plan have no such variant')
