"""Static force routing for the forward prefix ending at acceleration."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.plan import build_plan
from neuron_sim.rigid.core.acceleration import static as acceleration
from neuron_sim.actuation.core.actuation import static as actuation
from neuron_sim.rigid.core.passive import static as passive
from neuron_sim.rigid.core.rne import static as rne
from neuron_sim.rigid.tendons.tendon_bias import static as tendon_bias
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import DisableBit, EnableBit, Model

OPERATOR = Operator(
    name="smooth_force_sources",
    summary="Generalized force inputs summed into qfrc_smooth, with their producers, signs and enable state.",
    reference=(),
    kernel=(),
    static=(),
    host=("ForceSource", "SmoothForcePlan", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class ForceSource:
    """One acceleration input, in accumulation order, even when zeroed upstream.

    Producers are ordered writers; 'input' denotes caller data. An absent
    actuation segment has no writer. Enabled means the path is open, not
    that its coefficients or current force are nonzero.
    """

    field: str
    producers: tuple[str, ...]
    sign: int
    enabled: bool
    projection_reads: tuple[str, ...] = ()
    consumer: str = acceleration.BINDING.segment
    target: str = "qfrc_smooth"


@dataclass(frozen=True)
class SmoothForcePlan:
    """Only sources enter qfrc_smooth; components feed their respective totals.

    Gravity is only one part of rne's bias, never a separate smooth input.
    Gravcomp DOFs are disjoint destinations of passive's qfrc_gravcomp.
    Projection pairs are (body, dof) for both force and torque at xipos.
    """

    sources: tuple[ForceSource, ...]
    bias_gravity: bool
    passive_components: tuple[str, ...]
    passive_gravcomp_dofs: tuple[int, ...]
    actuator_gravcomp_dofs: tuple[int, ...]
    actuator_ids: tuple[int, ...]
    projection_pairs: tuple[tuple[int, int], ...]


def _build(model):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("acceleration: enableflags SLEEP")
    steps = build_plan(model, through="acceleration").steps
    bindings = {module.BINDING.segment: module.BINDING for module in (passive, rne, tendon_bias, actuation)}
    writers = [bindings[step.name] for step in steps if step.kind == "segment" and step.name in bindings]

    def producers(field):
        return tuple(binding.segment for binding in writers if field in binding.writes)

    flags = model.opt.disableflags
    spring = bool(model.nv and not flags & DisableBit.SPRING)
    damper = bool(model.nv and not flags & DisableBit.DAMPER)
    passive_on = spring or damper
    gravity = bool(model.nv and not flags & DisableBit.GRAVITY and any(model.opt.gravity))
    drive = bool(model.nv and model.nactuator and producers("qfrc_actuator") and not flags & DisableBit.ACTUATION)
    actuator_ids = tuple(np.flatnonzero(~actuation.tables(model)["disabled"]).tolist()) if drive else ()

    mask = body_dof_mask(model)
    bodies, dofs = mask.nonzero()
    pairs = tuple(zip(bodies.tolist(), dofs.tolist(), strict=True))
    passive_dofs = actuator_dofs = ()
    if passive_on and model.ngravcomp and gravity:
        compensated = mask[model.body_gravcomp != 0].any(axis=0)
        routed = model.jnt_actgravcomp[model.dof_jntid].astype(bool)
        passive_dofs = tuple(np.flatnonzero(compensated & ~routed).tolist())
        if drive:
            actuator_dofs = tuple(np.flatnonzero(compensated & routed).tolist())
    fluid = passive_on and (model.opt.density > 0 or model.opt.viscosity > 0) and np.any(model.body_mass >= 1e-15)
    components = tuple(name for name, enabled in (
        ("qfrc_spring", spring), ("qfrc_damper", damper), ("qfrc_gravcomp", passive_dofs), ("qfrc_fluid", fluid),
    ) if enabled)
    sources = (
        ForceSource("qfrc_passive", producers("qfrc_passive"), 1, passive_on),
        ForceSource("qfrc_bias", producers("qfrc_bias"), -1, bool(model.nv)),
        ForceSource("qfrc_applied", ("input",), 1, bool(model.nv)),
        ForceSource("qfrc_actuator", producers("qfrc_actuator"), 1, drive),
        ForceSource("xfrc_applied", ("input",), 1, bool(pairs), ("xipos", "subtree_com", "cdof")),
    )
    fields = tuple(source.field for source in sources)
    reads = tuple(name for name in acceleration.BINDING.reads if name.startswith(("qfrc_", "xfrc_")))
    components_only = set(passive.BINDING.writes) - {"qfrc_passive"}
    if fields != reads or len(set(fields)) != len(fields) or components_only.intersection(fields):
        raise ValueError("smooth force sources must match acceleration reads exactly once, without passive components")
    return SmoothForcePlan(sources, gravity, components, passive_dofs, actuator_dofs, actuator_ids, pairs)


def build(model: Model) -> SmoothForcePlan:
    """Describe the model's smooth force channels without inspecting Data."""
    return model.cache((__name__, "sources"), lambda: _build(model))
