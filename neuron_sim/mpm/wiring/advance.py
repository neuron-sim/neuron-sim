"""The MPM advance with selectable sub-stages, on the host.

:func:`run` makes the calls of ``mpm_step_entry``'s reference advance in the same order, with the same
arguments, and at each sub-stage calls the operators that ``ns.mpm.Options`` selected:

1. exchange: history copied, scratch cleared
2. deposit: particle-to-grid mass and momentum, trilinear stencil; ``Options(transfer=...)`` may
   replace the grid mass and momentum, or the stencil with them, and set the gather (``Step.gather``)
3. stress: ``Options(stress=...)`` in place of ``mpm_stress_scatter``
4. ``Options(force_terms=...)``, in the order given, add to the grid force
5. grid solve: ``mpm_grid_update``; ``Options(grid_solve=...)`` adds one velocity field per material
   phase (``Step.phases``)
6. boundary: ``mpm_grid_boundary`` on the model's planes, on each phase field when there are phases
7. ``Options(velocity_terms=...)``, in the order given, change the grid velocity
8. gather: ``mpm_grid_to_particle`` (each particle from its own phase field), or ``Step.gather``
9. ``Options(particle_terms=...)``, in the order given, change the gathered particle velocity
10. advect: ``mpm_particle_advection`` of ``Step.moving``, or the positions a transfer advected
11. gradient: ``Options(gradient=...)`` in place of ``mpm_deformation_update`` (per phase field when
    there are phases)
12. the functions the selected operators left in ``Step.finish``, with the J kept at the end of the step

With nothing selected it gives the arrays of ``mpm_step_entry``'s reference. Each selected operator
is called through its glue in ``neuron_sim.mpm.wiring.<operator>``, with a :class:`Step`.

On a device (``'simulator'``, or ``'trainium'``, where the advance runs on the host between the resident segments
on the frame read from the resident batch) the sub-stages launch their
operators' kernels (``neuron_sim.mpm.wiring._ports``): the stress of ``mpm_stress_scatter`` (its kernel entry, on
the batch's exchange layout), ``mpm_grid_update``, ``mpm_grid_boundary``, ``mpm_grid_to_particle``,
``mpm_particle_advection`` and ``mpm_deformation_update``, per phase field when there are phases. The trilinear
stencil and deposit of sub-stage 2 run on the host on every device: ``mpm_particle_grid`` has no kernel of its own
(the default step fuses it into ``mpm_step_entry``).

A transfer that advances the whole step in one call (``Insert.whole``: a force-free transfer with
its own stencil) replaces sub-stages 2 to 11: its glue receives the exchanged frame and returns
the frame at the end of the step. A transfer with its own deposit (``Insert.deposit``) replaces the
trilinear deposit of sub-stage 2: its glue writes the stencil, the grid mass and momentum and sets
``Step.active`` (the particles with a stencil); the other sub-stages run on that stencil. The
model's ``mpm_nneighbor`` must be the stencil width of the transfer (``Insert.neighbors``; eight for
trilinear PIC, any width when ``None``).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_batch_state import reference as mpm_batch_state
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.core.mpm_fiber_step_entry.reference import _deposit
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_grid_update.static import mass_floor
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter
from neuron_sim.mpm.wiring import _ports

__all__ = ['Insert', 'Phases', 'Plan', 'Step', 'environment_table', 'run']


@dataclass(frozen=True)
class Insert:
    """One selected operator: its name, its glue function and the constants given with ``ops.Use``.

    ``whole`` marks a transfer that advances the whole step; ``neighbors`` is the stencil width a
    transfer needs (``None``: the model's); ``deposit`` marks a transfer that builds its own stencil
    and deposit in place of the trilinear one.
    """

    name: str
    call: Callable
    constants: Mapping = field(default_factory=lambda: MappingProxyType({}))
    whole: bool = False
    neighbors: int | None = 8
    deposit: bool = False


@dataclass(frozen=True)
class Plan:
    """The operators selected for each sub-stage; ``None`` and ``()`` keep the default operators."""

    stress: Insert | None = None
    force_terms: tuple = ()
    velocity_terms: tuple = ()
    particle_terms: tuple = ()
    gradient: Insert | None = None
    transfer: Insert | None = None
    grid_solve: Insert | None = None

    @property
    def inserts(self):
        single = tuple(item for item in (self.transfer, self.stress, self.grid_solve, self.gradient)
                       if item is not None)
        return single + self.force_terms + self.velocity_terms + self.particle_terms

    @property
    def operators(self):
        """Names of the selected operators, in the order they run."""
        order = (self.transfer, self.stress, *self.force_terms, self.grid_solve, *self.velocity_terms,
                 *self.particle_terms, self.gradient)
        return tuple(item.name for item in order if item is not None)


@dataclass(frozen=True)
class Phases:
    """One grid velocity field per material phase, set by a two-field grid solve.

    material  phase of each particle, (nenv, nparticle)
    mass      grid mass of each phase, (nenv, nnode, phase)
    velocity  grid velocity of each phase after the solve, (nenv, nnode, phase, 3)
    """

    material: np.ndarray
    mass: np.ndarray
    velocity: np.ndarray


class Step:
    """One advance between its sub-stages, as the selected operators see it.

    model, dt, gravity   the model, its timestep and gravity in the frame precision
    device               the Sim's device code: ``'reference'`` (cpu), ``'sim'`` or ``'trn'``; on ``'sim'`` and
                         ``'trn'`` the sub-stages and the selected operators launch their kernels, on
                         ``'reference'`` they run their NumPy references
    nnode                grid nodes per environment
    frame                the exchanged batch: inputs, history at the start of the step, scratch so far
    active               particles that have a grid stencil this step, (nenv, nparticle)
    force                grid force passed to the grid solve (stress and force terms), (nenv, nnode, 3)
    velocity             grid velocity after the boundary and the velocity terms, (nenv, nnode, 3)
    recovered            particle velocity gathered from the grid, (nenv, nparticle, 3)
    volume_ratio         J kept at the end of the step by a stress model that advances it, else None
    finish               functions ``f(step, volume_ratio)`` called after the gradient stage, in order, with
                         the J kept at the end of the step; they write frame fields with :meth:`set`
    phases               :class:`Phases` of a two-field grid solve, else None
    gather               ``f(step) -> velocity`` set by a transfer in place of ``mpm_grid_to_particle``, else None
    moving               particles the gather and the advection update (``active`` unless a transfer says)
    position             positions advected by a transfer with its own velocity, else None
    """

    def __init__(self, model, layout, frame, active, dt, gravity, device='reference'):
        self.model, self.layout, self.frame, self.active, self.device = model, layout, frame, active, device
        self.dt, self.gravity, self.nnode = dt, gravity, layout.nnode
        self.force = self.velocity = self.recovered = self.volume_ratio = None
        self.phases = self.gather = self.position = None
        self.moving = active
        self.finish = []
        self._start = {}

    @property
    def time(self):
        """Simulation time at the start of this step, per environment.

        The advance runs after the step has advanced ``time``, so this is ``time - dt``; it needs the
        port ``time`` (glue ``READS``).
        """
        return self.frame.time - self.dt

    def set(self, **fields):
        """Replace frame fields (scratch or history) with the given arrays."""
        self._keep(fields)
        self.frame = self.frame.replace(**fields)

    def add(self, **fields):
        """Add the given arrays to frame fields."""
        self._keep(fields)
        self.frame = self.frame.replace(**{name: getattr(self.frame, name) + value for name, value in fields.items()})

    def start(self, name):
        """The frame field ``name`` as it was before this step's operators replaced it."""
        return self._start.get(name, getattr(self.frame, name))

    def _keep(self, fields):
        for name in fields:
            self._start.setdefault(name, getattr(self.frame, name))


def environment_table(value, nenv, dtype, ndim):
    """Return ``value`` as a contiguous ``(nenv, ...)`` array of ``ndim`` axes and the given dtype.

    A table with one axis fewer is shared by every environment and repeated along a new first axis.
    """
    value = np.asarray(value, dtype=dtype)
    if value.ndim == ndim - 1:
        value = np.broadcast_to(value, (nenv, *value.shape))
    if value.ndim != ndim or len(value) != nenv:
        raise ValueError(f'expected a table of {ndim} axes with {nenv} environments, or one shared table')
    return np.ascontiguousarray(value)


def _phase_boundary(step, frame):
    """Velocity, node impulse and plane reaction of the boundary applied to each phase field.

    The phase fields of ``step.phases`` are replaced by their bounded velocities; the returned velocity is
    their mass-weighted mean, the impulse and reaction their sums.
    """
    phases = step.phases
    bounded = np.empty_like(phases.velocity)
    impulse = np.zeros_like(frame.impulse)
    reaction = np.zeros_like(frame.reaction)
    for phase in range(phases.mass.shape[-1]):
        mass = np.ascontiguousarray(phases.mass[..., phase])
        _, bounded[..., phase, :], part, plane = _boundary(step, frame, mass, mass[..., None] * phases.velocity[
            ..., phase, :])
        impulse += part
        reaction += plane
    step.phases = Phases(phases.material, phases.mass, bounded)
    return _phase_mean(step.phases), impulse, reaction


def _phase_mean(phases):
    """Mass-weighted mean of the phase velocities at each node; zero on empty nodes."""
    total = phases.mass.sum(axis=-1)
    momentum = (phases.mass[..., None] * phases.velocity).sum(axis=-2)
    velocity = np.zeros_like(momentum)
    occupied = total > 0
    velocity[occupied] = momentum[occupied] / total[occupied, None]
    return velocity


def _phase_gather(step, frame):
    """Each active particle's velocity gathered from its own phase field."""
    phases = step.phases
    recovered = np.zeros_like(frame.particle_velocity)
    for phase in range(phases.mass.shape[-1]):
        mask = step.active & (phases.material == phase)
        recovered += _gather(step, frame, np.ascontiguousarray(phases.velocity[..., phase, :]), mask)
    return recovered


def _phase_gradient(step, frame, dt):
    """``mpm_deformation_update`` of each particle on its own phase field."""
    phases = step.phases
    merged = None
    for phase in range(phases.mass.shape[-1]):
        mask = step.active & (phases.material == phase)
        result = _gradient(step, frame, np.ascontiguousarray(phases.velocity[..., phase, :]), dt, mask)
        if merged is None:
            merged = [np.array(value) for value in result]
            continue
        for target, value in zip(merged, result, strict=True):
            target[mask] = value[mask]
    return tuple(merged)


def _stress(step, frame, active):
    """``mpm_stress_scatter`` on the step's device: ``(piola, tau, slot_force, grid_force, material_valid)``."""
    inputs = (frame.deformation_gradient, frame.reference_volume, frame.lame_lambda, frame.shear_modulus,
              frame.node_index, frame.weight_gradient, active, frame.neighbor_valid)
    if step.device == 'reference':
        return mpm_stress_scatter(*inputs, step.nnode)
    from neuron_sim import ops
    from neuron_sim.mpm.core.mpm_layout import Layout

    # the kernel entry takes the batch's exchange layout in place of the node count
    layout = step.layout
    return ops.run('mpm_stress_scatter', Layout(layout.nenv, layout.nparticle, layout.grid_shape, layout.nneighbor,
                                                frame.deformation_gradient.dtype), *inputs, device=step.device)


def _boundary(step, frame, mass, momentum):
    """``mpm_grid_boundary`` of the model's planes on the step's device: ``(momentum, velocity, impulse, reaction)``."""
    inputs = (frame.grid_position, mass, momentum, frame.point, frame.normal, frame.wall_velocity, frame.distance,
              frame.friction, frame.enabled)
    if step.device == 'reference':
        return mpm_grid_boundary(*inputs)
    return _ports.call('mpm_grid_boundary', step.device, len(mass), {'nnode': step.nnode, 'nplane': step.layout.nplane},
                       *inputs, momentum=momentum, velocity=momentum, impulse=frame.impulse, reaction=frame.reaction)


def _gather(step, frame, velocity, active):
    """``mpm_grid_to_particle`` on the step's device: the particle velocity sampled from the grid ``velocity``."""
    inputs = (velocity, frame.node_index, frame.weight, active, frame.neighbor_valid)
    if step.device == 'reference':
        return mpm_grid_to_particle(*inputs)
    return _ports.stage(step, 'mpm_grid_to_particle', inputs, particle_velocity=frame.particle_velocity).particle_velocity


def _gradient(step, frame, velocity, dt, active):
    """``mpm_deformation_update`` on the step's device: ``(rate, updated, ratio, valid, flipped)``."""
    inputs = (velocity, frame.node_index, frame.weight_gradient, frame.deformation_gradient, dt, active,
              frame.neighbor_valid)
    if step.device == 'reference':
        return mpm_deformation_update(*inputs)
    return tuple(_ports.stage(step, 'mpm_deformation_update', inputs, velocity_gradient=frame.velocity_gradient,
                              deformation_gradient_new=frame.deformation_gradient, volume_ratio=frame.volume_ratio,
                              valid=frame.deformation_valid, flipped=frame.flipped))


def _advect(step, frame, recovered, dt, moving):
    """``mpm_particle_advection`` on the step's device."""
    if step.device == 'reference':
        return mpm_particle_advection(frame.particle_position, recovered, dt, moving)
    return _ports.advect(step, frame.particle_position, recovered, moving)


def run(model, data, plan=Plan(), device='reference'):
    layout = state.build(model, data.nenv, data.dtype)
    if layout.materials is not None:
        raise NotImplementedError('mpm_step_entry static binding does not expose fiber ports')
    batch = mpm_batch_state.build(model, data.nenv, data.dtype)
    transfer = plan.transfer
    neighbors = 8 if transfer is None else transfer.neighbors
    if batch.nparticle and neighbors is not None and batch.nneighbor != neighbors:
        if neighbors == 8:
            raise ValueError('trilinear PIC requires eight neighbors')
        raise ValueError(f'{transfer.name} requires mpm_nneighbor = {neighbors}')
    frame = batch._exchange(data)
    if not batch.nparticle:
        return frame
    if transfer is not None and transfer.whole:
        dt = batch.dtype.type(model.opt.timestep)
        gravity = np.asarray(model.opt.gravity, dtype=batch.dtype)
        return transfer.call(Step(model, batch, frame, frame.particle_valid, dt, gravity, device), **transfer.constants)

    if transfer is not None and transfer.deposit:
        dt = batch.dtype.type(model.opt.timestep)
        gravity = np.asarray(model.opt.gravity, dtype=batch.dtype)
        step = Step(model, batch, frame, frame.particle_valid, dt, gravity, device)
        transfer.call(step, **transfer.constants)
        frame, active = step.frame, step.active
    else:
        active = _deposit(batch, frame)
        dt = batch.dtype.type(model.opt.timestep)
        gravity = np.asarray(model.opt.gravity, dtype=batch.dtype)
        step = Step(model, batch, frame, active, dt, gravity, device)
        if plan.transfer is not None:
            plan.transfer.call(step, **plan.transfer.constants)
            frame = step.frame
    if plan.stress is None:
        piola, tau, slots, force, material_valid = _stress(step, frame, active)
    else:
        piola, tau, slots, force, material_valid = plan.stress.call(step, **plan.stress.constants)
    step.set(piola=piola, tau=tau, slot_force=slots, material_valid=material_valid)
    step.force = force
    for term in plan.force_terms:
        term.call(step, **term.constants)
    force, frame = step.force, step.frame
    if device == 'reference':
        free = mpm_grid_update(frame.grid_mass, frame.grid_momentum, force + frame.external_force, gravity, dt,
                               mass_floor(model))
    else:
        free = _ports.grid_update(step, frame.grid_mass, frame.grid_momentum, force + frame.external_force, gravity,
                                  mass_floor(model))
    velocity = free.copy()
    if plan.grid_solve is not None:
        plan.grid_solve.call(step, **plan.grid_solve.constants)
        frame = step.frame
    if step.phases is not None:
        velocity = _phase_mean(step.phases)
        if batch.nplane:
            velocity, impulse, reaction = _phase_boundary(step, frame)
            frame = frame.replace(impulse=impulse, reaction=reaction)
    elif batch.nplane:
        _, velocity, impulse, reaction = _boundary(step, frame, frame.grid_mass, frame.grid_mass[..., None] * free)
        frame = frame.replace(impulse=impulse, reaction=reaction)
    step.frame, step.velocity = frame, velocity
    for term in plan.velocity_terms:
        term.call(step, **term.constants)
    force, frame, velocity = step.force, step.frame, step.velocity

    if step.gather is not None:
        recovered = step.gather(step)
        frame = step.frame
    elif step.phases is not None:
        recovered = _phase_gather(step, frame)
    else:
        recovered = _gather(step, frame, velocity, active)
    step.recovered = recovered
    for term in plan.particle_terms:
        term.call(step, **term.constants)
    frame, recovered, moving = step.frame, step.recovered, step.moving
    if step.position is not None and not plan.particle_terms:
        position = step.position
    else:
        position = _advect(step, frame, recovered, dt, moving)
    if plan.gradient is None and step.phases is not None:
        rate, updated, ratio, valid, flipped = _phase_gradient(step, frame, dt)
    elif plan.gradient is None:
        rate, updated, ratio, valid, flipped = _gradient(step, frame, velocity, dt, active)
    else:
        rate, updated, ratio, valid, flipped = plan.gradient.call(step, **plan.gradient.constants)
        frame = step.frame
    if step.volume_ratio is not None:
        ratio = step.volume_ratio
    if step.finish:
        step.frame = frame
        for call in step.finish:
            call(step, ratio)
        frame = step.frame
    return frame.replace(
        grid_force=force, free_velocity=free, grid_velocity=velocity, particle_velocity_new=recovered,
        particle_position=position,
        particle_velocity=np.where(moving[..., None], recovered, frame.particle_velocity),
        velocity_gradient=rate, deformation_gradient=updated, volume_ratio=ratio,
        volume=frame.reference_volume * ratio, deformation_valid=valid, flipped=flipped)
