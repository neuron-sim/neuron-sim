"""The rigid side of the links whose step moves deformable nodes against the model's bodies.

The bodies are taken at the start of the step: centres of mass, orientations, the velocities of the centres
of mass (from ``cvel``, as the cloth-rigid link samples them), angular velocities, masses and principal
inertias; bodies without a degree of freedom are fixed. The operators' own free-body motion is not committed:
their body loads (world impulses and moments about the centres of mass) are projected by
coupling_generalized_load into ``qfrc_coupling``. The link step runs in the ``coupling`` phase, after the
velocity pass and before the acceleration, and is paired with the coupled acceleration
(step_physics_hooks.coupled_acceleration), which adds ``qfrc_coupling`` to the applied forces, so the rigid step
integrates the loads. The model needs no actuators; ``qfrc_actuator`` is left to the drives. The projection runs
on the host.

The links' COM-local points (attachment offsets and anchors, boundary samples) are measured from the model's
centre of mass (``body_ipos``). Under a centre-of-mass pass (any ``ns.randomize.Options``,
``ns.rigid.Options(body_override=True)``) ``xipos`` follows the per-environment record, so the bodies are then
given to the operators at the model's centre of mass on the body (``xpos + R @ body_ipos``), with the velocity of
that point, and the operators' moments are carried back to the record centre of mass before the projection: the
points stay where they were placed on the bodies. With body records (``body_mass``, ``body_ipos``,
``body_inertia``) the link step also reads the record mass and the record central inertia (body axes) of every
environment (:func:`with_records`, the ``compose`` of the coupling attachment), and the operators' free-body
response uses them; without records it uses the model's ``body_mass`` and principal ``body_inertia``.

The terms of joined links that act on the bodies before a step take them as that step starts (the kinematics,
centre-of-mass and com_vel passes of the step run on the current state, ``launcher.kinematics``, as the rigid load
terms do: on a copy of it on cpu and the simulator, on the resident batch into scratch storage on trainium) and
put their body impulses over the model timestep into ``xfrc_applied`` as force and torque at the centres of mass,
replacing their contribution of the previous step;
their body inverse masses and world inverse inertias are constants, zero for bodies without a degree of
freedom.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from neuron_sim.runtime.layout import FieldSpec

# ``xpos`` (body origins) keeps the COM-local points on their bodies under a centre-of-mass pass (_model_arm).
READS = ('xipos', 'xquat', 'cvel', 'cdof', 'subtree_com', 'xpos')
WRITES = ('qfrc_coupling',)
# Not a drive phase: the step plan schedules drive extensions only on models with actuators, and a drive
# extension of the link would refuse every drive extension next to it.
PHASE = 'coupling'


def state(nenv, nv, dtype):
    """The ``qfrc_coupling`` field of the link and its initial array."""
    return FieldSpec('qfrc_coupling', ('nv',), 'real', PHASE, 'qfrc_coupling'), np.zeros((nenv, nv), dtype)


def items(item):
    """The step items of a link whose step is ``item``: the step and the coupled acceleration that applies its
    ``qfrc_coupling``."""
    from neuron_sim.runtime.extension import step_physics_hooks

    return item, step_physics_hooks.coupled_acceleration()


def _slots(model, data):
    from neuron_sim.primitives.support.static import body_dof_mask

    ids = np.broadcast_to(np.arange(model.nbody, dtype=np.int32), data.xipos.shape[:2])
    return ids, np.ones(ids.shape, bool), np.broadcast_to(~body_dof_mask(model).any(axis=1), ids.shape)


def _com_pass(model):
    """True when the model declares a centre-of-mass pass: ``xipos`` then follows the per-environment record."""
    from neuron_sim.runtime import plan

    return any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
               for item in plan.declarations(model))


def _model_arm(model, data):
    """(env, body, 3) world vector from the record centre of mass (``xipos``) to the model's centre of mass on the
    body (``xpos + R @ body_ipos``), or None when the model declares no centre-of-mass pass (both are the same
    point then)."""
    if not _com_pass(model):
        return None
    from neuron_sim.primitives.vector_math.reference import rotate

    ipos = np.broadcast_to(np.asarray(model.body_ipos, data.dtype), data.xpos.shape)
    return (data.xpos + rotate(ipos, data.xquat) - data.xipos).astype(data.dtype, copy=False)


def record_ports(items):
    """``(mass port, inertia port)`` of the body records of the centre-of-mass pass among ``items``, or ``()``.

    The pass of ``ns.rigid.Options(body_override=...)`` or ``ns.randomize.Options`` reads, after the
    ``com_pos`` inputs, the per-environment ``body_mass``, ``body_ipos`` and ``body_inertia`` records (the
    randomize pass names them ``randomize_<name>``). A pass that reads anything else gives ``()``.
    """
    from neuron_sim.rigid.core.com_pos.static import BINDING as COM_POS
    from neuron_sim.runtime import plan

    item = plan.com_pass(items)
    if item is None:
        return ()
    reads, base = item.binding.reads, COM_POS.reads
    if reads[:len(base)] != base or len(reads) != len(base) + 3:
        return ()
    mass, _, inertia = reads[len(base):]
    return mass, inertia


def with_records(item, items):
    """``item`` (a link step that calls :func:`bodies`) also reading the body records of the centre-of-mass pass
    among ``items``, by the pass's port names; ``item`` itself when there are none.

    The coupling attachment calls this in its ``compose``, with every item declared before the link, so the
    operators take each environment's record mass and inertia. ``Sim.attach`` then reads those ports from the
    fields the pass stores the records under.
    """
    missing = tuple(port for port in record_ports(items) if port not in item.binding.reads)
    if not missing:
        return item
    binding = replace(item.binding, reads=(*item.binding.reads, *missing))
    return replace(item, binding=binding, implementation=replace(item.implementation, binding=binding))


def _masses(model, data):
    """(env, body) masses and (env, body, 3, 3) central inertias in body axes the operators take: the records
    when the model declares them (read through the ports :func:`with_records` added), else the model's."""
    from neuron_sim.coupling.wiring import cloth_rigid_coupling
    from neuron_sim.runtime import plan

    ports = record_ports(plan.declarations(model))
    if not ports:
        return cloth_rigid_coupling.bodies(model, data.dtype)
    missing = [port for port in ports if not hasattr(data, port)]
    if missing:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'coupling: the link step does not read the body records {missing}; declare '
                                      'it through ns.coupling.Options, which adds them (_rigid.with_records)')
    mass, inertia = (np.ascontiguousarray(getattr(data, port), data.dtype) for port in ports)
    return mass, inertia


def bodies(model, data):
    """The model's bodies at the start of the step, as the operators take them.

    Under a centre-of-mass pass ``xpos`` and ``velocity`` are those of the model's centre of mass on each body,
    where the links' COM-local points are measured from, and ``mass`` and ``inertia`` are each environment's
    records (see the module docstring).
    """
    from neuron_sim.coupling.exchange.coupling_point_motion import reference as motion

    ids, valid, fixed = _slots(model, data)
    identity = np.zeros_like(data.xquat)
    identity[..., 0] = 1
    omega = data.cvel[..., :3]
    boundary = motion.run(np.zeros_like(data.xipos), identity, data.subtree_com[:, model.body_rootid],
                          data.cvel[..., 3:], omega, ids, data.xipos, valid, valid)
    position, velocity = boundary.point_position, boundary.point_velocity
    arm = _model_arm(model, data)
    if arm is not None:
        position = (np.asarray(position) + arm).astype(data.dtype, copy=False)
        velocity = (np.asarray(velocity) + np.cross(omega, arm)).astype(data.dtype, copy=False)
    mass, inertia = _masses(model, data)
    return SimpleNamespace(xpos=position, xquat=data.xquat, velocity=velocity,
                           omega=omega, mass=mass, inertia=inertia, fixed=np.ascontiguousarray(fixed))


def commit(model, data, impulse, angular_impulse, dt):
    """``qfrc_coupling`` of the body impulses over ``dt``.

    The angular impulses are about the points :func:`bodies` gave the operators; under a centre-of-mass pass
    they are carried to the record centre of mass (``xipos``), where the projection applies them.
    """
    from neuron_sim.coupling.exchange.coupling_generalized_load import reference as project

    ids, valid, fixed = _slots(model, data)
    dtype = data.dtype
    arm = _model_arm(model, data)
    if arm is not None:
        angular_impulse = np.asarray(angular_impulse, dtype) + np.cross(arm, np.asarray(impulse, dtype))
    coupling = project.run(model, data.cdof, data.subtree_com, ids, ids, np.asarray(impulse, dtype),
                           np.asarray(angular_impulse, dtype), data.xipos, dtype.type(dt), valid, fixed).qfrc_coupling
    return {'qfrc_coupling': coupling}


def start(sim):
    """The model's bodies at the start of the coming step: centres of mass, orientations, velocities of the
    centres of mass, angular velocities, and the bodies without a degree of freedom."""
    from neuron_sim.rigid.wiring import term_state

    poses = term_state.start_poses(sim, ('xipos', 'xquat', 'cvel', 'subtree_com'))
    velocity, omega = term_state.com_motion(poses['cvel'], poses['subtree_com'], poses['xipos'],
                                            sim._model.body_rootid)
    _, _, fixed = _slots(sim._model, SimpleNamespace(xipos=poses['xipos']))
    return SimpleNamespace(xpos=poses['xipos'], xquat=poses['xquat'], velocity=velocity, omega=omega,
                           fixed=np.ascontiguousarray(fixed))


def response(fixed, body_inv_mass, inv_inertia, dtype):
    """(env, body) inverse masses and (env, body, 3, 3) world inverse inertias, zero where ``fixed``."""
    mass = np.broadcast_to(np.asarray(body_inv_mass, dtype), fixed.shape)
    inertia = np.broadcast_to(np.asarray(inv_inertia, dtype), (*fixed.shape, 3, 3))
    return (np.where(fixed, 0, mass).astype(dtype), np.where(fixed[..., None, None], 0, inertia).astype(dtype))


def applied(xfrc_applied, previous, impulse, angular_impulse, dt):
    """``xfrc_applied`` with a term's ``previous`` load replaced by ``impulse`` and ``angular_impulse`` over
    ``dt``; returns ``(total, load)``."""
    from neuron_sim.rigid.wiring import term_state

    load = np.concatenate((impulse, angular_impulse), axis=-1) / dt
    return term_state.applied(xfrc_applied, previous, load.astype(xfrc_applied.dtype))


# The hold of the sph-rigid, mpm-rigid and pbd-rigid steps: the wrench merge (coupling_wrench_merge) refuses a
# non-finite active point, reaction or moment for the whole batch on cpu, and its kernel lets it through.


def _parts(entry):
    """The merge source of ``entry``: the source itself, or the source a kernel probe carries."""
    return entry.source if hasattr(entry, 'gate') else entry


def _rows(rows, value):
    """``rows`` ((env,) bool) shaped to broadcast against ``value`` (environment axis first)."""
    return rows.reshape(-1, *(1,) * (value.ndim - 1))


def blown(entry):
    """(env,) bool: the rows in which an active slot of the merge source ``entry`` (a ``Source``, or the probe
    a merge kernel's ``from_exchange`` returns) has a non-finite point, reaction or moment."""
    source = _parts(entry)
    active = np.asarray(source.active, bool)
    rows = np.zeros(len(active), bool)
    if not active.size:
        return rows
    for value in (source.point, source.reaction, source.moment):
        if value is None:
            continue
        finite = np.isfinite(value).all(axis=-1)
        # a PBD probe keeps one value per projection round: (env, round, slot)
        finite = finite.reshape(len(active), -1, active.shape[1]).all(axis=1)
        rows |= (active & ~finite).any(axis=1)
    return rows


def quiet(entry, rows):
    """``entry`` (as for :func:`blown`) with no active slot, and zero points, reactions and moments, in the rows
    ``rows``: those rows put no load on their bodies and the merge never sees their values. ``entry`` itself
    when no row is set."""
    rows = np.asarray(rows, bool)
    if not rows.any():
        return entry
    source = _parts(entry)

    def clear(value):
        if value is None:
            return None
        return np.where(_rows(rows, value), np.zeros((), value.dtype), value)

    cleared = source._replace(active=source.active & ~rows[:, None], point=clear(source.point),
                              reaction=clear(source.reaction), moment=clear(source.moment))
    return cleared if source is entry else entry._replace(source=cleared)
