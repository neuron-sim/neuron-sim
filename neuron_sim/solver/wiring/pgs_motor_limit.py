"""pgs_motor_limit inserted into the PGS solve after the mixed scan: torque-capped velocity motors with stops.

Motor m drives DOF axes[m] (a hinge or slide joint) toward its target speed with at most
torque_limit * timestep of impulse (``Options(motors=Motors(...))``). Each motor axis also has the
two stops of its joint range when the joint is limited (qpos + timestep * qvel stays inside it). The
sweep starts from the velocity after the free step and the mixed rows, with the diagonal of the
generalized inverse mass as the axes' response (the operator takes a diagonal), from zero impulse,
and adds its impulses to the solve. Extra state, initial ``Motors.target`` and ``Motors.enabled``,
writable through ``sim.solver("solver").write``: ``pgs_motor_target`` and ``pgs_motor_enabled``.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` its kernel,
built once per axis count, motor axes and sweep count and launched with ``ops.launch``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.solver.wiring import _kernel_ports
from neuron_sim.types import JointType

READS = ('qpos',)


def fields(count):
    """The extra state of ``count`` motors."""
    return (FieldSpec('pgs_motor_target', (count,), 'real', 'solve', 'pgs_motor_target'),
            FieldSpec('pgs_motor_enabled', (count,), 'bool', 'solve', 'pgs_motor_enabled'))


def axes(model, dofs):
    """The distinct motor axes (A,) in first-use order and each motor's index into them (M,).

    Refuses DOFs beyond the model and DOFs of free or ball joints (motors act on scalar joints).
    """
    from neuron_sim.errors import OptionsError

    if np.any(dofs >= model.nv):
        raise OptionsError(f'solver Options.motors: motors name DOFs beyond the model\'s {model.nv}')
    kinds = np.asarray(model.jnt_type)[np.asarray(model.dof_jntid)[dofs]]
    if np.any((kinds != JointType.HINGE) & (kinds != JointType.SLIDE)):
        raise OptionsError('solver Options.motors: motors drive hinge or slide joints only')
    order = np.asarray(list(dict.fromkeys(int(dof) for dof in dofs)), dtype=np.intp)
    index = {dof: position for position, dof in enumerate(order.tolist())}
    return order, np.asarray([index[int(dof)] for dof in dofs], dtype=np.intp)


def step(state, velocity, inverse, *, dofs, torque_limit, device):
    """Insert hook of the PGS solve: generalized impulse (E,V) and the motor state it writes (none)."""
    model, data = state.model, state.data
    dtype = velocity.dtype
    axis, motor_axis = axes(model, dofs)
    joints = np.asarray(model.dof_jntid)[axis]
    limited = np.asarray(model.jnt_limited)[joints].astype(bool)
    limits = np.where(limited[:, None], np.asarray(model.jnt_range, dtype)[joints], 0)
    nenv = velocity.shape[0]
    enabled = np.concatenate((data.pgs_motor_enabled, np.broadcast_to(np.repeat(limited, 2), (nenv, 2 * len(axis)))),
                             axis=1)
    ports = dict(qpos=data.qpos[:, np.asarray(model.jnt_qposadr)[joints]], qvel=velocity[:, axis],
                 inv_inertia=np.diagonal(inverse, axis1=1, axis2=2)[:, axis], target=data.pgs_motor_target,
                 torque_limit=np.broadcast_to(np.asarray(torque_limit, dtype), data.pgs_motor_target.shape),
                 limits=np.broadcast_to(limits, (nenv, *limits.shape)), enabled=enabled)
    iterations = int(model.opt.iterations)
    if device == 'reference':
        row_impulse = ops.reference('pgs_motor_limit')(
            ports['qpos'], ports['qvel'], ports['inv_inertia'], motor_axis, ports['target'], ports['torque_limit'],
            ports['limits'], enabled, state.dt, iterations).impulse
    else:
        row_impulse = _kernel_ports.launch(
            'pgs_motor_limit', device, dict(naxis=len(axis), motor_axis=tuple(motor_axis.tolist()),
                                            iterations=iterations),
            {**ports, 'dt': np.full(nenv, state.dt, dtype)}, {'impulse': (enabled.shape, dtype)})['impulse']
    rows = np.concatenate((motor_axis, np.repeat(np.arange(len(axis)), 2)))
    impulse = np.zeros_like(velocity)
    np.add.at(impulse, (slice(None), axis[rows]), row_impulse)
    return impulse, {}
