"""Binds hinge and slide joints of the model to tgs_joint_motor_budget and updates qvel.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, on ``"simulator"`` and ``"trainium"``
its kernel, which has no array-level entry: it is built once per (DOFs, motors, substeps, iterations) and
launched with ``ops.launch`` on the bound ports.
"""

from functools import lru_cache

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _coordinates

_PORTS = ('target_pos', 'target_speed', 'kp', 'kd', 'max_force')


@lru_cache(maxsize=16)
def _kernel(ndof, nmotor, substeps, iterations):
    return ops.build('tgs_joint_motor_budget', ndof=ndof, nmotor=nmotor, substeps=substeps, iterations=iterations)


def _launch(device, qpos, qvel, inv_mass, jacobian, params, limits, timestep, substeps, iterations):
    """The operator's ``JointMotorStep`` from its kernel on ``device``, in the reference's shapes and dtypes."""
    nenv, ndof = qpos.shape
    nmotor = jacobian.shape[0]
    dtype = qpos.dtype
    rows = (nenv, nmotor)
    force, bounds = np.broadcast_to(np.asarray(params[-1], dtype), rows), np.broadcast_to(limits, (*rows, 2))
    if np.any(~(force >= 0)) or np.any(~(bounds[..., 0] <= bounds[..., 1])):
        raise ValueError('expected nonnegative force and ordered limits')       # as the reference refuses them
    kernel = _kernel(ndof, nmotor, substeps, iterations)
    ports = dict(qpos=qpos, qvel=qvel, inv_mass=np.broadcast_to(inv_mass, (nenv, ndof, ndof)),
                 jacobian=np.broadcast_to(jacobian, (nenv, nmotor, ndof)),
                 **{name: np.broadcast_to(np.asarray(value, dtype), rows)
                    for name, value in zip(_PORTS, params, strict=True)},
                 limits=bounds, timestep=np.full(nenv, timestep, dtype))
    outputs = ops.launch(kernel, device=device, **{name: np.ascontiguousarray(value, np.float32)
                                                   for name, value in ports.items()})
    shapes = {'qpos': (nenv, ndof), 'qvel': (nenv, ndof), 'target': (*rows, substeps),
              'impulse': (*rows, substeps), 'limit_impulse': (*rows, substeps), 'active': (*rows, substeps, 2),
              'no_response': rows}
    step = ops.reference('tgs_joint_motor_budget', 'JointMotorStep')
    return step(*(outputs[name].reshape(shape).astype(bool if name in ('active', 'no_response') else dtype)
                  for name, shape in shapes.items()))


def run(sim, qpos, qvel, qLD, qLDiagInv, *, joints, target_pos, target_speed, kp, kd, max_force, substeps,
        iterations):
    """Drive the joints ``joints`` (one motor each, ``(M,)`` joint ids) before the step, writing only ``qvel``.

    The operator's coordinates are the driven joints; its inverse mass is the block of ``M^-1`` on
    those degrees of freedom, from the factored mass matrix of the last computed positions (``qLD``,
    ``qLDiagInv``), so driven joints of one chain stay coupled. Stops are the joint ranges of limited
    joints. Motor parameters broadcast to ``(nenv, M)``. The step advances the positions, so the
    operator's positions are not written. Returns the new ``qvel`` with the operator's
    ``JointMotorStep``.
    """
    dtype = qvel.dtype
    model = sim._model.cast(dtype)
    joints = np.asarray(joints)
    used = np.unique(joints)
    qpos_address, dof_address = _coordinates.scalar_joints(model, used, 'tgs_joint_motor_budget')
    jacobian = np.zeros((len(joints), len(used)), dtype)
    jacobian[np.arange(len(joints)), np.searchsorted(used, joints)] = 1
    limited = np.asarray(model.jnt_limited, bool)[joints]
    limits = np.where(limited[:, None], model.jnt_range[joints], np.array([-np.inf, np.inf], dtype))
    inv_mass = _coordinates.inverse_mass(model, qLD, qLDiagInv, dof_address, 'tgs_joint_motor_budget',
                                         sim)
    arguments = (qpos[:, qpos_address], qvel[:, dof_address], inv_mass, jacobian)
    params = (target_pos, target_speed, kp, kd, max_force)
    if sim._device == 'reference':
        result = ops.reference('tgs_joint_motor_budget')(*arguments, *params, limits, model.opt.timestep,
                                                         int(substeps), int(iterations))
    else:
        result = _launch(sim._device, *arguments, params, limits, model.opt.timestep, int(substeps), int(iterations))
    velocity = qvel.copy()
    velocity[:, dof_address] = result.qvel
    return {'qvel': velocity, 'step': result}
