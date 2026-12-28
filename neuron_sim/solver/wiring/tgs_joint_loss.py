"""tgs_joint_loss inserted into the TGS solve: dry friction (``dof_frictionloss``) of the slide joints.

With ``Options(method="tgs", joint_loss=True)`` the TGS solve admits the DOF friction-loss rows of
the model and leaves them to this insert: in every sweep of each substep, after the joint rows and the
distance pairs and before the contacts, tgs_joint_loss runs one sweep (one substep of the solve's
duration, one iteration) on the TGS body table (COM poses at the substep's entry, the current
velocities), its accumulators starting from the impulses of the substep's earlier sweeps, so the
friction bound holds for the whole substep. Each slide joint with a positive frictionloss is one row
between its parent and child body, along the joint axis in the parent's frame; the operator's
velocities replace the table's.
Hinge joints are not in the TGS body table; free joints and tendons with friction loss are refused.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.types import JointType


def joints(model):
    """Slide joints with a positive frictionloss; refuse friction loss the TGS body table cannot carry."""
    ids = model.dof_jntid[model.dof_frictionloss > 0]
    if np.any(model.jnt_type[ids] != JointType.SLIDE):
        raise NotImplementedError('solver Options.joint_loss: joint_loss (tgs_joint_loss) solves the friction loss of '
                                  'slide '
                                  'joints only; the model has friction loss on other joints')
    if np.any(model.tendon_frictionloss > 0):
        raise NotImplementedError('solver Options.joint_loss: joint_loss (tgs_joint_loss) solves joint friction loss '
                                  'only; '
                                  'the model has tendon friction loss')
    return np.unique(ids)


def step(state, args, *, device):
    """Insert of the TGS solve: the tgs_contact_joint sweep insert and ``done()`` (no state).

    The insert runs the operator on the Sim's ``device`` (``ops.run``: the NumPy reference on ``"reference"``, the
    kernel on ``"sim"`` and ``"trn"``). Each sweep after the first starts from the impulses of the substep's
    earlier sweeps (``accumulated``), an input of both.
    """
    model, data = state.model, state.data
    joint = joints(model)
    child = model.jnt_bodyid[joint]
    parent = model.body_parentid[child]
    nenv, count = data.nenv, len(joint)
    body = np.broadcast_to(np.stack((parent, child), axis=-1), (nenv, count, 2))
    rotation = data.xmat[:, parent].swapaxes(-1, -2)
    local_axis = (rotation @ data.xaxis[:, joint, :, None])[..., 0]
    hinge = np.zeros((nenv, count), bool)
    valid = np.ones((nenv, count), bool)
    force = np.broadcast_to(model.dof_frictionloss[model.jnt_dofadr[joint]], (nenv, count)).astype(data.dtype)
    accumulated = np.zeros((nenv, count), data.dtype)

    def insert(linear, angular, position, xquat, impulse, duration, sweep):
        if not count:
            return
        if not sweep:
            accumulated[...] = 0
        trace = ops.run('tgs_joint_loss', position, xquat, linear, angular, args['inv_mass'], args['inv_inertia'],
                        body, local_axis, hinge, force, valid, duration, 1, 1, accumulated=accumulated,
                        device=device)
        linear[...], angular[...] = trace.linear[:, :, -1], trace.angular[:, :, -1]
        accumulated[...] = trace.impulse[:, :, -1]

    return 'sweep', insert, dict
