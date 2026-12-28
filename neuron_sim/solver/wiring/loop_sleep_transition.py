"""loop_sleep_transition in place of the sleep step: the sleep graph from declared joints.

With ``Sleep(joints=SleepJoints(...))`` the advance's edges are not given as inputs: each frame
loop_sleep_transition merges the declared joints (``joint_id``, body pairs; a resident joint always
links its bodies, a switchable one when its ``sleep_joint_enabled`` bit is set in that environment)
into the edges and their validity, and runs one sleep step on them. ``Sleep.nedge`` is the number of
distinct joint ids. Extra state: ``sleep_joint_enabled`` (initial ``SleepJoints.enabled``, writable
through ``sim.solver("solver").write(joint_enabled=...)``) and, per distinct id in ascending order,
``sleep_joint_island`` (the island of the joint's dynamic side, -1 when absent), ``sleep_joint_active``
and ``sleep_loop_active`` (the joint closes a loop or is resident).
"""

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec


def fields(count, nedge):
    """The extra state of ``count`` joint declarations over ``nedge`` distinct joint ids."""
    return (FieldSpec('sleep_joint_enabled', (count,), 'bool', 'sleep_step', 'sleep_joint_enabled'),
            FieldSpec('sleep_joint_island', (nedge,), 'int', 'sleep_step', 'sleep_joint_island', zero=-1),
            FieldSpec('sleep_joint_active', (nedge,), 'bool', 'sleep_step', 'sleep_joint_active'),
            FieldSpec('sleep_loop_active', (nedge,), 'bool', 'sleep_step', 'sleep_loop_active'))


def step(model, data, *, joint_id, body_id, resident, device):
    """Transition hook of the sleep advance: the committed batch with the joint outputs, from the operator on the
    Sim's ``device`` (its NumPy reference on ``"cpu"``, its kernel on ``"simulator"``)."""
    result = ops.run('loop_sleep_transition', model, data, joint_id, body_id, resident, data.joint_enabled,
                     device=device)
    return result.data.replace(joint_island=result.joint_island.astype(data.joint_island.dtype),
                               joint_active=result.joint_active, loop_active=result.loop_active)
