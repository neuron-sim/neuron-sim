"""Gather scene entity state from a single public batch read."""

from neuron_sim.ops.operator import Operator
from neuron_sim.io.state.batch_view_step.static import BODY_FIELDS

OPERATOR = Operator(
    name="scene_entity_snapshot",
    summary="Detached per-entity joint and subtree body state gathered from one public batch read.",
    reference=(),
    kernel=(),
    static=(),
    host=("scene_entity_snapshot",),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


def _body_columns(model):
    subtrees = {}
    for body, root in enumerate(model.body_rootid[1:], start=1):
        subtrees.setdefault(root, []).append(body)
    names = model.names.tobytes()
    columns = {}
    for root, bodies in subtrees.items():
        start = model.name_bodyadr[root]
        name = names[start:names.index(b"\0", start)].decode()
        columns[name] = bodies
    return columns


def scene_entity_snapshot(scene, entities, *, env_ids=None):
    """Return one detached field dictionary per Entity, in request order.

    Joint columns match get_joint_state(); xpos, xquat and raw cvel use
    subtree body order. Rows follow Sim.read, including duplicates. Call
    after state publication: this does not refresh derived fields.
    """
    entities = tuple(entities)
    if not entities:
        return ()
    for entity in entities:
        if scene.get_entity(entity.name) is not entity:
            raise ValueError("entity does not belong to this scene")
    bodies = _body_columns(scene.sim._model)
    state = scene.sim.read("qpos", "qvel", *BODY_FIELDS, env_ids=env_ids)
    return tuple({
        "qpos": state["qpos"][:, entity.qpos_indices],
        "qvel": state["qvel"][:, entity.qvel_indices],
        **{field: state[field][:, bodies[entity.name]] for field in BODY_FIELDS},
    } for entity in entities)
