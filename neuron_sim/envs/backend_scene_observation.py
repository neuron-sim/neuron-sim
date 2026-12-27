"""Read-only scene observations over batch_view_step publications, not live Sim data."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.io.state.batch_view_step.static import STATE_AXES, VERSION, VIEW_AXES
from neuron_sim.io.state.batch_view_step.reference import StateSnapshot

OPERATOR = Operator(
    name="backend_scene_observation",
    summary="Packed per-entity observation rows read from a published state snapshot.",
    reference=(),
    kernel=(),
    static=(),
    host=("SceneEntity", "ObservationSpan", "SceneObservation", "backend_scene_observation"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class SceneEntity:
    """Ordered state fields and model-local selections; None selects the whole axis."""

    name: str
    fields: tuple[str, ...]
    joint_ids: tuple[int, ...] | None = ()
    body_ids: tuple[int, ...] | None = ()
    slot_ids: tuple[int, ...] | None = ()


@dataclass(frozen=True)
class ObservationSpan:
    entity: str
    field: str
    axis: str
    object_id: int | None
    columns: slice


@dataclass(frozen=True)
class SceneObservation:
    values: np.ndarray
    valid: np.ndarray
    spans: tuple[ObservationSpan, ...]
    env_ids: np.ndarray
    generation: np.ndarray
    frame: np.ndarray
    committed: np.ndarray


def _verify(entity, view, source):
    keys = ['env_ids', *VERSION, 'ready', 'joint_ids', 'body_ids', 'slot_ids']
    for field in entity.fields:
        keys.append(field)
        if field in ('qpos', 'qvel'):
            keys.extend((field + '_valid', field + '_adr'))
        elif field != 'time':
            keys.append('body_valid' if VIEW_AXES[field][1] == 'body' else 'contact_valid')
    for key in keys:
        actual, expected = view.get(key), source[key]
        if (not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype
                or not np.array_equal(actual, expected, equal_nan=True)):
            raise ValueError(f'{entity.name}: snapshot mismatch for {key}')


def _blocks(model, view, field):
    values = view[field]
    count = len(values)
    if field == 'time':
        yield 'env', None, values[:, None], view['ready'][:, None]
        return
    axis = VIEW_AXES[field][1]
    ids = view[axis + '_ids']
    if axis == 'joint':
        starts, size = (model.jnt_qposadr, model.nq) if field == 'qpos' else (model.jnt_dofadr, model.nv)
        widths = np.diff(np.append(starts, size))[ids]
        for index, (joint, width) in enumerate(zip(ids, widths, strict=True)):
            block = values[:, index, :width] if count else np.empty((0, width), values.dtype)
            yield axis, int(joint), block, np.ones(block.shape, bool)
    else:
        valid = view['body_valid' if axis == 'body' else 'contact_valid']
        width = int(np.prod(values.shape[2:]))
        for index, identity in enumerate(ids):
            block = values[:, index].reshape(count, width)
            yield axis, int(identity), block, np.broadcast_to(valid[:, index, None], block.shape)


def backend_scene_observation(snapshot: StateSnapshot, entities, *, env_ids=None, views=None) -> SceneObservation:
    """Pack entity, field, object, then C-order components in declaration order.

    Pass the current publication as authority. Optional cached snapshot.read
    dictionaries keyed by entity must match it, including each consumed field.
    A held row is readable even when not newly committed. A pending reset is not.
    Contact slots keep their positions and validity; joint padding is omitted.
    """
    entities = tuple(entities)
    names = {entity.name for entity in entities}
    if not entities or len(names) != len(entities) or not all(isinstance(name, str) and name for name in names):
        raise ValueError('expected unique nonempty entity names')
    if views is not None and set(views) != names:
        raise ValueError('expected one view per entity')
    blocks, masks, spans = [], [], []
    offset = 0
    for entity in entities:
        if not entity.fields or not set(entity.fields) <= STATE_AXES.keys():
            raise ValueError(f'{entity.name}: expected state fields')
        source = snapshot.read(env_ids=env_ids, joint_ids=entity.joint_ids,
                               body_ids=entity.body_ids, slot_ids=entity.slot_ids)
        if not source['ready'].all() or (source['frame'] < 0).any():
            raise ValueError('no readable publication for requested environment')
        if views is not None:
            _verify(entity, views[entity.name], source)
        for field in entity.fields:
            for axis, identity, block, valid in _blocks(snapshot.model, source, field):
                end = offset + block.shape[1]
                spans.append(ObservationSpan(entity.name, field, axis, identity, slice(offset, end)))
                blocks.append(block)
                masks.append(valid)
                offset = end
    if not blocks:
        raise ValueError('empty observation selection')
    values = np.concatenate(blocks, axis=1, dtype=snapshot.data.dtype)
    return SceneObservation(values, np.concatenate(masks, axis=1), tuple(spans), source['env_ids'],
                            source['generation'], source['frame'], source['committed'])
