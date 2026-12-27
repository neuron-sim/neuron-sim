"""Scene entity indices for full, logical-environment host batches."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.types import TrnType

OPERATOR = Operator(
    name="scene_entity_binding",
    summary="Entity column indices validated against the model for full logical-environment host batches.",
    reference=(),
    kernel=(),
    static=(),
    host=("EntityBinding", "EntityBindings", "bind_entities"),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


def _indices(values, size):
    if values is None:
        return np.arange(size)
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(values, np.ndarray))):
        raise ValueError('expected a vector of integer indices')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean index')
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError('index outside logical axis')
    return ids.astype(np.intp, copy=False)


@dataclass(frozen=True)
class EntityBinding:
    name: str
    qpos_indices: tuple[int, ...]
    qvel_indices: tuple[int, ...]
    ctrl_indices: tuple[int, ...]

    def control_columns(self, channels=None):
        """Map ordered entity-local channels to model actuator IDs."""
        return np.asarray(self.ctrl_indices, dtype=np.intp)[_indices(channels, len(self.ctrl_indices))]


@dataclass(frozen=True)
class EntityBindings:
    nenv: int
    nq: int
    nv: int
    nu: int
    entities: tuple[EntityBinding, ...]

    def select(self, entity_names=None):
        """None means declaration order; explicit selections retain duplicates."""
        if entity_names is None:
            return self.entities
        if isinstance(entity_names, str):
            entity_names = (entity_names,)
        by_name = {entity.name: entity for entity in self.entities}
        return tuple(by_name[name] for name in entity_names)

    def read(self, qpos, qvel, *, env_ids=None, entity_names=None):
        """Return detached joint-state dictionaries in selection order."""
        if qpos.shape != (self.nenv, self.nq) or qvel.shape != (self.nenv, self.nv):
            raise ValueError('expected full qpos and qvel batches')
        rows = _indices(env_ids, self.nenv)
        return tuple(dict(qpos=qpos[np.ix_(rows, entity.qpos_indices)],
                          qvel=qvel[np.ix_(rows, entity.qvel_indices)])
                     for entity in self.select(entity_names))

    def write_ctrl(self, ctrl, name, values, *, env_ids=None, channels=None):
        """Update a caller-owned ctrl batch in place; write targets must be unique."""
        entity, = self.select((name,))
        rows = _indices(env_ids, self.nenv)
        columns = entity.control_columns(channels)
        if len(np.unique(rows)) != len(rows) or len(np.unique(columns)) != len(columns):
            raise ValueError('duplicate control target')
        values = np.asarray(values)
        if ctrl.shape != (self.nenv, self.nu) or values.shape != (len(rows), len(columns)):
            raise ValueError('invalid ctrl batch or target shape')
        if values.dtype.kind not in 'iuf':
            raise TypeError('controls must be real numbers')
        if np.may_share_memory(ctrl, values):
            values = values.copy()
        ctrl[np.ix_(rows, columns)] = values


def bind_entities(model, entities, *, nenv):
    """Validate Scene Entity declarations against the compiled model's host layout."""
    if isinstance(nenv, (bool, np.bool_)) or not isinstance(nenv, Integral) or nenv < 0:
        raise ValueError('nenv must be a nonnegative integer')
    specs = layout.table(model)
    widths = {key: layout.field_shapes(specs[key], model)[0][0] for key in ('qpos', 'qvel', 'ctrl')}
    names = bytes(model.names)
    roots = {}
    for root in range(1, model.nbody):
        if model.body_parentid[root] == 0:
            start = model.name_bodyadr[root]
            roots[names[start:names.index(b'\0', start)].decode()] = root

    if not np.isin(model.actuator_trntype, [TrnType.JOINT, TrnType.JOINTINPARENT]).all():
        raise NotImplementedError('only joint and joint-in-parent actuators are supported')
    joints = model.body_rootid[model.jnt_bodyid]
    owners = {'ctrl': joints[model.actuator_trnid[:, 0]]}
    for key, addresses in (('qpos', model.jnt_qposadr), ('qvel', model.jnt_dofadr)):
        owners[key] = np.repeat(joints, np.diff(addresses, append=widths[key]))

    bindings = {}
    for entity in entities:
        if entity.name in bindings:
            raise ValueError(f'duplicate entity {entity.name!r}')
        root = roots[entity.name]
        fields = {}
        for key, width in widths.items():
            field = key + '_indices'
            declared = getattr(entity, field)
            if declared is None:
                raise ValueError(f'missing {entity.name}.{field}')
            columns = _indices(declared, width)
            if not np.array_equal(columns, np.flatnonzero(owners[key] == root)):
                raise ValueError(f'{entity.name}.{field} does not match model')
            fields[field] = tuple(columns.tolist())
        bindings[entity.name] = EntityBinding(entity.name, **fields)
    return EntityBindings(int(nenv), widths['qpos'], widths['qvel'], widths['ctrl'], tuple(bindings.values()))
