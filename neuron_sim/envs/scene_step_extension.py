"""Scene entity edits and post-integration reads on a versioned Scene."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.scene import Scene
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.envs.scene_command_batch import _selection
from neuron_sim.envs.gym_batch import _forward_reset_rows
from neuron_sim.envs.gym_step_extension import _enable_views, _host_copy

_UNSET = object()

OPERATOR = Operator(
    name="scene_step_extension",
    summary="Versioned entity writes, indexed resets and committed-frame reads on a Scene.",
    reference=(),
    kernel=(),
    static=(),
    host=("SceneStep",),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


class SceneStep:
    """Enable batch publication once. Use write/reset for external edits.

    A Sim without attached topics gets the batch views here. A Sim with topics that declare step state
    must carry them already: attach ``ns.sensors.Options(views=True)`` in the same ``sim.attach`` call
    as the other topics.
    """

    def __init__(self, scene: Scene):
        self.scene = scene
        self.sim = scene.sim
        _enable_views(self.sim)

    def write(self, updates, *, env_ids=None):
        """Atomically apply name -> field -> (local indices or None, values).

        Local indices follow Entity order. Later writes replace only addressed cells.
        """
        rows = _selection(env_ids, self.sim._data.nenv, 'env_ids')
        fields = {field for changes in updates.values() for field in changes}
        if not fields <= {'qpos', 'qvel', 'ctrl'}:
            raise ValueError('expected qpos, qvel or ctrl')
        batch = self.sim.read(*fields, env_ids=rows)
        for name, changes in updates.items():
            entity = self.scene.get_entity(name)
            for field, (local, values) in changes.items():
                columns = np.asarray(getattr(entity, field + '_indices'), dtype=np.intp)
                indices = _selection(local, len(columns), field)
                values = np.asarray(values)
                if values.shape != (len(rows), len(indices)):
                    raise ValueError(f'wrong shape for {name}.{field}')
                if values.dtype.kind not in 'iuf':
                    raise TypeError(f'{name}.{field} must contain real numbers')
                with np.errstate(over='ignore'):
                    values = values.astype(batch[field].dtype, copy=False)
                if not np.isfinite(values).all():
                    raise ValueError(f'nonfinite {name}.{field}')
                batch[field][:, columns[indices]] = values
        if fields and rows.size:
            views.write(self.sim, env_ids=rows, **batch)

    def reset(self, env_ids=None):
        """Reset rows as Sim.reset does on every device, then publish them as one edit.

        Attached topics get their reset values back, randomize records with ``on_reset`` are redrawn, the
        reset-stage terms run and the reset is counted. The reset rows then run forward on their own
        (``Sim.forward`` with ``env_ids``), so their derived fields describe the new state; the other rows
        keep theirs. The Sim itself is reset (not a copy), so a randomize
        redraw and the reset counts stay. On the host the reset works on a copy of every writable array of
        the batch (attached-topic and view state included), so a failed reset or publication puts the whole
        old batch and the reset counts back.
        """
        rows = _selection(env_ids, self.sim._data.nenv, 'env_ids')
        if not rows.size:
            return
        sim = self.sim
        before = sim._data, sim.__dict__.get('_reset_counts', _UNSET)
        if sim._device != 'trn':
            sim._data = _host_copy(sim._data)
        try:
            sim.reset(env_ids=rows)
            # The reset rows' derived fields follow their new state before they are published.
            _forward_reset_rows(sim, rows)
            views.publish(sim)
        except BaseException:
            if sim._device != 'trn':
                sim._data = before[0]
                if before[1] is _UNSET:
                    sim.__dict__.pop('_reset_counts', None)
                else:
                    sim._reset_counts = before[1]
            raise

    def read(self, names, *, env_ids=None):
        """Gather ordered entity states from one committed frame and live controls."""
        entities = [self.scene.get_entity(name) for name in names]
        snapshot = views.snapshot(self.sim)
        starts = snapshot.model.jnt_qposadr
        joints = []
        spans = []
        for entity in entities:
            start = len(joints)
            joints.extend(np.unique(np.searchsorted(starts, entity.qpos_indices, side='right') - 1))
            spans.append(slice(start, len(joints)))
        view = snapshot.read(env_ids=env_ids, joint_ids=joints, body_ids=[], slot_ids=[])
        if not (view['ready'] & view['committed']).all():
            raise RuntimeError('uncommitted scene state')
        rows = view['env_ids']
        ctrl = self.sim.read('ctrl', env_ids=rows)['ctrl']
        result = {}
        for entity, span in zip(entities, spans, strict=True):
            state = {'ctrl': ctrl[:, entity.ctrl_indices]}
            for field in ('qpos', 'qvel'):
                columns = getattr(entity, field + '_indices')
                valid = view[field + '_valid'][:, span]
                shape = (len(rows), len(columns))
                addresses = view[field + '_adr'][:, span][valid].reshape(shape)
                if not np.all(addresses == columns):
                    raise RuntimeError(f'inconsistent {entity.name}.{field} addresses')
                state[field] = view[field][:, span][valid].reshape(shape)
            result[entity.name] = state
        return dict(entities=result, time=view['time'], frame=view['frame'], env_ids=rows)
