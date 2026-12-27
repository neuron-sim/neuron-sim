"""Publish a fixed scene selection at externally scheduled physics boundaries."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.envs.backend_control_cycle import ObservationSelection
from neuron_sim.envs.backend_scene_observation import SceneObservation, backend_scene_observation
from neuron_sim.io.state.batch_view_step.static import VIEW_AXES

OPERATOR = Operator(
    name="backend_scene_publication",
    summary="Held scene rows that change only at completed or terminal physics boundaries.",
    reference=(),
    kernel=(),
    static=(),
    host=("BackendScenePublication",),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


def _vector(values, count, kind):
    array = np.asarray(values)
    if array.shape != (count,) or array.dtype.kind != kind:
        raise ValueError('expected one boolean mask or signed version per environment')
    return array


def _ordered_views(views, rows):
    ordered = {}
    for name, view in views.items():
        ids = view.get('env_ids')
        if not isinstance(ids, np.ndarray) or ids.shape != rows.shape or ids.dtype.kind not in 'iu':
            raise ValueError(f'{name}: invalid completion env_ids')
        order = np.argsort(ids)
        if not np.array_equal(ids[order], rows):
            raise ValueError(f'{name}: missing, duplicate or unexpected completion')
        aligned = dict(view)
        for key, axes in VIEW_AXES.items():
            if axes[0] == 'env' and key in view:
                value = view[key]
                if not isinstance(value, np.ndarray) or value.shape[:1] != rows.shape:
                    raise ValueError(f'{name}: invalid {key} rows')
                aligned[key] = value[order]
        ordered[name] = aligned
    return ordered


class BackendScenePublication:
    """Keep the initial frame and then only completed or terminal scene rows.

    Pass the physics snapshot after each tick, before any terminal reset.
    The scheduler and the physical generation/frame counters remain external.
    """

    def __init__(self, initial, entities):
        self._entities = tuple(entities)
        self._model = initial.model
        self._generation = initial.generation.copy()
        self._frame = initial.frame.copy()
        self._committed = initial.committed.copy()
        rows = np.flatnonzero(initial.ready)
        scene = backend_scene_observation(initial, self._entities, env_ids=rows)
        if {span.entity for span in scene.spans} != {entity.name for entity in self._entities}:
            raise ValueError('empty entity selection')
        self._spans = scene.spans
        shape = (initial.data.nenv, scene.values.shape[1])
        self._values = np.zeros(shape, scene.values.dtype)
        self._valid = np.zeros(shape, bool)
        self._values[rows], self._valid[rows] = scene.values, scene.valid

    def publish(self, snapshot, selection: ObservationSelection, *, generation, frame, views=None):
        """Check independent full-batch tick tags before committing any changes.

        Optional snapshot.read views must cover exactly the selected rows once
        per entity, in any order. A generation advance invalidates even held rows.
        """
        count = self._frame.size
        if (snapshot.model is not self._model or snapshot.data.nenv != count
                or snapshot.data.dtype != self._values.dtype):
            raise ValueError('incompatible physics snapshot')
        for mask in (selection.completed, selection.terminal):
            _vector(mask, count, 'b')
        rows = np.flatnonzero(selection.publish)
        generation = _vector(generation, count, 'i')
        frame = _vector(frame, count, 'i')
        if not np.array_equal(snapshot.generation, generation) or np.any(generation < self._generation):
            raise ValueError('wrong physics generation')
        reset = generation > self._generation
        if not snapshot.committed[rows].all() or not np.array_equal(snapshot.frame[rows], frame[rows]):
            raise ValueError('expected the completed physics snapshot')
        if np.any(~reset[rows] & (frame[rows] <= self._frame[rows])):
            raise ValueError('duplicate or stale completion')
        if views is not None:
            views = _ordered_views(views, rows)
        scene = backend_scene_observation(snapshot, self._entities, env_ids=rows, views=views)
        if scene.spans != self._spans:
            raise ValueError('scene layout changed')

        self._generation[:] = generation
        self._frame[reset] = -1
        self._values[reset] = 0
        self._valid[reset] = False
        self._committed[:] = False
        self._frame[rows] = scene.frame
        self._values[rows], self._valid[rows] = scene.values, scene.valid
        self._committed[rows] = True

    def read(self, env_ids=None) -> SceneObservation:
        """Return detached rows in request order, including repeated IDs."""
        rows = np.arange(self._frame.size) if env_ids is None else np.asarray(env_ids)
        if rows.ndim != 1 or (rows.dtype.kind not in 'iu' and (rows.size or isinstance(env_ids, np.ndarray))):
            raise ValueError('expected integer environment IDs')
        if env_ids is not None and not isinstance(env_ids, np.ndarray):
            if any(isinstance(item, (bool, np.bool_)) for item in env_ids):
                raise ValueError('boolean environment ID')
        if np.any(rows < 0) or np.any(rows >= self._frame.size):
            raise IndexError('environment outside batch')
        rows = rows.astype(np.intp)
        if np.any(self._frame[rows] < 0):
            raise ValueError('no readable publication for requested environment')
        return SceneObservation(self._values[rows], self._valid[rows], self._spans, rows,
                                self._generation[rows], self._frame[rows], self._committed[rows])
