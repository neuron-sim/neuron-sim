"""Scene-local row selections for full-batch interfaces and indexed state views."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="interface_scene_index",
    summary="Map scene-local row selections to global environment rows for action writes and observation reads.",
    reference=(),
    kernel=(),
    static=(),
    host=("SceneObservationIndex", "InterfaceSceneIndex"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


def _ids(values, size):
    if values is None:
        return np.arange(size, dtype=np.intp)
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(values, np.ndarray))):
        raise TypeError('expected a one-dimensional integer selection')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise TypeError('boolean index')
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError('index outside logical batch')
    return ids.astype(np.intp)


@dataclass(frozen=True, eq=False)
class SceneObservationIndex:
    """Index full batches by env_ids, or compact read_ids results by inverse."""

    nenv: int
    local_ids: np.ndarray
    env_ids: np.ndarray
    read_ids: np.ndarray
    inverse: np.ndarray

    def readback_rows(self, returned_ids):
        """Recover observation order from one tagged result per requested environment."""
        if returned_ids is None:
            raise TypeError('expected explicit readback identities')
        ids = _ids(returned_ids, self.nenv)
        order = np.argsort(ids)
        if not np.array_equal(ids[order], self.read_ids):
            raise ValueError('missing, duplicate or unexpected readback environment')
        return order[self.inverse]


class InterfaceSceneIndex:
    """Local position i names global env_ids[i]; None selects all, [] selects none.

    Aliases are valid for observations. Each action submission must address
    distinct global environments, even when its local positions are distinct.
    """

    def __init__(self, nenv, env_ids=None):
        if isinstance(nenv, bool) or not isinstance(nenv, Integral):
            raise TypeError('expected integer nenv')
        if not 0 <= int(nenv) <= np.iinfo(np.intp).max:
            raise ValueError('invalid logical batch size')
        self._nenv = int(nenv)
        self._env_ids = _ids(env_ids, self._nenv)

    def action_targets(self, local_ids=None):
        """Return global write targets in action row order, never sorted."""
        targets = self._env_ids[_ids(local_ids, len(self._env_ids))]
        if np.unique(targets).size != targets.size:
            raise ValueError('duplicate action target')
        return targets

    def observations(self, local_ids=None) -> SceneObservationIndex:
        local = _ids(local_ids, len(self._env_ids))
        env_ids = self._env_ids[local]
        read_ids, inverse = np.unique(env_ids, return_inverse=True)
        for ids in (local, env_ids, read_ids, inverse):
            ids.setflags(write=False)
        return SceneObservationIndex(self._nenv, local, env_ids, read_ids, inverse)
