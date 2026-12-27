"""Decimated JointBackend control over the post-integration batch view."""

from numbers import Integral

import numpy as np

from neuron_sim.errors import InvalidArgumentError
from neuron_sim.ops.operator import Operator
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.io.reset.step_index_reset import Receipt
from neuron_sim.envs.gym_batch import _forward_reset_rows
from neuron_sim.envs.gym_step_extension import _enable_views, _host_copy
from neuron_sim.envs.joint_backend import JointBackend

_UNSET = object()

OPERATOR = Operator(
    name="backend_step_extension",
    summary="Decimated control, scene edits and generation resets for a JointBackend over the batch view.",
    reference=(),
    kernel=(),
    static=(),
    host=("BackendStep",),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


class BackendStep:
    """Use write/reset for scene edits and backend.set_control for staging.

    A Sim without attached topics gets the batch views here. A Sim with topics that declare step state
    must carry them already: attach ``ns.sensors.Options(views=True)`` in the same ``sim.attach`` call
    as the other topics.
    """

    def __init__(self, backend: JointBackend):
        self.backend = backend
        self.sim = backend.sim
        _enable_views(self.sim)

    def write(self, env_ids=None, *, qpos=None, qvel=None, time=None):
        """Publish scene edits without replacing the last observation."""
        fields = dict(qpos=qpos, qvel=qvel, time=time)
        updates = {name: value for name, value in fields.items() if value is not None}
        if updates:
            views.write(self.sim, env_ids=env_ids, **updates)

    def reset(self, env_ids=None, *, qpos=None, qvel=None):
        """Start a new generation on selected rows as Sim.reset does, preserving staged controls.

        The rows are reset as Sim.reset does on every device: attached topics get their reset values back,
        randomize records with ``on_reset`` are redrawn, the reset-stage terms run and the reset is counted.
        The Sim itself is reset, not a copy, and the reset rows then run forward on their own (``Sim.forward``
        with ``env_ids``), so their derived fields describe the new state; the other rows keep theirs.
        ``qpos`` and ``qvel`` are rows in ``env_ids`` order; a row may be named once. Each row keeps its last publication until the new generation is published. On the
        host a failed reset or publication leaves the batch and the reset counts as they were; on trainium,
        as in Sim.reset, rows already written are not undone. Returns the reset receipt: ``selected`` rows
        and their ``request_index``.
        """
        sim = self.sim
        ids = sim._env_ids(env_ids, explain=True)
        if np.unique(ids).size != ids.size:
            raise InvalidArgumentError('env_ids must name each environment at most once; got duplicate ids')
        n = sim._data.nenv
        selected = np.zeros(n, bool)
        selected[ids] = True
        order = np.full(n, -1, np.intp)
        order[ids] = np.arange(ids.size)
        overrides = {name: value for name, value in (('qpos', qpos), ('qvel', qvel)) if value is not None}
        if not ids.size:
            sim._values(ids, overrides, explain=True)
            return Receipt(selected, order)
        previous = views.snapshot(sim)
        generation, frame = previous.generation.copy(), previous.frame.copy()
        if np.any(generation[ids] == np.iinfo(np.int64).max):
            raise OverflowError('backend scene generation exhausted')
        generation[ids] += 1
        frame[ids] = 0
        host = sim._device != 'trn'
        before = sim._data, sim.__dict__.get('_reset_counts', _UNSET)
        if host:
            sim._data = _host_copy(sim._data)
        try:
            views.reset(sim, ids, **overrides)
            # The reset rows' derived fields follow their new state before they are published.
            _forward_reset_rows(sim, ids)
            views.publish(sim, generation=generation, frame=frame)
        except BaseException:
            if host:
                sim._data = before[0]
                if before[1] is _UNSET:
                    sim.__dict__.pop('_reset_counts', None)
                else:
                    sim._reset_counts = before[1]
            raise
        return Receipt(selected, order)

    def refresh(self):
        """Expose one coherent snapshot, including held rows after a partial reset."""
        snapshot = views.snapshot(self.sim)
        if not snapshot.ready.all():
            raise RuntimeError('incomplete backend scene')
        self.backend._frame = {name: getattr(snapshot.data, name).copy() for name in ('qpos', 'qvel', 'time')}

    def control(self, substeps, *, pending=None, submit=True):
        """Optionally submit once, stage the next batch, then hold until refresh."""
        if isinstance(substeps, bool) or not isinstance(substeps, Integral) or substeps <= 0:
            raise ValueError('substeps must be a positive integer')
        if not isinstance(submit, (bool, np.bool_)):
            raise TypeError('submit must be a boolean')
        if pending is not None:
            pending = self.sim._values(self.sim._env_ids(None), {'ctrl': pending})['ctrl']
        if submit:
            self.backend.write_data_to_sim()
        if pending is not None:
            self.backend.set_control(pending)
        for _ in range(substeps):
            self.backend.step()
        self.refresh()
