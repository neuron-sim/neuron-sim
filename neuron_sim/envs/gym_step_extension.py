"""GymBatch transitions backed by post-integration views; resets go through Sim.reset."""

import dataclasses
from copy import copy
from numbers import Integral

import numpy as np

from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, OptionsError, OutOfRangeError
from neuron_sim.ops.operator import Operator
from neuron_sim.envs.gym_batch import GymBatch, _after_step, _forward_reset_rows
from neuron_sim.runtime import plan
from neuron_sim.scene import Scene
from neuron_sim.sim import Sim, _options_tuple
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.io.state.batch_view_step.static import STATE_AXES

OPERATOR = Operator(
    name="gym_step_extension",
    summary="GymBatch steps and resets published through post-integration batch views with optional autoreset.",
    reference=(),
    kernel=(),
    static=(),
    host=("GymStep",),
    device_entry=None,
    status="chip",
    internal=False,
    standalone=True,
)


_REFUSED = ('autoreset', 'seed', 'reset_noise', 'action', 'action_width', 'reset_policy', 'decimation')
_UNSET = object()


def _host_copy(data):
    """``data`` with every writable array copied, so in-place row writes leave the given batch alone."""
    arrays = {item.name: getattr(data, item.name) for item in dataclasses.fields(data)}
    return data.replace(**{name: value.copy() for name, value in arrays.items()
                           if isinstance(value, np.ndarray) and value.flags.writeable})


def _views_attached(sim):
    """True when ``sim`` already publishes batch views (``views.enable`` or ``ns.sensors.Options(views=True)``)."""
    if sim._device == 'trn':
        return (views.__name__, 'refresh') in sim._model._tables
    return views.declared(sim._model) is not None


def _enable_views(sim):
    """Make ``sim`` publish batch views once; a Sim whose topics already declare step state must attach them.

    The views go next to other topics only through ``ns.sensors.Options(views=True)`` in the same
    ``options`` (or ``sim.attach``) call; ``views.enable`` refuses a Sim that declares anything already.
    """
    if _views_attached(sim):
        return
    if plan.declarations(sim._model):
        raise OptionsError('batch views must be attached with the other topics: add '
                           'ns.sensors.Options(views=True) to options (or to the same sim.attach call)')
    views.enable(sim)


def _with_views(source, options):
    """``options`` with ``ns.sensors.Options(views=True)`` added when other topics come with a new Sim or Scene.

    An unbuilt Scene with deformable bodies (``Scene.add_deformable``) counts as having topics: their
    Options are added only when the Scene is built. Nothing is added when no topic is given
    (``views.enable`` then serves) or when the source is a built Scene or a Sim. A sensors Options without ``views`` is refused: a sensor schedule and batch views cannot
    be attached together. ``options`` takes the forms Sim takes (None, one Options or a sequence).
    """
    options = _options_tuple(options)
    if isinstance(source, Sim) or (isinstance(source, Scene) and source.built):
        return options
    given = options + (tuple(source._options) if isinstance(source, Scene) else ())
    deformable = isinstance(source, Scene) and bool(source._deformables)
    if not given and not deformable:
        return options
    found = [option for option in given if getattr(option, 'topic', None) == 'sensors']
    if not found:
        from neuron_sim.sensors.solver import Options as SensorOptions

        return options + (SensorOptions(views=True),)
    if not all(getattr(option, 'views', False) for option in found):
        raise OptionsError('GymStep publishes batch views through the sensors topic: give '
                           'ns.sensors.Options(views=True); a sensor schedule cannot be attached with batch views')
    return options


class GymStep(GymBatch):
    """Use GymBatch's callback contract; edit the batch only through this adapter.

    Each published frame counts one step since that row's last reset. By
    default reset is explicit. With step(..., autoreset=True), observations
    and elapsed_steps reflect the new episodes on finished rows. The mask
    _final_observation selects their pre-reset results in final_observation
    and final_elapsed_steps. Rewards and both flags always describe the step.

    ``source``, ``nenv``, ``device`` (``"cpu"``, ``"simulator"`` or ``"trainium"``), ``options``, ``fields``,
    the callbacks and ``max_episode_steps`` are as in GymBatch. The steps are published as batch views.
    With other topics on a new Sim or an unbuilt Scene (deformable bodies of ``Scene.add_deformable``
    included), ``ns.sensors.Options(views=True)`` is added to ``options`` for them; a sensors Options without ``views`` is refused (a sensor schedule cannot be
    attached with batch views). A built Scene or a Sim whose topics declare step state must already
    carry ``ns.sensors.Options(views=True)``. The GymBatch arguments ``autoreset``,
    ``seed``, ``reset_noise``, ``reset_policy``, ``action``, ``action_width`` and ``decimation`` are refused:
    this adapter restarts rows only when ``step(..., autoreset=True)`` asks, adds no reset noise or reset
    policy, writes the action to ``ctrl`` and makes one physics step a step.

    Every restart, explicit or automatic, resets the rows as Sim.reset does on every device: attached
    topics get their reset values back, randomize records with ``on_reset`` are redrawn, the reset-stage
    terms run and the reset is counted. The restarted rows then run forward on their own
    (``Sim.forward`` with ``env_ids``), so their observation shows the derived fields (``xpos``, sensor
    readings, actuator forces) of the new state; the other rows keep theirs. A row may be named once per
    reset. On the host a failed reset or step leaves the batch and the reset counts as they were; on
    trainium, as in Sim.reset, rows already written are not undone.
    """

    def __init__(self, source, nenv=None, device=None, **kwargs):
        given = [name for name in _REFUSED if name in kwargs]
        if given:
            raise InvalidArgumentError(f'GymStep does not take {", ".join(given)}: it restarts rows only when '
                                       'step(..., autoreset=True) asks, adds no reset noise or reset policy, '
                                       'writes the action to ctrl and makes one physics step a step; use '
                                       'GymBatch for these')
        if 'options' in kwargs or isinstance(source, Scene):
            kwargs['options'] = _with_views(source, kwargs.get('options', ()))
        super().__init__(source, nenv, device, **kwargs)
        _enable_views(self.sim)

    def _frame(self, sim, expected_commit):
        snapshot = views.snapshot(sim)
        if not snapshot.ready.all() or not np.all(snapshot.committed == expected_commit):
            raise RuntimeError('incomplete Gym frame publication')
        state = sim.read(*(name for name in self._fields if name not in STATE_AXES))
        for name in self._fields:
            if name in STATE_AXES:
                state[name] = getattr(snapshot.data, name)
        if 'contact_geom' in state and 'geom_source' in sim._model.arrays:
            # Decomposed meshes: the publication holds piece ids; contacts are reported on the MJCF (source)
            # geoms, as sim.read and GymBatch report them.
            from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

            state['contact_geom'] = source_geoms(sim._model, state['contact_geom'])
        return state, snapshot

    def _rows(self, env_ids):
        """The rows of ``env_ids`` as an index array, in request order; each row at most once."""
        sim = self._open()
        if isinstance(env_ids, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in env_ids):
            raise InvalidTypeError('env_ids must be integers, not booleans')
        ids = sim._env_ids(env_ids, explain=True)
        if np.unique(ids).size != ids.size:
            raise InvalidArgumentError('env_ids must name each environment at most once; got duplicate ids')
        return ids

    def _check_request(self, ids, qpos, qvel, keyframe):
        """Refuse bad overrides or a bad keyframe as Sim.reset would, without resetting anything."""
        sim = self.sim
        sim._values(ids, {name: value for name, value in (('qpos', qpos), ('qvel', qvel)) if value is not None},
                    explain=True)
        if keyframe is not None:
            if isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral):
                raise InvalidTypeError('keyframe must be an integer index')
            if not 0 <= keyframe < sim._model.nkey:
                raise OutOfRangeError(f'keyframe out of range; the model has {sim._model.nkey} keyframes')

    def _reset(self, ids, previous, **overrides):
        """Reset rows ``ids`` of the live Sim as Sim.reset does and publish them as a new generation.

        ``previous`` is the batch-view snapshot the new generation and frame counters start from. The Sim
        itself is reset, not a copy, so a randomize redraw and the reset counts stay. On the host the batch
        and the reset counts are put back if the reset or its publication fails.
        """
        sim = self.sim
        selected = np.zeros(self.nenv, bool)
        selected[ids] = True
        if ids.size:
            generation, frame = previous.generation.copy(), previous.frame.copy()
            if np.any(generation[ids] == np.iinfo(np.int64).max):
                raise OverflowError('Gym generation exhausted')
            generation[ids] += 1
            frame[ids] = 0
            host = sim._device != 'trn'
            before = sim._data, sim.__dict__.get('_reset_counts', _UNSET)
            if host:
                sim._data = _host_copy(sim._data)
            try:
                # Restores attached-topic state, redraws randomize records and runs the reset-stage terms,
                # keeping each row's last publication until the new generation is published below.
                views.reset(sim, ids, **overrides)
                # The reset rows' derived fields follow their new state before they are published and read.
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
        state, snapshot = self._frame(sim, selected if ids.size else previous.committed)
        return self._observe(state), snapshot.frame.copy()

    def reset(self, env_ids=None, *, qpos=None, qvel=None, keyframe=None, seed=None):
        """Restart selected rows as Sim.reset does; overrides are rows in ``env_ids`` order.

        ``seed`` is refused: no noise is drawn. A row named twice is refused. An empty ``env_ids`` checks
        the overrides and changes nothing.
        """
        if seed is not None:
            raise InvalidArgumentError('GymStep.reset adds no reset noise, so it takes no seed; use GymBatch')
        ids = self._rows(env_ids)
        if not ids.size:
            self._check_request(ids, qpos, qvel, keyframe)
        overrides = {name: value for name, value in (('qpos', qpos), ('qvel', qvel), ('keyframe', keyframe))
                     if value is not None}
        obs, elapsed = self._reset(ids, views.snapshot(self.sim), **overrides)
        self._elapsed = elapsed
        return obs, {'elapsed_steps': elapsed.copy()}

    def step(self, action, *, autoreset=False):
        """Submit one float32 control batch and publish one Gym transition.

        Raises InvalidArgumentError (also a ValueError) when the batch is closed.
        """
        live = self._open()
        # The action is checked first (as sim.write checks it), so a refused action changes nothing.
        live._values(live._env_ids(None), {'ctrl': action}, explain=True)
        # The binds a step makes first (a cable binds restored rows with this Sim's controls, and rows that stepped
        # since their bind) go through the topic handles, which work on the live Sim: make them there, before the
        # copy, so the staged step starts from them as sim.step does.
        for hook in live._before_step_hooks():
            hook.before_step()
        staged = copy(live)
        if staged._device == 'trn':
            data = views._copy_fields(staged, ('ctrl',))
            staged._data = data.replace(
                tensors={name: batches.copy() for name, batches in data.tensors.items()},
                spare={key: copy(value) if isinstance(value, dict) else value for key, value in data.spare.items()},
                workspaces={key: (program, slots.copy()) for key, (program, slots) in data.workspaces.items()},
            )
        else:
            staged._data = staged._data.replace(ctrl=staged._data.ctrl.copy())
        staged.write(ctrl=action)
        staged.step()
        state, snapshot = self._frame(staged, True)
        elapsed = snapshot.frame.copy()
        obs = self._observe(state)
        reward = self._vector(state, self._reward, 'reward', np.float32, 'iuf')
        terminated = self._vector(state, self._terminated, 'terminated', np.bool_, 'b')
        truncated = np.zeros(self.nenv, bool) if self._limit is None else elapsed >= self._limit
        done = terminated | truncated
        info = {'_final_observation': done, 'final_observation': obs.copy(), 'final_elapsed_steps': elapsed.copy()}
        before = self.sim._data, self._elapsed, self.sim.__dict__.get('_last_run', _UNSET)
        self.sim._data, self._elapsed = staged._data, elapsed
        # The step ran on the staged copy; carry its launcher record back so sim.last_run() describes it.
        self.sim._last_run = staged.__dict__.get('_last_run')
        deformables = None if self.scene is None else self.scene._deformables
        # A Scene's deformable bodies, or a Sim source with a free cable (the cable topic attached).
        stepwise = (bool(deformables) and deformables.stepwise) or 'cable' in self.sim._solvers
        if stepwise or (autoreset and done.any()):
            try:
                if stepwise:
                    # The host work a deformable body needs after every step (a cable binds its next frame),
                    # on the live Sim: the staged copy's sim.step runs the topic handles of the live Sim.
                    _after_step(self.sim, self.scene)
                if autoreset and done.any():
                    obs, elapsed = self._reset(np.flatnonzero(done), snapshot)
            except BaseException:
                if staged._device != 'trn':
                    self.sim._data, self._elapsed = before[:2]
                    if before[2] is _UNSET:
                        self.sim.__dict__.pop('_last_run', None)
                    else:
                        self.sim._last_run = before[2]
                raise
            self._elapsed = elapsed
        info['elapsed_steps'] = elapsed.copy()
        return obs, reward, terminated, truncated, info
