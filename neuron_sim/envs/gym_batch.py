"""Gymnasium-style batch transitions over the public Sim interface.

``GymBatch`` turns one Sim into a batch of reinforcement-learning environments: ``reset`` and ``step``
return NumPy arrays with the environment axis first, the action and observation spaces are plain
``Space`` tuples (no gym package needed), finished rows can restart on their own (``autoreset``) and
reset noise is drawn from a seeded generator.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Integral, Real
from typing import Any, NamedTuple

import numpy as np

from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, ShapeError
from neuron_sim.scene import Scene
from neuron_sim.sim import Sim, _options_tuple, device_code, device_label
from neuron_sim.types import JointType

__all__ = ["GymBatch", "Space"]


class Space(NamedTuple):
    """Shape, dtype and bounds of observations or actions; no gym package needed.

    Attributes
    ----------
    shape : tuple of int
        The array shape.
    dtype : numpy.dtype
        The array dtype.
    low, high : numpy.ndarray
        Read-only element bounds with shape ``shape``; ``-inf`` and ``inf`` where a value is unbounded.
    """

    shape: tuple[int, ...]
    dtype: np.dtype
    low: np.ndarray
    high: np.ndarray


def _space(low, high, dtype):
    """A Space with read-only copies of the bounds."""
    low = np.array(low, dtype=dtype)
    high = np.array(high, dtype=dtype)
    low.flags.writeable = False
    high.flags.writeable = False
    return Space(tuple(int(size) for size in low.shape), np.dtype(dtype), low, high)


def _unbounded(shape, dtype):
    """A Space of the given shape and dtype whose bounds are the widest values of the dtype."""
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return _space(np.full(shape, info.min), np.full(shape, info.max), dtype)
    if dtype.kind == "b":
        return _space(np.zeros(shape, bool), np.ones(shape, bool), dtype)
    return _space(np.full(shape, -np.inf), np.full(shape, np.inf), dtype)


def _forward_reset_rows(sim, env_ids):
    """Recompute the derived fields of the rows a reset just put back; every other row keeps its stored bytes.

    ``xpos``, sensor readings, actuator forces and the other fields a forward computes then describe the
    rows' new state, so an observation made after a reset or an autoreset sees them (``Sim.forward`` with
    ``env_ids``). The copies and launches are added to ``sim.accounting()`` like those of the reset itself,
    and ``sim.last_run()`` keeps describing the last step. A row given twice is recomputed once; no rows do
    nothing.
    """
    ids = np.unique(sim._env_ids(env_ids, explain=True))
    if ids.size:
        sim._forward_rows(ids, record=False)


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise InvalidTypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise InvalidArgumentError(f"{name} must be a positive integer")
    return int(value)


def _env_count(value):
    """``nenv`` checked as Sim checks it: a nonnegative integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise InvalidTypeError(f"nenv must be a nonnegative integer, got {value!r}")
    if value < 0:
        raise InvalidArgumentError(f"nenv must be a nonnegative integer, got {value!r}")
    return int(value)


def _field_names(fields):
    """``fields`` as a tuple of field names; a single string or a non-sequence is refused."""
    if isinstance(fields, (str, bytes)):
        raise InvalidTypeError(f"fields must be a sequence of field names such as ('qpos', 'qvel'), not the "
                               f"single string {fields!r}")
    try:
        names = tuple(fields)
    except TypeError:
        raise InvalidTypeError(f"fields must be a sequence of field names, got {type(fields).__name__}") from None
    bad = [name for name in names if not isinstance(name, str)]
    if bad:
        raise InvalidTypeError(f"fields must hold field names (str), got {bad[0]!r}")
    return names


def _generator(seed):
    """``numpy.random.default_rng(seed)``, with numpy's refusals naming ``seed``."""
    try:
        return np.random.default_rng(seed)
    except TypeError as error:
        raise InvalidTypeError(f"seed must be a nonnegative integer, a numpy.random.SeedSequence or None, got "
                               f"{seed!r}: {error}") from None
    except ValueError as error:
        raise InvalidArgumentError(f"seed must be a nonnegative integer, a numpy.random.SeedSequence or None, "
                                   f"got {seed!r}: {error}") from None


_ADVANCED = "has not advanced"  # the cable frame owner's message when no step ran since the last bind


def _after_step(sim: Sim, scene: Scene | None) -> None:
    """The host work a deformable body needs between steps, done right after a step.

    With a Scene whose deformable bodies need it (``DeformableSet.stepwise``: a cable not tied to rigid
    bodies), their ``after_step`` runs. Otherwise, when ``sim`` has the cable topic attached (a Sim built
    from a Scene, or a Sim made with ``ns.cable.Options``), the next cable frame is bound with
    ``sim.solver('cable').write()``. The next ``sim.step`` would bind it from the last commit as well, on every
    device, which is what ``Scene.step`` relies on; ``GymStep`` steps a copy of the Sim whose topic handles work
    on the live Sim, so the frame is bound here, on the live Sim. A cable tied to rigid bodies is advanced by the
    cable-rigid link, which does not attach the cable topic, so nothing is done for it.

    Parameters
    ----------
    sim : Sim
        The simulation that just stepped.
    scene : Scene or None
        The Scene the adapter was given, if any.
    """
    deformables = None if scene is None else scene._deformables
    if deformables and deformables.stepwise:
        deformables.after_step(sim)
    elif "cable" in sim._solvers:
        try:
            sim.solver("cable").write()
        except RuntimeError as error:
            if _ADVANCED not in str(error):
                raise


class GymBatch:
    """A batch of ``nenv`` reinforcement-learning environments over one Sim, environments on axis zero.

    Callbacks take a shared snapshot dict of ``fields`` after reset or stepping; treat it as read-only.
    Observation defaults to concatenated qpos and qvel (then ``fields`` must include both) and must return an
    ndarray with leading size nenv.
    Reward and termination default to zero and false, and must return real and boolean ``(nenv,)``
    arrays. Info contains a copy of the per-environment int64 ``elapsed_steps`` counters. By default
    finished rows keep stepping until they are reset explicitly; ``autoreset=True`` restarts them inside
    ``step``.

    Example: a fixed-base arm held by position servos, driven by joint targets, restarting by itself. The
    scene is built first, so the arm's dof count is known; ``GymBatch(scene, nenv=64, device="cpu", ...,
    action_width=lambda: arm.n_dofs)`` builds it for you and reads the width after the build::

        import numpy as np
        import neuron_sim as ns
        from neuron_sim.envs.gym_batch import GymBatch

        scene = ns.Scene()
        scene.add_plane()
        arm = scene.add_robot(ns.asset("arm"), pos=(0, 0, 0.15), world=False, fixed_base=True, kp=50.0, kv=5.0)
        sim = scene.build(nenv=64, device="cpu")
        env = GymBatch(sim, action=arm.control_dofs_position, action_width=arm.n_dofs,
                       reward=lambda state: -np.square(state["qvel"]).sum(axis=1),
                       max_episode_steps=500, autoreset=True, seed=0, reset_noise=0.05)
        obs, info = env.reset()
        for _ in range(10_000):
            targets = policy(obs)                       # (64, arm.n_dofs) joint targets
            obs, reward, terminated, truncated, info = env.step(targets)
            # rows that finished were restarted; their last observation is info["final_observation"]
        env.close()

    Parameters
    ----------
    source : str, path-like, mujoco.MjModel, Model, ns.Scene or Sim
        What to simulate. A model file path, MJCF text, ``mujoco.MjModel`` or engine ``Model`` makes a new
        Sim with ``nenv``, ``device`` and ``options``. An ``ns.Scene`` that is not built yet receives
        ``options`` (``Scene.add_options``) and is built with ``nenv`` and ``device``; if that build fails,
        the Scene is left with the Options it had before, so the same call can be retried. A built Scene,
        or a Sim, is used as it is: then ``options`` must be empty and ``nenv`` and ``device`` left out or
        equal to the Sim's.
    nenv : int, optional
        Number of environments; 1 when a new Sim is made and it is left out.
    device : str, optional
        ``"cpu"`` (the default when a new Sim is made), ``"simulator"`` or ``"trainium"``.
    options : Options, sequence of Options or None, optional
        Topic Options for a new Sim or an unbuilt Scene, in the forms Sim takes.
    fields : sequence of str, optional
        Batch fields read after every reset and step and handed to the callbacks. Without ``observation``
        they must include ``qpos`` and ``qvel``, the default observation.
    observation, reward, terminated : callable, optional
        Functions of the field snapshot dict (see above).
    max_episode_steps : int, optional
        Truncation is true at and beyond this many steps since a row's reset; ``None`` disables it.
    autoreset : bool, optional
        Restart rows that are terminated or truncated at the end of ``step`` (see :meth:`step`).
    seed : int or numpy.random.SeedSequence, optional
        Seed of the generator behind ``reset_noise`` (:attr:`rng`).
    reset_noise : float, optional
        Half width of the uniform noise added on reset to the positions of hinge and slide joints and to
        every velocity. Zero (the default) adds none.
    action : callable, optional
        Receives the ``(nenv, action_width)`` action of :meth:`step`, cast to the Sim dtype, and writes
        controls, for example ``entity.control_dofs_position``. Without it the action is the raw ``ctrl``
        batch, of width ``nu``.
    action_width : int or callable, optional
        Width of the action given to ``action``; required with it. A callable without arguments is called
        once the Sim exists, for widths that need a built scene (``lambda: arm.n_dofs``).

    Raises
    ------
    InvalidArgumentError
        A built Scene or Sim was given with ``options``, or with an ``nenv`` or ``device`` that is not its
        own; ``nenv`` is negative; ``seed`` is a negative integer; ``max_episode_steps``, ``reset_noise`` or
        ``action_width`` has a wrong value; ``fields`` lack ``qpos`` or ``qvel`` and no ``observation`` is given
        (also a ValueError).
    InvalidTypeError
        An argument has the wrong type (also a TypeError): ``nenv``, ``options``, ``fields`` (a sequence
        of str, not one str), a callback that is not callable, or ``seed``.
    DeviceError
        Unknown device (also a ValueError).

    Notes
    -----
    On trainium every ``step`` and ``reset`` reads ``fields`` back to the host for the callbacks, so keep
    ``fields`` to what the callbacks need. Physics stays on the device between steps.

    Every reset, explicit or automatic, runs the reset rows forward on their own (``Sim.forward`` with
    ``env_ids``) before the observation is made, so derived fields such as ``xpos``, ``sensordata`` and
    ``actuator_force`` describe a restarted row's new state; every other row keeps its stored bytes. That
    forward is added to ``sim.accounting()`` like the reset itself, and ``sim.last_run()`` keeps describing
    the last step.

    A free cable (the cable topic, not tied to rigid bodies) binds its next frame after every ``step``, whether
    the source is the Scene or the Sim it built; it steps as with ``Scene.step``.
    """

    def __init__(self, source: Any, nenv: int | None = None, device: str | None = None, *,
                 options: Sequence[Any] = (), fields: Sequence[str] = ("qpos", "qvel", "ctrl"),
                 observation: Callable[[dict], Any] | None = None, reward: Callable[[dict], Any] | None = None,
                 terminated: Callable[[dict], Any] | None = None, max_episode_steps: int | None = None,
                 autoreset: bool = False, seed: Any = None, reset_noise: float = 0.0,
                 action: Callable[[np.ndarray], Any] | None = None,
                 action_width: int | Callable[[], int] | None = None) -> None:
        if max_episode_steps is not None:
            if isinstance(max_episode_steps, (bool, np.bool_)) or not isinstance(max_episode_steps, Integral):
                raise InvalidTypeError("max_episode_steps must be an integer or None")
            if max_episode_steps <= 0:
                raise InvalidArgumentError("max_episode_steps must be positive")
        if isinstance(reset_noise, (bool, np.bool_)) or not isinstance(reset_noise, Real):
            raise InvalidTypeError("reset_noise must be a real number")
        if not math.isfinite(reset_noise) or reset_noise < 0:
            raise InvalidArgumentError("reset_noise must be a finite nonnegative number")
        if action is not None and not callable(action):
            raise InvalidTypeError("action must be a callable that writes the controls, or None")
        if action is not None and action_width is None:
            raise InvalidArgumentError("action_width is required with an action callable: the width of the "
                                       "action array it receives")
        if action_width is not None and not callable(action_width):
            action_width = _positive_int(action_width, "action_width")
        for name, callback in (("observation", observation), ("reward", reward), ("terminated", terminated)):
            if callback is not None and not callable(callback):
                raise InvalidTypeError(f"{name} must be a callable of the field snapshot dict, or None; got "
                                       f"{type(callback).__name__}")
        options = _options_tuple(options)
        fields = _field_names(fields)
        if nenv is not None:
            nenv = _env_count(nenv)
        if device is not None:
            device_code(device)              # an unknown device is refused before the source is touched
        rng = _generator(seed)
        if observation is None and not {"qpos", "qvel"} <= set(fields):
            raise InvalidArgumentError("the default observation is qpos and qvel; add them to fields or give "
                                       "observation=")

        self.scene = source if isinstance(source, Scene) else None
        if isinstance(source, Scene) and not source.built:
            # The Options go into the caller's Scene only for a build that succeeds: a failed build puts the
            # Scene's Options list back, so a retry with the same options does not see them twice.
            previous = list(source._options)
            try:
                if options:
                    source.add_options(*options)
                self.sim = source.build(1 if nenv is None else nenv, "cpu" if device is None else device)
            except BaseException:
                source._options[:] = previous
                raise
        elif isinstance(source, (Scene, Sim)):
            what = "scene" if isinstance(source, Scene) else "Sim"
            sim = source.sim if isinstance(source, Scene) else source
            if options:
                raise InvalidArgumentError(f"options cannot be given with a built {what}; attach them with "
                                           "sim.attach, or pass a Scene that is not built yet")
            if nenv is not None and nenv != sim.nenv:
                raise InvalidArgumentError(f"nenv={nenv!r} does not match the {what}, which has {sim.nenv} "
                                           "environments; leave nenv out")
            if device is not None and device_code(device) != sim._device:
                raise InvalidArgumentError(f"device {device!r} does not match the {what}, which runs on "
                                           f"{sim.device!r}; leave device out")
            self.sim = sim
        else:
            self.sim = Sim(source, nenv=1 if nenv is None else nenv, device="cpu" if device is None else device,
                           options=options)

        if callable(action_width):
            action_width = _positive_int(action_width(), "action_width")
        model = self.sim._model
        self.nenv = self.sim.nenv
        nu = int(model.nu)
        if action is None and action_width is not None and action_width != nu:
            raise InvalidArgumentError(f"action_width is {action_width} but the action is ctrl, of width {nu}; "
                                       "action_width goes with an action callable")
        self.action_width = nu if action is None else action_width
        self._action = action
        self._elapsed = np.zeros(self.nenv, dtype=np.int64)
        self._limit = max_episode_steps
        self._fields = tuple(fields)
        self._observation = observation
        self._reward = reward
        self._terminated = terminated
        self._autoreset = bool(autoreset)
        self._noise = float(reset_noise)
        self._rng = rng
        types = np.asarray(model.jnt_type).reshape(-1)
        moving = np.isin(types, (JointType.HINGE, JointType.SLIDE))
        self._noise_columns = np.asarray(model.jnt_qposadr, dtype=np.intp).reshape(-1)[moving]

        dtype = self.sim.dtype
        low = np.full(self.action_width, -np.inf)
        high = np.full(self.action_width, np.inf)
        if action is None and nu:
            limited = np.asarray(model.actuator_ctrllimited).reshape(-1).astype(bool)
            bounds = np.asarray(model.actuator_ctrlrange, dtype=np.float64).reshape(nu, 2)
            low[limited], high[limited] = bounds[limited, 0], bounds[limited, 1]
        self._single_action_space = _space(low, high, dtype)
        self._action_space = _space(np.tile(low, (self.nenv, 1)), np.tile(high, (self.nenv, 1)), dtype)
        self._single_observation_space = None
        self._observation_space = None

    # ------------------------------------------------------------------------------------------- spaces

    @property
    def rng(self) -> np.random.Generator:
        """The generator that draws reset noise; ``reset(seed=...)`` replaces it."""
        return self._rng

    @property
    def single_action_space(self) -> Space:
        """Action of one environment: shape ``(action_width,)``, the Sim dtype.

        Bounds are the control ranges of limited actuators, ``-inf``/``inf`` elsewhere and everywhere when
        an ``action`` callable is used.
        """
        return self._single_action_space

    @property
    def action_space(self) -> Space:
        """Action of the batch: shape ``(nenv, action_width)``, bounds as :attr:`single_action_space`."""
        return self._action_space

    @property
    def single_observation_space(self) -> Space:
        """Observation of one environment, unbounded (``-inf``/``inf``, or the integer limits).

        Shape and dtype come from one observation of the current state, made on first access; a bad
        ``observation`` callback raises here or at the first ``reset`` or ``step``.
        """
        if self._single_observation_space is None:
            self._observation_spaces()
        return self._single_observation_space

    @property
    def observation_space(self) -> Space:
        """Observation of the batch: shape ``(nenv, ...)``, unbounded; made on first access."""
        if self._observation_space is None:
            self._observation_spaces()
        return self._observation_space

    def _observation_spaces(self):
        sim = self._open()
        obs = self._observe(sim.read(*self._fields))
        self._single_observation_space = _unbounded(obs.shape[1:], obs.dtype)
        self._observation_space = _unbounded(obs.shape, obs.dtype)

    # ------------------------------------------------------------------------------------------ helpers

    def _open(self):
        if self.sim is None:
            raise InvalidArgumentError("this GymBatch is closed")
        return self.sim

    def _observe(self, state):
        if self._observation is None:
            return np.concatenate((state["qpos"], state["qvel"]), axis=1)
        result = np.asarray(self._observation(state))
        if result.shape[:1] != (self.nenv,):
            raise ShapeError("observation must have leading dimension nenv")
        return result.copy()

    def _vector(self, state, callback, name, dtype, kinds):
        if callback is None:
            return np.zeros(self.nenv, dtype=dtype)
        result = np.asarray(callback(state))
        if result.shape != (self.nenv,):
            raise ShapeError(f"{name} must have shape ({self.nenv},)")
        if result.dtype.kind not in kinds:
            raise InvalidTypeError(f"invalid {name} dtype: {result.dtype}")
        return result.astype(dtype)

    def _noisy(self, env_ids, qpos, qvel, keyframe):
        """The qpos and qvel overrides with reset noise, for the rows of ``env_ids``.

        Overrides given by the caller are kept. A keyframe that is not a valid index leaves the overrides
        alone, so the reset reports it.
        """
        if self._noise <= 0 or (qpos is not None and qvel is not None):
            return qpos, qvel
        sim = self.sim
        model = sim._model
        if keyframe is not None and (isinstance(keyframe, (bool, np.bool_)) or not isinstance(keyframe, Integral)
                                     or not 0 <= keyframe < int(model.nkey)):
            return qpos, qvel
        n = len(sim._env_ids(env_ids, explain=True))
        noise, dtype = self._noise, sim.dtype
        if qpos is None:
            base = model.qpos0 if keyframe is None else model.key_qpos[keyframe]
            qpos = np.tile(np.asarray(base, dtype=np.float64).reshape(-1), (n, 1))
            qpos[:, self._noise_columns] += self._rng.uniform(-noise, noise, (n, self._noise_columns.size))
            qpos = qpos.astype(dtype)
        if qvel is None:
            nv = int(model.nv)
            base = np.zeros(nv) if keyframe is None else np.asarray(model.key_qvel[keyframe], np.float64)
            qvel = (base.reshape(-1) + self._rng.uniform(-noise, noise, (n, nv))).astype(dtype)
        return qpos, qvel

    def _restart(self, env_ids, qpos=None, qvel=None, keyframe=None):
        """Reset rows (with noise) and zero their counters; return the full observation."""
        qpos, qvel = self._noisy(env_ids, qpos, qvel, keyframe)
        # Sim.reset on every device: on trainium it writes the resident batch through the device adapter,
        # and like on cpu it restores the reset values of attached topics, redraws randomize records with
        # on_reset, runs the reset-stage terms and counts the reset.
        self.sim.reset(env_ids, qpos=qpos, qvel=qvel, keyframe=keyframe)
        # The reset rows' derived fields (xpos, sensordata, actuator forces, ...) follow their new state; the
        # other rows keep theirs.
        _forward_reset_rows(self.sim, env_ids)
        ids = slice(None) if env_ids is None else np.asarray(env_ids, dtype=np.intp)
        self._elapsed[ids] = 0
        return self._observe(self.sim.read(*self._fields))

    # ------------------------------------------------------------------------------------- reset, step

    def reset(self, env_ids: Sequence[int] | None = None, *, qpos: np.ndarray | None = None,
              qvel: np.ndarray | None = None, keyframe: int | None = None,
              seed: Any = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Reset all or selected rows as in Sim.reset; return the full ``(obs, info)``.

        Overrides are arrays of the Sim dtype (float32 by default) in ``env_ids`` order. Only the selected
        rows start a new episode, including when resetting to a nonzero keyframe. The reset rows then run
        forward on their own, so their derived fields (``xpos``, sensor readings, forces) are those of the new
        state; the other rows do not change.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Rows to reset; all by default.
        qpos, qvel : numpy.ndarray, optional
            Start positions ``(len(env_ids), nq)`` and velocities ``(len(env_ids), nv)``. When given, no
            reset noise is added to them.
        keyframe : int, optional
            Index of a model keyframe to start from; the noise is added around it.
        seed : int or numpy.random.SeedSequence, optional
            Replace :attr:`rng` with ``numpy.random.default_rng(seed)`` before drawing the noise, so the
            same seed gives the same start states. A refused seed leaves :attr:`rng` and the batch alone.

        Returns
        -------
        obs : numpy.ndarray
            Observation of every row, ``(nenv, ...)``.
        info : dict
            ``elapsed_steps``: int64 ``(nenv,)`` steps since each row's reset.

        Raises
        ------
        InvalidArgumentError
            The batch is closed, or ``seed`` is a negative integer (also a ValueError). Errors of
            ``Sim.reset`` pass through.
        InvalidTypeError
            ``seed`` has the wrong type (also a TypeError).
        """
        self._open()
        if seed is not None:
            self._rng = _generator(seed)
        obs = self._restart(env_ids, qpos, qvel, keyframe)
        return obs, {"elapsed_steps": self._elapsed.copy()}

    def step(self, action: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Apply one action batch and step once.

        Parameters
        ----------
        action : array-like
            ``(nenv, action_width)``, cast to the Sim dtype. Without an ``action`` callable it is written to
            ``ctrl``; with one it is handed to the callable.

        Returns
        -------
        obs : numpy.ndarray
            Observation of every row, ``(nenv, ...)``; with autoreset, rows that finished show their new
            episode.
        reward : numpy.ndarray
            float32 ``(nenv,)``.
        terminated, truncated : numpy.ndarray
            bool ``(nenv,)``. Truncation is true at and beyond ``max_episode_steps`` (``None`` disables it).
        info : dict
            ``elapsed_steps``: int64 ``(nenv,)`` steps since each row's reset. With ``autoreset=True`` also
            ``final_observation`` (the observation of this step before any restart), ``final_elapsed_steps``
            (the counters before any restart) and ``autoreset`` (bool ``(nenv,)``, the rows restarted).

        Raises
        ------
        InvalidArgumentError
            The batch is closed (also a ValueError). With autoreset, errors of ``Sim.reset`` pass through:
            a randomize record drawn ``on_reset`` whose new episode is out of range raises here, before any
            row is reset.
        ShapeError
            The action or a callback result has the wrong shape (also a ValueError).
        InvalidTypeError
            A callback result has the wrong dtype (also a TypeError).

        Notes
        -----
        Without autoreset all rows keep advancing until they are reset explicitly. With it, terminated or
        truncated rows are reset at the end of the step (with reset noise) and run forward on their own, so
        their new observation shows the derived fields of the new episode's start; reward and both flags still
        describe the step that ended them.
        """
        sim = self._open()
        action = np.asarray(action, dtype=sim.dtype)
        if self._action is None:
            sim.write(ctrl=action)
        else:
            shape = (self.nenv, self.action_width)
            if action.shape != shape:
                raise ShapeError(f"action must have shape {shape}, got {action.shape}")
            self._action(action)
        sim.step()
        # The host work a deformable body needs between steps (a cable binds its next frame), right after the
        # step. Also for a Sim source with a free cable.
        _after_step(sim, self.scene)
        self._elapsed += 1
        state = sim.read(*self._fields)
        obs = self._observe(state)
        reward = self._vector(state, self._reward, "reward", np.float32, "iuf")
        terminated = self._vector(state, self._terminated, "terminated", np.bool_, "b")
        truncated = np.zeros(self.nenv, dtype=bool) if self._limit is None else self._elapsed >= self._limit
        if not self._autoreset:
            return obs, reward, terminated, truncated, {"elapsed_steps": self._elapsed.copy()}
        done = terminated | truncated
        info = {"final_observation": obs.copy(), "final_elapsed_steps": self._elapsed.copy(),
                "autoreset": done.copy()}
        if done.any():
            rows = np.flatnonzero(done)
            restarted = self._restart(rows)
            obs = obs.copy()
            obs[rows] = restarted[rows]
        info["elapsed_steps"] = self._elapsed.copy()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------------------------------ closing

    @property
    def closed(self) -> bool:
        """True after :meth:`close`."""
        return self.sim is None

    def close(self) -> None:
        """Drop the references to the Sim and the Scene; ``reset`` and ``step`` raise afterwards.

        A Sim or Scene passed in by the caller stays usable through the caller's own reference.
        """
        self.sim = None
        self.scene = None

    def __enter__(self) -> GymBatch:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        if self.sim is None:
            return f"GymBatch(nenv={self.nenv}, closed)"
        return (f"GymBatch(nenv={self.nenv}, device={device_label(self.sim._device)!r}, "
                f"action_width={self.action_width}, autoreset={self._autoreset})")
