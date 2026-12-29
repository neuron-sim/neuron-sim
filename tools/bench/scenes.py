"""The scenes both benchmark scripts run, with their solver settings, start states and random actions.

Every scene moves on every step: random joint forces or random controls are drawn for each step, and the
start states are spread around the model's rest pose. A held pose would let the solver idle and overstate
speed.

Each scene names a model that ships with the package (``neuron_sim.assets``), the MuJoCo options it
overrides, whether island discovery is turned off, and the kind of action:

- ``joint_force``: a generalized force in ``qfrc_applied``, uniform in ``[-scale, scale]`` on every degree
  of freedom of a hinge, slide or ball joint. Free joints get no force, unless ``push_free`` is set: then
  the three translational degrees of freedom of each free joint get one too (for a model made only of
  free bodies).
- ``ctrl``: a control in ``ctrl``, uniform over the fraction ``scale`` of each actuator's control range,
  around the range's centre. Actuators without a range use ``[-1, 1]``.
"""

from dataclasses import dataclass
from types import MappingProxyType

import mujoco
import numpy as np

from neuron_sim import assets

__all__ = [
    "SCENES",
    "SPREAD",
    "START_STATES",
    "Scene",
    "action_field",
    "action_width",
    "actions",
    "initial_states",
    "load",
    "names",
    "parse_names",
    "sampler",
    "used_options",
]

# Standard deviation of the start-state spread: radians or metres on joint positions, and per second on
# velocities.
SPREAD = 0.05
# Distinct start states per scene, tiled over the environments of a run.
START_STATES = 16

_SOLVERS = MappingProxyType({
    "newton": mujoco.mjtSolver.mjSOL_NEWTON.value,
    "cg": mujoco.mjtSolver.mjSOL_CG.value,
    "pgs": mujoco.mjtSolver.mjSOL_PGS.value,
})
_SOLVER_NAMES = MappingProxyType({value: name for name, value in _SOLVERS.items()})
_ISLAND = mujoco.mjtDisableBit.mjDSBL_ISLAND.value
_FREE = mujoco.mjtJoint.mjJNT_FREE.value
_BALL = mujoco.mjtJoint.mjJNT_BALL.value
_ACTIONS = MappingProxyType({"joint_force": "qfrc_applied", "ctrl": "ctrl"})


@dataclass(frozen=True)
class Scene:
    """One benchmark scene.

    ``options`` maps MuJoCo option names (``iterations``, ``ls_iterations``, ``tolerance``, ``solver``) to
    the values that replace the model's own; ``solver`` is ``"newton"``, ``"cg"`` or ``"pgs"``. ``islands``
    False turns island discovery off and None keeps the model's flag. ``keyframe`` starts from that
    keyframe's pose instead of the model's rest pose.
    """

    name: str
    asset: str
    options: MappingProxyType
    islands: bool | None
    action: str
    scale: float
    summary: str
    push_free: bool = False
    keyframe: int | None = None


def _scene(name, asset, action, scale, summary, *, options=None, islands=None, push_free=False, keyframe=None):
    if action not in _ACTIONS:
        raise ValueError(f"{name}: action must be one of {', '.join(_ACTIONS)}")
    return Scene(name=name, asset=asset, options=MappingProxyType(dict(options or {})), islands=islands,
                 action=action, scale=float(scale), summary=summary, push_free=push_free, keyframe=keyframe)


_TABLE = (
    _scene("humanoid_training", "humanoid", "joint_force", 20.0,
           "Humanoid, Newton solver with 8 fixed iterations: a training setting.",
           options=dict(solver="newton", iterations=8, ls_iterations=4, tolerance=0.0), islands=False),
    _scene("humanoid_fall", "humanoid", "joint_force", 50.0,
           "Humanoid falling under random joint forces: Newton, up to 10 iterations, tolerance 1e-5.",
           options=dict(solver="newton", iterations=10, ls_iterations=20, tolerance=1e-5), islands=False),
    _scene("humanoid_native", "humanoid", "joint_force", 20.0,
           "Humanoid with the model's own options (1 iteration, 4 line-search steps).",
           islands=None),
    _scene("quadruped", "quadruped", "ctrl", 1.0,
           "Quadruped on a height field from its standing pose, random controls, the model's own options.",
           islands=None, keyframe=0),
    _scene("arm", "arm", "ctrl", 1.0,
           "Hand with 24 actuators and a free ball, random controls, the model's own options.",
           islands=None),
    _scene("boxstack", "boxstack", "joint_force", 2.0,
           "Four boxes in contact, pushed by random forces: Newton, 50 iterations, tolerance 1e-10.",
           islands=False, push_free=True),
)

SCENES = MappingProxyType({scene.name: scene for scene in _TABLE})


def names():
    """Return the scene names in table order."""
    return tuple(SCENES)


def parse_names(text):
    """Parse a comma list of scene names, or ``"all"`` for every scene. Raises ValueError for an unknown name."""
    if str(text).strip() == "all":
        return list(SCENES)
    items = [item.strip() for item in str(text).split(",")]
    if any(not item for item in items):
        raise ValueError(f"expected a comma list of scene names, got {text!r}")
    unknown = [item for item in items if item not in SCENES]
    if unknown:
        raise ValueError(f"unknown scene {unknown[0]!r}; available: {', '.join(SCENES)}")
    return items


def _get(scene):
    if isinstance(scene, Scene):
        return scene
    try:
        return SCENES[scene]
    except KeyError:
        raise ValueError(f"unknown scene {scene!r}; available: {', '.join(SCENES)}") from None


def load(scene):
    """Return the scene's ``mujoco.MjModel`` with the scene's options applied."""
    scene = _get(scene)
    model = mujoco.MjModel.from_xml_path(str(assets.path(scene.asset)))
    for name, value in scene.options.items():
        if name == "solver":
            if value not in _SOLVERS:
                raise ValueError(f"{scene.name}: unknown solver {value!r}; expected one of {', '.join(_SOLVERS)}")
            value = _SOLVERS[value]
        if not hasattr(model.opt, name):
            raise ValueError(f"{scene.name}: {name!r} is not a MuJoCo option")
        setattr(model.opt, name, value)
    if scene.islands is False:
        model.opt.disableflags |= _ISLAND
    elif scene.islands is True:
        model.opt.disableflags &= ~_ISLAND
    if scene.action == "ctrl" and model.nu == 0:
        raise ValueError(f"{scene.name}: the model has no actuators; use joint_force")
    if scene.keyframe is not None and not 0 <= scene.keyframe < model.nkey:
        raise ValueError(f"{scene.name}: keyframe {scene.keyframe} out of range; the model has {model.nkey}")
    return model


def used_options(model):
    """Return the solver settings a loaded model actually uses, for the report."""
    opt = model.opt
    return {
        "timestep": float(opt.timestep),
        "solver": _SOLVER_NAMES.get(int(opt.solver), int(opt.solver)),
        "iterations": int(opt.iterations),
        "ls_iterations": int(opt.ls_iterations),
        "tolerance": float(opt.tolerance),
        "islands": not (int(opt.disableflags) & _ISLAND),
    }


def initial_states(model, count, seed, scene=None):
    """Return ``count`` start states, shape ``(count, nq + nv)``, float64: positions then velocities.

    Positions start from the rest pose (or the scene's keyframe). Every hinge and slide joint gets normal
    noise with standard deviation ``SPREAD``; every ball joint gets the same noise on its quaternion, which
    is then normalised. Free joints keep their pose. Velocities are normal noise with standard deviation
    ``SPREAD`` on every degree of freedom. The same seed gives the same states.
    """
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    rng = np.random.default_rng(seed)
    keyframe = None if scene is None else _get(scene).keyframe
    pose = model.qpos0 if keyframe is None else model.key_qpos[keyframe]
    qpos = np.tile(np.asarray(pose, dtype=np.float64).reshape(1, model.nq), (count, 1))
    for joint in range(model.njnt):
        kind, address = int(model.jnt_type[joint]), int(model.jnt_qposadr[joint])
        if kind == _FREE:
            continue
        if kind == _BALL:
            quat = qpos[:, address:address + 4] + rng.normal(0.0, SPREAD, (count, 4))
            qpos[:, address:address + 4] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        else:
            qpos[:, address] += rng.normal(0.0, SPREAD, count)
    qvel = rng.normal(0.0, SPREAD, (count, model.nv))
    return np.concatenate([qpos, qvel], axis=1)


def action_field(scene):
    """Return the writable field the scene's actions go to: ``"qfrc_applied"`` or ``"ctrl"``."""
    return _ACTIONS[_get(scene).action]


def action_width(scene, model):
    """Return the length of one action vector: ``nv`` for joint forces, ``nu`` for controls."""
    return model.nv if _get(scene).action == "joint_force" else model.nu


def _forced_dofs(scene, model):
    """Indices of the degrees of freedom that receive a random joint force."""
    dofs = []
    for joint in range(model.njnt):
        kind, address = int(model.jnt_type[joint]), int(model.jnt_dofadr[joint])
        if kind == _FREE:
            if scene.push_free:
                dofs.extend(range(address, address + 3))
        elif kind == _BALL:
            dofs.extend(range(address, address + 3))
        else:
            dofs.append(address)
    return np.asarray(sorted(dofs), dtype=np.intp)


def sampler(scene, model):
    """Return ``draw(rng, *lead)``, which gives float64 actions of shape ``(*lead, action_width)``.

    The index and range work is done once here, so drawing in a timed loop costs only the random numbers.
    """
    scene = _get(scene)
    width = action_width(scene, model)
    if scene.action == "joint_force":
        dofs, scale = _forced_dofs(scene, model), scene.scale

        def draw(rng, *lead):
            values = np.zeros((*lead, width), dtype=np.float64)
            values[..., dofs] = rng.uniform(-scale, scale, (*lead, len(dofs)))
            return values

        return draw
    ranges = np.asarray(model.actuator_ctrlrange, dtype=np.float64).reshape(width, 2)
    limited = np.asarray(model.actuator_ctrllimited).reshape(width).astype(bool)
    low = np.where(limited, ranges[:, 0], -1.0)
    high = np.where(limited, ranges[:, 1], 1.0)
    centre, half = (low + high) / 2.0, scene.scale * (high - low) / 2.0

    def draw(rng, *lead):
        return centre + half * rng.uniform(-1.0, 1.0, (*lead, width))

    return draw


def action_rows(draw, rng, steps, nenv):
    """Return the next ``steps`` actions of every environment, time-major ``(steps, nenv, width)``, float32.

    ``draw`` is a :func:`sampler`. ``bench.py`` and ``mujoco_baseline.py`` both draw through this function from a
    generator seeded alike, one step's ``nenv`` rows after the other, so every environment gets the same action at
    the same step on both sides however the steps are grouped into calls. The values are rounded to float32 here:
    the engine writes float32, and the baseline rolls the same float32 values out in double precision.
    """
    return draw(rng, steps, nenv).astype(np.float32)


def actions(scene, model, nenv, rng):
    """Return one random action per environment, shape ``(nenv, action_width)``, float64."""
    return sampler(scene, model)(rng, nenv)
