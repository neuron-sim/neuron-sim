"""Batched physics and rendering on AWS Trainium: rigid bodies, contact, deformables, sensors and cameras.

The engine is written as NKI kernels, and most features have a NumPy reference beside the kernel, so a step
runs on the reference device (NumPy on the host), in the NKI simulator or on a Trainium NeuronCore. The
exceptions, such as the cable step, are listed in docs/known-limits.md.

Quick start with a scene::

    import neuron_sim as ns

    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ns.asset("arm"), name="arm", pos=(0.0, 0.0, 0.15), world=False, kp=50.0, kv=5.0)
    camera = scene.add_camera("front", pos=(2.0, 0.0, 1.0), lookat=(0.3, 0.0, 0.2), resolution=(320, 240))
    sim = scene.build(nenv=16, device="cpu")       # the model is compiled here

    for _ in range(100):
        arm.control_dofs_position(0.3)              # one target for every position-controlled dof
        sim.step()
    rgb = camera.render()["rgb"]                    # uint8, shape (16, 240, 320, 3)
    ns.write_png("front.png", rgb[0])               # one PNG, standard library only

Quick start with a model file::

    import neuron_sim as ns

    sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")
    sim.step(100)
    qpos = sim.read("qpos")["qpos"]                 # shape (16, nq)
    print(ns.ops.list("rigid"))

``ns.Sim`` also reads a rigid USD stage in text form (``ns.Sim("robot.usda")``); ``ns.usd`` holds the USDA
readers, including the plain arrays for deformable inputs. Saved states come back as a new Sim with
``ns.load(path, like=sim)``; ``ns.reset`` holds reset policies for ``sim.reset(env_ids, policy=...)``;
``ns.randomize`` draws body mass, centre of mass, inertia and contact material per environment, on demand
or on every reset with ``ns.randomize.Options``.

Images: ``ns.write_png`` writes one 8-bit image as a PNG file, ``ns.VideoWriter`` writes a video or numbered
PNG frames, and ``ns.to_rgb8`` turns float colours (such as the linear ``raster_rgb`` a lit step publishes)
into the 8-bit colours both take.

Devices: ``Sim``, ``Scene.build``, ``GymBatch`` and the operator functions under ``ns.ops`` take
``device="cpu"`` (the NumPy reference on the host, also called ``"reference"``), ``"simulator"`` (the NKI
kernels run in the NKI simulator on the host) or ``"trainium"`` (the NKI kernels on a NeuronCore, also called
``"trn"``), matched case-insensitively. ``"cpu"`` is the default. Where a feature runs on more than one
device, the devices agree within floating-point tolerance; the cable step runs on the simulator and
Trainium only.

Robotics tools: ``ns.terrain`` makes rough-ground height fields and ``ns.robotics`` holds batched inverse
kinematics and quadrotor drones.

Importing this package imports nothing else; each public name is loaded on first use.
"""

__version__ = "0.1.0"

# Importing this package imports nothing else: each public name below is resolved on first use.
# Public name -> (module, attribute); an attribute of None means the module itself.
_LAZY = {
    # Front door.
    "Sim": ("neuron_sim.sim", "Sim"),
    "Scene": ("neuron_sim.scene", "Scene"),
    "Entity": ("neuron_sim.entity", "Entity"),
    "Camera": ("neuron_sim.camera", "Camera"),
    "VideoWriter": ("neuron_sim.camera", "VideoWriter"),
    "preview": ("neuron_sim.camera", "preview"),
    "write_png": ("neuron_sim.camera", "write_png"),
    "to_rgb8": ("neuron_sim.camera", "to_rgb8"),
    "State": ("neuron_sim.state", "State"),
    "load": ("neuron_sim.state", "load"),
    "Error": ("neuron_sim.errors", "Error"),
    "errors": ("neuron_sim.errors", None),
    "GymBatch": ("neuron_sim.envs.gym_batch", "GymBatch"),
    "JointBackend": ("neuron_sim.envs.joint_backend", "JointBackend"),
    "types": ("neuron_sim.types", None),
    "ops": ("neuron_sim.ops", None),
    "assets": ("neuron_sim.assets", None),
    "asset": ("neuron_sim.assets", "asset"),
    "envs": ("neuron_sim.envs", None),
    "reset": ("neuron_sim.reset", None),
    "usd": ("neuron_sim.usd", None),
    "DeformableEntity": ("neuron_sim.deformables.handles", "DeformableEntity"),
    # Topics.
    "rigid": ("neuron_sim.rigid", None),
    "randomize": ("neuron_sim.randomize", None),
    "contact": ("neuron_sim.contact", None),
    "constraint": ("neuron_sim.constraint", None),
    "solver": ("neuron_sim.solver", None),
    "actuation": ("neuron_sim.actuation", None),
    "mpm": ("neuron_sim.mpm", None),
    "sph": ("neuron_sim.sph", None),
    "fem": ("neuron_sim.fem", None),
    "pbd": ("neuron_sim.pbd", None),
    "cloth": ("neuron_sim.cloth", None),
    "cable": ("neuron_sim.cable", None),
    "coupling": ("neuron_sim.coupling", None),
    "sensors": ("neuron_sim.sensors", None),
    "render": ("neuron_sim.render", None),
    "terrain": ("neuron_sim.terrain", None),
    "robotics": ("neuron_sim.robotics", None),
    "deformables": ("neuron_sim.deformables", None),
    # Importable, not listed in __all__.
    "fused": ("neuron_sim.runtime.plan", "fused"),
    "substeps": ("neuron_sim.runtime.plan", "substeps"),
    "shards": ("neuron_sim.runtime.launcher", "shards"),
    "envs_per_partition": ("neuron_sim.runtime.launcher", "envs_per_partition"),
    "convergence_exit": ("neuron_sim.runtime.launcher", "convergence_exit"),
    "balance_engines": ("neuron_sim.runtime.launcher", "balance_engines"),
    "dense_inertia": ("neuron_sim.runtime.launcher", "dense_inertia"),
    "matrix_engine_hessian": ("neuron_sim.runtime.launcher", "matrix_engine_hessian"),
    "io": ("neuron_sim.io", None),
    "runtime": ("neuron_sim.runtime", None),
    "primitives": ("neuron_sim.primitives", None),
    "camera": ("neuron_sim.camera", None),
}

__all__ = [
    "__version__",
    "Sim",
    "Scene",
    "Entity",
    "Camera",
    "State",
    "load",
    "GymBatch",
    "VideoWriter",
    "preview",
    "write_png",
    "to_rgb8",
    "Error",
    "errors",
    "asset",
    "assets",
    "ops",
    "types",
    "envs",
    "reset",
    "usd",
    "DeformableEntity",
    "rigid",
    "randomize",
    "contact",
    "constraint",
    "solver",
    "actuation",
    "mpm",
    "sph",
    "fem",
    "pbd",
    "cloth",
    "cable",
    "coupling",
    "sensors",
    "render",
    "terrain",
    "robotics",
    "deformables",
]

# Read as true by type checkers and editors only; defined here so that nothing is imported at run time.
TYPE_CHECKING = False


def __getattr__(name):
    """Import the module behind a public name on first use and keep the result."""
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    value = import_module(module_name)
    if attribute is not None:
        value = getattr(value, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)


if TYPE_CHECKING:
    import neuron_sim.actuation as actuation
    import neuron_sim.assets as assets
    import neuron_sim.cable as cable
    import neuron_sim.cloth as cloth
    import neuron_sim.constraint as constraint
    import neuron_sim.contact as contact
    import neuron_sim.coupling as coupling
    import neuron_sim.deformables as deformables
    import neuron_sim.envs as envs
    import neuron_sim.errors as errors
    import neuron_sim.fem as fem
    import neuron_sim.mpm as mpm
    import neuron_sim.ops as ops
    import neuron_sim.pbd as pbd
    import neuron_sim.randomize as randomize
    import neuron_sim.render as render
    import neuron_sim.reset as reset
    import neuron_sim.rigid as rigid
    import neuron_sim.robotics as robotics
    import neuron_sim.sensors as sensors
    import neuron_sim.solver as solver
    import neuron_sim.sph as sph
    import neuron_sim.terrain as terrain
    import neuron_sim.types as types
    import neuron_sim.usd as usd
    from neuron_sim.assets import asset
    from neuron_sim.camera import Camera, VideoWriter, preview, to_rgb8, write_png
    from neuron_sim.deformables.handles import DeformableEntity
    from neuron_sim.entity import Entity
    from neuron_sim.envs.gym_batch import GymBatch
    from neuron_sim.errors import Error
    from neuron_sim.scene import Scene
    from neuron_sim.sim import Sim
    from neuron_sim.state import State, load
    # Importable, not listed in __all__: the redundant aliases mark them as re-exports. The four modules keep the
    # ``import neuron_sim.<name>`` form, which binds the same (module, None) pair as their _LAZY entries.
    import neuron_sim.camera as camera  # noqa: F401  re-export, not in __all__
    import neuron_sim.io as io  # noqa: F401  re-export, not in __all__
    import neuron_sim.primitives as primitives  # noqa: F401  re-export, not in __all__
    import neuron_sim.runtime as runtime  # noqa: F401  re-export, not in __all__
    from neuron_sim.envs.joint_backend import JointBackend as JointBackend
    from neuron_sim.runtime.launcher import balance_engines as balance_engines
    from neuron_sim.runtime.launcher import convergence_exit as convergence_exit
    from neuron_sim.runtime.launcher import dense_inertia as dense_inertia
    from neuron_sim.runtime.launcher import envs_per_partition as envs_per_partition
    from neuron_sim.runtime.launcher import matrix_engine_hessian as matrix_engine_hessian
    from neuron_sim.runtime.launcher import shards as shards
    from neuron_sim.runtime.plan import fused as fused
    from neuron_sim.runtime.plan import substeps as substeps
