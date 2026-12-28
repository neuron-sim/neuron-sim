"""Velocity joints of model bodies, embedded FEM points and cable nodes before each step of the joined fem-cable link.

Joint ``i`` ties body ``body_id[i]`` at ``local_anchor[i]`` (offset from its centre of mass in the body frame),
the point ``weights[i]`` of FEM tetrahedron ``owner[i]`` and the cable node ``cable_node[i]`` (flat slot cable *
capacity + node of the committed snapshot). The bodies are taken as the coming step starts (see ``_rigid``) and
the FEM from its current state. The FEM velocities the operator projects are written to the FEM state; its cable
impulses become nodal loads of the cable's bound frame and its body impulses loads in ``xfrc_applied`` (the
term's contribution of the previous step, kept as the link's ``fem_cable_joint_load``, is replaced), each over
the model timestep. The tetrahedron mask is the FEM ``valid`` field; a fixed FEM node, a fixed cable node and an
empty slot take inverse mass zero. The FEM ``dt`` must be the model timestep.

The anchors are measured from the model's centre of mass (``body_ipos``). Under a centre-of-mass pass (any
``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) ``xipos`` follows the per-environment record,
so the bodies are given to the operator at the model's centre of mass on the body (``xpos + R @ body_ipos``), with
the velocity of that point, and the operator's moments are carried back to the record centre of mass before
they go into ``xfrc_applied``: the anchors stay where they were placed on the bodies. With body records
(``body_mass``, ``body_ipos``, ``body_inertia``) the body inverse masses and world inverse inertias are those of
each environment's records (``term_state.body_tables``), zero for bodies without a degree of freedom, and the
constants ``body_inv_mass`` and ``inv_inertia`` are not used; without records they are the constants.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined, _rigid
from neuron_sim.runtime.layout import FieldSpec

LOAD = 'fem_cable_joint_load'


def state(sim, constants):
    """The body load the term keeps between steps."""
    return (FieldSpec(LOAD, (sim._model.nbody, 6), 'real', 'coupling', LOAD),), \
        {LOAD: np.zeros((sim._data.nenv, sim._model.nbody, 6), sim._data.dtype)}


def _bodies(sim, body_inv_mass, inv_inertia, dtype):
    """The bodies as the coming step starts, as the operator takes them, and the arm from the given point to the
    record centre of mass (None without a centre-of-mass pass).

    Like ``_rigid.start``, but under a centre-of-mass pass the point given is the model's centre of mass on the
    body, and with body records the inverse masses and world inverse inertias are the records' (module
    docstring). Returns ``(body, arm)``; ``body`` has ``xpos``, ``xquat``, ``velocity``, ``omega``, ``inv_mass``
    and ``inv_inertia``.
    """
    from neuron_sim.primitives.vector_math.reference import quat_to_mat
    from neuron_sim.rigid.wiring import term_state

    model = sim._model
    names = ('xipos', 'xquat', 'cvel', 'subtree_com')
    if _rigid._com_pass(model):
        names += ('xpos',)
    poses = term_state.start_poses(sim, names)
    xipos, xquat = poses['xipos'], poses['xquat']
    velocity, omega = term_state.com_motion(poses['cvel'], poses['subtree_com'], xipos, model.body_rootid)
    _, _, fixed = _rigid._slots(model, SimpleNamespace(xipos=xipos))
    fixed = np.ascontiguousarray(fixed)
    arm = None
    if 'xpos' in poses:
        arm = _rigid._model_arm(model, SimpleNamespace(xpos=poses['xpos'], xquat=xquat, xipos=xipos,
                                                       dtype=xipos.dtype))
        xipos = xipos + arm
        velocity = velocity + np.cross(omega, arm)
    if term_state.records(sim) is None:
        inv_mass, world = _rigid.response(fixed, body_inv_mass, inv_inertia, dtype)
    else:
        mass, central = term_state.body_tables(sim)
        mass = np.asarray(mass, np.float64)
        moving = ~fixed & (mass > 0)
        inv_mass = np.where(moving, 1 / np.where(moving, mass, 1), 0).astype(dtype)
        rotation = quat_to_mat(np.asarray(xquat, np.float64))
        world = rotation @ np.linalg.pinv(np.asarray(central, np.float64)) @ rotation.swapaxes(-1, -2)
        world = np.where(moving[..., None, None], world, 0).astype(dtype)
    body = SimpleNamespace(xpos=np.asarray(xipos, dtype), xquat=np.asarray(xquat, dtype),
                           velocity=np.asarray(velocity, dtype), omega=np.asarray(omega, dtype),
                           inv_mass=np.ascontiguousarray(inv_mass), inv_inertia=np.ascontiguousarray(world))
    return body, None if arm is None else np.asarray(arm, dtype)


def entry(sim, tets, xfrc_applied, previous, device, *, body_id, local_anchor, owner, weights, cable_node,
          body_inv_mass, inv_inertia, compliance=0, beta=0, active=True):
    snapshot = _joined.committed(sim)
    cable_node = np.asarray(cable_node)
    _joined.check_slots('rigid_fem_cable_joint', snapshot, cable_node.reshape(-1, 1))
    bad = _joined.diverged(sim)
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed', 'valid', 'dt')
    dtype = fem['position'].dtype
    dt = dtype.type(sim._model.opt.timestep)
    if np.any(fem['dt'] != dt):
        raise ValueError('rigid_fem_cable_joint: the FEM dt must be the model timestep, by which the cable and the '
                         'bodies advance')
    if bad.all():
        # every cable diverged: the term's load of the previous step is taken out and none is added
        none = np.zeros((*xfrc_applied.shape[:-1], 3), dtype)
        total, load = _rigid.applied(xfrc_applied, np.asarray(previous, xfrc_applied.dtype), none, none, dt)
        return {'xfrc_applied': total, 'load': load, 'result': None}
    fed = _joined.stand_in(snapshot, bad)
    body, arm = _bodies(sim, body_inv_mass, inv_inertia, dtype)
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    held = _joined.flat(fed['fixed']) | ~_joined.live(fed) | (inverse <= 0) | bad[:, None]
    result = ops.run('rigid_fem_cable_joint', body.xpos, body.xquat, body.velocity, body.omega, body.inv_mass,
                     body.inv_inertia,
                     np.asarray(body_id), np.asarray(local_anchor, dtype), fem['position'], fem['velocity'],
                     np.where(fem['fixed'], 0, fem['inv_mass']).astype(dtype), tets, np.asarray(owner),
                     np.asarray(weights, dtype), _joined.flat(fed['position']).astype(dtype),
                     _joined.flat(fed['velocity']).astype(dtype), np.where(held, 0, inverse).astype(dtype),
                     cable_node, dt, compliance=compliance, beta=beta, active=active, tet_valid=fem['valid'],
                     device=device)
    sim.solver('fem').write(velocity=_joined.keep(np.asarray(result.fem_velocity, dtype), fem['velocity'], bad))
    force = np.where(held[..., None], 0, np.asarray(result.cable_impulse, dtype) / dt)
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    # an environment whose cable diverged puts no load on its bodies
    impulse = _joined.keep(result.body_impulse, 0, bad)
    angular = _joined.keep(np.asarray(result.angular_impulse, dtype), 0, bad)
    if arm is not None:
        # The moments are about the model's centre of mass; xfrc_applied acts at the record one (xipos).
        angular = angular + np.cross(arm, np.asarray(impulse, dtype))
    total, load = _rigid.applied(xfrc_applied, np.asarray(previous, xfrc_applied.dtype), impulse, angular, dt)
    return {'xfrc_applied': total, 'load': load, 'result': result}
