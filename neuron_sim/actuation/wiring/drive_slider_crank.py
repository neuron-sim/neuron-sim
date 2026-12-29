"""Drive law ``drive_slider_crank``: an offset slider-crank replaces the joint transmission of its actuators.

Each slider-crank actuator (optional constant ``actuators``, default all) drives a hinge joint, the crank.
The crank angle and rate give the slider position and velocity (constants ``crank``, ``rod``, ``offset``,
``branch``: scalar or per slider-crank actuator); these are the actuator length and velocity the model's
force law sees (the standard ``actuation`` operator on the working control), so that force is the requested
slider force. The slider-crank clips it to ``forcerange`` (optional, (2,) or per actuator (k, 2); default
unlimited), suppresses outward force at the ``stroke`` stops ((2,) or (k, 2)) and turns it into the crank
torque, which is added at the crank's degree of freedom; the joint's gear is not used and joint force limits
apply to the other actuators only. The slider force replaces the actuator force of those actuators. The other
actuators keep their transmission. State per slider-crank actuator: ``length``, ``moment``, ``velocity``,
``power``, ``work`` and the masks ``lower``, ``upper``, ``reachable``, ``valid``. A force-stage insert's
force goes through the same transmission (``transmit``): the slider-crank clips it and turns it into crank
torque; the state keeps the values of the law's own force.
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.types import JointType, TrnType

STAGE = 'law'
READS = ('qpos', 'qvel')
WRITES = ('act_dot', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('crank', 'rod', 'offset', 'branch', 'stroke')
OPTIONAL = ('forcerange', 'actuators')
_REAL = ('length', 'moment', 'velocity', 'power', 'work')
_MASKS = ('lower', 'upper', 'reachable', 'valid')


def _cranks(model, constants):
    actuators = constants.get('actuators')
    return np.arange(model.nu) if actuators is None else np.asarray(actuators, dtype=np.intp).reshape(-1)


def state(constants):
    count = 'nu' if constants.get('actuators') is None else len(np.asarray(constants['actuators']).reshape(-1))
    return (tuple((name, (count,), 'real') for name in _REAL)
            + tuple((name, (count,), 'bool') for name in _MASKS))


def _pairs(name, key, value, shape, nenv):
    """Constant ``key``, (..., 2) pairs per slider-crank actuator, finite, broadcast to its full shape."""
    array = chain.constant(name, key, value, shape + (2,), env=nenv)
    return np.broadcast_to(array, np.broadcast_shapes(array.shape, shape + (2,)))


def check(model, constants, nenv=None):
    """Refuse actuators and constants the law cannot run with when the step is declared: distinct ``actuators``
    driving hinge joints; each geometry constant finite, scalar, per slider-crank actuator or per environment, with
    ``crank`` and ``rod`` positive and ``branch`` +1 or -1; ``stroke`` ordered and ``forcerange`` containing zero,
    (2,) or per slider-crank actuator."""
    from neuron_sim.errors import OptionsError

    cranks = _cranks(model, constants)
    if np.any((cranks < 0) | (cranks >= model.nu)) or len(set(cranks.tolist())) != len(cranks):
        raise OptionsError('actuation Options.drive: drive_slider_crank actuators must be distinct actuator indices')
    joint = np.asarray(model.actuator_trnid)[cranks, 0]
    if (not np.isin(np.asarray(model.actuator_trntype)[cranks], (TrnType.JOINT, TrnType.JOINTINPARENT)).all()
            or not np.all(np.asarray(model.jnt_type)[joint] == JointType.HINGE)):
        raise OptionsError('actuation Options.drive: drive_slider_crank actuators must drive a hinge joint (the crank)')
    chain.standard_actuators(model, 'drive_slider_crank')
    # what the reference and the kernel's bind refuse at the step, refused here for every device (one message)
    name, shape = 'drive_slider_crank', (len(cranks),)
    for key in ('crank', 'rod'):
        chain.constant(name, key, constants[key], shape, positive=True, env=nenv)
    chain.constant(name, 'offset', constants['offset'], shape, env=nenv)
    branch = chain.constant(name, 'branch', constants['branch'], shape, env=nenv)
    if np.any(np.abs(branch) != 1):
        chain.refuse(name, f'constant branch must be +1 or -1, got {branch[np.abs(branch) != 1].flat[0]!r}')
    stroke = _pairs(name, 'stroke', constants['stroke'], shape, nenv)
    chain.ordered(name, 'stroke[..., 0]', stroke[..., 0], 'stroke[..., 1]', stroke[..., 1])
    if constants.get('forcerange') is not None:
        forcerange = _pairs(name, 'forcerange', constants['forcerange'], shape, nenv)
        chain.bracket(name, 'forcerange[..., 0]', forcerange[..., 0], 'forcerange[..., 1]', forcerange[..., 1],
                      zero=True)


def _forcerange(forcerange, dtype):
    if forcerange is None:
        wide = np.finfo(dtype).max
        return np.array([-wide, wide], dtype=dtype)
    return forcerange


def transmit(m, d, force, *, crank, rod, offset, branch, stroke, forcerange=None, actuators=None,
             device='reference'):
    """Joint loads of a replaced actuator force: crank torque at the cranks, the standard path for the rest."""
    cranks = _cranks(m, {'actuators': actuators})
    joint = np.asarray(m.actuator_trnid)[cranks, 0]
    position, dof = np.asarray(m.jnt_qposadr)[joint], np.asarray(m.jnt_dofadr)[joint]
    out = np.asarray(m.actuator_outadr)[cranks]
    dtype = d.qpos.dtype
    moment = d.actuator_moment.copy()
    moment[:, out] = 0
    force, qfrc = chain.actuation_transmit(m, d, force, moment, device=device)
    loaded = ops.run('drive_slider_crank', d.qpos[:, position], d.qvel[:, dof], force[:, out], crank, rod, offset,
                     branch, stroke, _forcerange(forcerange, dtype), dtype.type(m.opt.timestep), device=device)
    force[:, out] = loaded.actuator_force
    for column, index in enumerate(dof):
        qfrc[:, index] += loaded.qfrc_actuator[:, column]
    return force, qfrc


def apply(m, d, ctrl, force, state, *, crank, rod, offset, branch, stroke, forcerange=None, actuators=None,
          device='reference'):
    cranks = _cranks(m, {'actuators': actuators})
    joint = np.asarray(m.actuator_trnid)[cranks, 0]
    position, dof = np.asarray(m.jnt_qposadr)[joint], np.asarray(m.jnt_dofadr)[joint]
    out = np.asarray(m.actuator_outadr)[cranks]
    dtype = d.qpos.dtype
    forcerange = _forcerange(forcerange, dtype)
    angle, speed = d.qpos[:, position], d.qvel[:, dof]
    timestep = dtype.type(m.opt.timestep)
    drive = functools.partial(ops.run, 'drive_slider_crank', device=device)
    geometry = drive(angle, speed, np.zeros_like(angle), crank, rod, offset, branch, stroke, forcerange, timestep)
    length, velocity, moment = d.actuator_length.copy(), d.actuator_velocity.copy(), d.actuator_moment.copy()
    length[:, out] = geometry.actuator_length
    velocity[:, out] = geometry.actuator_velocity
    moment[:, out] = 0
    result = chain.actuation_segment(m, d.replace(ctrl=ctrl, actuator_length=length, actuator_velocity=velocity,
                                               actuator_moment=moment), device=device)
    loaded = drive(angle, speed, result.actuator_force[:, out], crank, rod, offset, branch, stroke, forcerange,
                   timestep)
    actuator_force = result.actuator_force.copy()
    actuator_force[:, out] = loaded.actuator_force
    qfrc = result.qfrc_actuator.copy()
    for column, index in enumerate(dof):
        qfrc[:, index] += loaded.qfrc_actuator[:, column]
    return ({'act_dot': result.act_dot, 'actuator_force': actuator_force, 'qfrc_actuator': qfrc},
            {'length': loaded.actuator_length, 'moment': loaded.actuator_moment, 'velocity': loaded.actuator_velocity,
             'power': loaded.power, 'work': loaded.work, 'lower': loaded.lower, 'upper': loaded.upper,
             'reachable': loaded.reachable, 'valid': loaded.valid})
