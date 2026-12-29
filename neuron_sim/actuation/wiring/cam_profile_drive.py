"""Drive law ``cam_profile_drive``: a periodic cam replaces the joint transmission of its actuators.

Each cam actuator (optional constant ``actuators``, default all) drives a hinge or slide joint, the cam
shaft. The cam profile (constants ``angle``, ``lift``, ``slope``: knots over one period, shared) maps the
shaft position to the follower lift; the lift and its rate are the actuator length and velocity the
model's force law sees (the standard ``actuation`` operator on the working control), so that force is the
follower load. The cam turns it into the shaft torque, which is added at the shaft's degree of freedom.
Optional ``drive_efficiency`` (scalar or per cam actuator) scales the power the actuator delivers to the
shaft; optional ``regen_efficiency`` divides the power the shaft sends back into the actuator, so the shaft
feels more drag than the actuator absorbs. The joint's gear is not used and joint force limits apply to
the other actuators only. The other actuators keep their transmission. The follower acceleration uses
``qacc`` of the previous step. State per cam actuator: ``lift``, ``moment``, ``curvature``,
``acceleration`` and ``torque``. A force-stage insert's
force goes through the same transmission (``transmit``): the cam turns the new follower load into shaft
torque; the state keeps the values of the law's own force.
"""

import functools

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.types import JointType, TrnType

STAGE = 'law'
READS = ('qpos', 'qvel', 'qacc')
WRITES = ('act_dot', 'actuator_force', 'qfrc_actuator')
CONSTANTS = ('angle', 'lift', 'slope')
OPTIONAL = ('drive_efficiency', 'regen_efficiency', 'actuators')


def _shaft_torque(cam, shaft, force, angle, lift, slope, drive_efficiency, regen_efficiency):
    """Shaft torque of the follower forces the actuators apply (the actuator is the power source).

    The reference is an inverse transmission (the shaft is the source, the load is what the follower
    needs), hence the sign flips and the swapped efficiencies: power into the shaft is multiplied by
    ``drive_efficiency``, power back into the actuator is divided by ``regen_efficiency``.
    """
    loaded = cam(*shaft, -force, angle, lift, slope, regen_efficiency, drive_efficiency)
    return loaded, -loaded.drive_torque


def _cam(device):
    """The ``cam_profile_drive`` operator on ``device``: a function of the reference's arguments."""
    return functools.partial(ops.run, 'cam_profile_drive', device=device)


def _cams(model, constants):
    actuators = constants.get('actuators')
    return np.arange(model.nu) if actuators is None else np.asarray(actuators, dtype=np.intp).reshape(-1)


def state(constants):
    count = 'nu' if constants.get('actuators') is None else len(np.asarray(constants['actuators']).reshape(-1))
    return tuple((name, (count,), 'real') for name in ('lift', 'moment', 'curvature', 'acceleration', 'torque'))


def check(model, constants, nenv=None):
    from neuron_sim.errors import OptionsError

    cams = _cams(model, constants)
    if np.any((cams < 0) | (cams >= model.nu)) or len(set(cams.tolist())) != len(cams):
        raise OptionsError('actuation Options.drive: cam_profile_drive actuators must be distinct actuator indices')
    joint = np.asarray(model.actuator_trnid)[cams, 0]
    if (not np.isin(np.asarray(model.actuator_trntype)[cams], (TrnType.JOINT, TrnType.JOINTINPARENT)).all()
            or not np.isin(np.asarray(model.jnt_type)[joint], (JointType.HINGE, JointType.SLIDE)).all()):
        raise OptionsError('actuation Options.drive: cam_profile_drive actuators must drive a hinge or slide joint')
    chain.standard_actuators(model, 'cam_profile_drive')
    # what the reference refuses at the step, refused here for every device (the kernel's bind refuses it too):
    # angle, lift, slope equal real knot vectors (at least two), finite, angle from zero strictly increasing,
    # lift and slope closing; each efficiency real, in (0, 1] and not zero in float32, scalar, per cam actuator
    # or per environment
    name = 'cam_profile_drive'
    tables = {key: np.asarray(constants[key]) for key in ('angle', 'lift', 'slope')}
    angle, lift, slope = tables.values()
    if angle.ndim != 1 or angle.size < 2 or lift.shape != angle.shape or slope.shape != angle.shape:
        chain.refuse(name, f'needs angle, lift and slope as knot vectors of one length (at least two), got shapes '
                           f'{angle.shape}, {lift.shape}, {slope.shape}')
    for key, table in tables.items():
        if table.dtype.kind not in 'fiu':
            chain.refuse(name, f'constant {key} must be real, got dtype {table.dtype}')
        chain.values(name, key, table)
    if angle[0] != 0 or lift[0] != lift[-1] or slope[0] != slope[-1]:
        chain.refuse(name, 'constants must start at zero angle and close in lift and slope (angle[0] == 0, '
                           'lift[0] == lift[-1], slope[0] == slope[-1])')
    chain.increasing(name, 'angle', angle)
    for key in ('drive_efficiency', 'regen_efficiency'):
        value = np.asarray(constants.get(key, 1))
        if value.dtype.kind not in 'fiu':
            chain.refuse(name, f'constant {key} must be real, got dtype {value.dtype}')
        chain.fraction(name, key, value, cams.shape, env=nenv)


def transmit(m, d, force, *, angle, lift, slope, drive_efficiency=1, regen_efficiency=1, actuators=None,
             device='reference'):
    """Joint loads of a replaced actuator force: cam torque at the shafts, the standard path for the rest."""
    cams = _cams(m, {'actuators': actuators})
    joint = np.asarray(m.actuator_trnid)[cams, 0]
    position, dof = np.asarray(m.jnt_qposadr)[joint], np.asarray(m.jnt_dofadr)[joint]
    out = np.asarray(m.actuator_outadr)[cams]
    moment = d.actuator_moment.copy()
    moment[:, out] = 0
    force, qfrc = chain.actuation_transmit(m, d, force, moment, device=device)
    shaft = (d.qpos[:, position], d.qvel[:, dof], d.qacc[:, dof])
    _, torque = _shaft_torque(_cam(device), shaft, force[:, out], angle, lift, slope,
                              drive_efficiency, regen_efficiency)
    for column, index in enumerate(dof):
        qfrc[:, index] += torque[:, column]
    return force, qfrc


def apply(m, d, ctrl, force, state, *, angle, lift, slope, drive_efficiency=1, regen_efficiency=1,
          actuators=None, device='reference'):
    cams = _cams(m, {'actuators': actuators})
    joint = np.asarray(m.actuator_trnid)[cams, 0]
    position, dof = np.asarray(m.jnt_qposadr)[joint], np.asarray(m.jnt_dofadr)[joint]
    out = np.asarray(m.actuator_outadr)[cams]
    shaft = (d.qpos[:, position], d.qvel[:, dof], d.qacc[:, dof])
    cam = _cam(device)
    geometry = cam(*shaft, np.zeros_like(shaft[0]), angle, lift, slope, drive_efficiency, regen_efficiency)
    length, velocity, moment = d.actuator_length.copy(), d.actuator_velocity.copy(), d.actuator_moment.copy()
    length[:, out] = geometry.actuator_length
    velocity[:, out] = geometry.actuator_velocity
    moment[:, out] = 0
    result = chain.actuation_segment(m, d.replace(ctrl=ctrl, actuator_length=length, actuator_velocity=velocity,
                                               actuator_moment=moment), device=device)
    loaded, torque = _shaft_torque(cam, shaft, result.actuator_force[:, out], angle, lift, slope, drive_efficiency,
                                   regen_efficiency)
    qfrc = result.qfrc_actuator.copy()
    for column, index in enumerate(dof):
        qfrc[:, index] += torque[:, column]
    return ({'act_dot': result.act_dot, 'actuator_force': result.actuator_force, 'qfrc_actuator': qfrc},
            {'lift': loaded.actuator_length, 'moment': loaded.actuator_moment, 'curvature': loaded.curvature,
             'acceleration': loaded.actuator_acceleration, 'torque': torque})
