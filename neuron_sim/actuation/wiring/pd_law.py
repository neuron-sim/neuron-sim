"""Implicit PD laws: another law in place of the implicit PD step, selected by ``Options(pd_law=...)``.

With ``Options(implicit_pd=ImplicitPD(...), pd_law=<law>)`` the step declares one extension,
``actuation_pd_law``, after ordinary actuation and before acceleration, instead of the standard
implicit PD step. It keeps the ports of that step (``mass_response``, targets, gains, masks, history)
and adds the law's own state. Each step it runs the law on the host. Joint-space laws see the forces of
ordinary actuation as a held load, together with ``qfrc_applied``, and add their joint force to
``qfrc_actuator``; task-space laws add the joint force of their task wrench; laws that allocate to
actuators replace the force of the actuators they use, and ``replace_forces`` sends the new forces
through the standard transmission again, so the tendon and joint force limits of the model hold and
actuators in groups turned off by ``opt.disableactuator`` give no force. The held load such a law
sees from the actuators it does not use (``actuator_load``) is the load the step would commit if the
law's actuators gave zero force: limited and gravity-compensated the same way.

A law is a module ``neuron_sim.actuation.wiring.<operator>`` with:

READS        simulation fields it reads beyond the ports of the implicit PD step.
WRITES       the fields it commits: ``qfrc_actuator`` and optionally ``actuator_force``.
CONSTANTS    constants it requires from ``ops.Use(<operator>, ...)``.
OPTIONAL     (optional) constants it accepts without requiring them.
state        ``state(constants)`` returns its state as ``(field, shape, kind)`` items, declared as
             ``<operator>_<field>``; initial arrays come from ``ImplicitPD(initial=...)``.
INPUTS       its state fields that it only reads; ``Solver.write`` sets them.
INFINITE     (optional) its state fields that may hold an infinity on purpose; a diverged environment is one with a
             NaN there (``chain.per_environment``).
check        (optional) ``check(model, constants)`` refuses a model it cannot run on.
apply        ``apply(m, d, state, **constants)`` returns ``(outputs, state)``: ``outputs`` holds the
             fields of ``WRITES``; ``state`` holds its updated state fields by short name. An ``apply``
             with a ``device`` parameter also receives the simulation's device (``"reference"`` or ``"sim"``)
             and may launch its operator's kernel there.
build        (optional) ``build(model, binding, names, constants, G=1)`` returns the device kernel of the
             law's segment (a ``runtime.conv.Kernel`` with the ports of ``binding``); ``names`` maps each
             short state name to its declared field. With it the step runs that kernel on devices
             ``"simulator"`` and ``"trainium"``, and ``apply`` runs on ``"reference"`` only. The kernel takes
             ``qvel``, ``qfrc_actuator``, the law's ``READS`` and its state, and makes the rule for a diverged
             environment below in each environment's row.

The binding reads ``qfrc_actuator`` (the joint loads of ordinary actuation) besides writing it, so a law
sees those loads and adds to them. It also reads ``qfrc_gravcomp``: ``replace_forces`` and
``actuator_load`` send forces through the standard transmission, which adds gravity compensation.

A law without ``build`` runs on the host on every device, at its place in the step: between the simulator's
kernels, or on ``"trainium"`` between the step's launches, its reads copied from the resident batch and its
writes copied back (``plan.Implementation.host_trainium``). On ``"simulator"`` and ``"trainium"`` its ``apply``
runs the law's operator kernel (``ops.run(..., device=device)``, or the build and launch of a port-only
operator), never the NumPy reference. A law with ``build`` (``implicit_pd_ball``) runs on
every device.

One environment whose state has diverged does not stop the others, and gets the same result on every device
the host ``apply`` runs on: the drive chain's rule (``chain.per_environment``). An environment with a NaN or an
infinity in a field the law reads, or whose law outputs or updated state come out non-finite, is refused: it keeps
``qfrc_actuator`` and ``actuator_force`` as ordinary actuation left them and its law state unchanged, and the law
runs on the other environments only (the refused ones replaced by a finite environment's fields,
``chain.copy_rows``), so the law's reference or kernel never receives a non-finite value. A law that refuses a finite
batch (``ValueError``, ``ArithmeticError``) refuses the step. A law with ``build`` (``implicit_pd_ball``) follows the
rule on ``"reference"``, where its ``apply`` runs, on the fields its kernel takes (``qvel``, ``qfrc_actuator``, its
``READS`` and its state); its device kernel on ``"simulator"`` and ``"trainium"`` makes the same check in each
environment's row (``implicit_pd_ball._refusal``), so the law stays inside the resident step.
"""

import inspect

import numpy as np

from neuron_sim.actuation.core.actuation.static import tables as _actuation_tables
from neuron_sim.actuation.wiring import chain as _chain
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import BINDING as IMPLICIT_PD
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import fields as pd_fields
from neuron_sim.primitives.support import reference as _support
from neuron_sim.runtime import layout, plan, step_extension
from neuron_sim.types import Binding, DisableBit, JointType

SEGMENT = 'actuation_pd_law'


def joint_space(model, name):
    """Refuse a model whose joints are not all hinges or slides (one position per degree of freedom)."""
    from neuron_sim.errors import OptionsError

    kinds = np.asarray(model.jnt_type)
    if model.nq != model.nv or not np.all((kinds == JointType.HINGE) | (kinds == JointType.SLIDE)):
        raise OptionsError(f'actuation Options.pd_law: pd_law {name} needs a model whose joints are all hinges or '
                           'slides')


def inertia(m, d):
    """The joint inertia of the step, (nenv, nv, nv)."""
    return _support.full_m(m, d)


def held_load(d):
    """``qfrc_applied`` plus the joint loads of ordinary actuation, the load a joint-space law holds."""
    return d.qfrc_applied + d.qfrc_actuator


def timestep(m, d):
    return np.asarray(m.opt.timestep, dtype=d.qvel.dtype)


def jacobian(m, d, bodies):
    """World Jacobians transposed at body origins, (nenv, k, nv, 6), linear then angular."""
    bodies = np.asarray(bodies, dtype=np.int32)
    jacp, jacr = _support.jac(m, d, d.xpos[:, bodies], bodies)
    return np.concatenate((jacp, jacr), axis=-1)


def check_bodies(model, name, value, count):
    """Check ``count`` distinct body indices other than the world body."""
    from neuron_sim.errors import OptionsError

    value = np.asarray(value)
    if (value.shape != (count,) or value.dtype.kind not in 'iu' or np.unique(value).size != count
            or np.any((value < 1) | (value >= model.nbody))):
        raise OptionsError(f'actuation Options.pd_law: pd_law {name} needs {count} distinct body indices other than '
                           'the world')


def check_body_list(model, name, value):
    """Check ``bodies`` of a multi-body law: a one-dimensional sequence of distinct body indices other than the
    world body. Returns it as an array.

    A two-dimensional or scalar value is refused here, naming the constant, so it never reaches the step.
    """
    from neuron_sim.errors import OptionsError

    if np.ndim(value) != 1:
        raise OptionsError(f'actuation Options.pd_law: pd_law {name} needs bodies, a one-dimensional sequence of body '
                           'indices, '
                           f'not shape {np.shape(value)}')
    value = np.asarray(value)
    check_bodies(model, name, value, value.size)
    return value


def check_body(model, name, constants, *keys):
    """Check that each constant in ``keys`` (default ``body``) is one body index, a scalar integer.

    ``apply`` indexes the step's fields with the value as given, so a one-element sequence would pass
    ``check_bodies`` yet fail at the first step with a shape error naming no constant. The bodies must
    also be distinct and other than the world body.
    """
    from neuron_sim.errors import OptionsError

    keys = keys or ('body',)
    for key in keys:
        if np.ndim(constants[key]) != 0:
            raise OptionsError(f'actuation Options.pd_law: pd_law {name} needs {key}, one body index (a scalar '
                               'integer), '
                               f'not shape {np.shape(constants[key])}')
    check_bodies(model, name, np.array([constants[key] for key in keys]), len(keys))


def outputs(m):
    """The output slot of each actuator, (nu,)."""
    return np.asarray(m.actuator_outadr, dtype=np.intp)


def grouped(m, group_slots, enabled):
    """Actuators a group law drives: enabled and listed in ``group_slots`` (indices padded with -1)."""
    member = np.zeros(m.nu, dtype=bool)
    member[group_slots[group_slots >= 0]] = True
    return enabled & member


def check_groups(model, name, group_slots):
    """Check a matrix of actuator indices padded with -1."""
    from neuron_sim.errors import OptionsError

    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= model.nu):
        raise OptionsError(f'actuation Options.pd_law: pd_law {name} needs group_slots, a matrix of actuator indices '
                           'padded with -1')


def switched_on(m):
    """Actuators outside the groups ``opt.disableactuator`` turns off, (nu,) bool.

    Ordinary actuation gives the others zero force. All are on when the model has no actuators or
    actuation is disabled (then the transmission commits nothing anyway).
    """
    if not m.nactuator or m.opt.disableflags & DisableBit.ACTUATION:
        return np.ones(m.nactuator, dtype=bool)
    return ~_actuation_tables(m)['disabled']


def actuator_load(m, d, used, device='reference'):
    """``qfrc_applied`` plus the joint loads of the actuators a law does not drive (``used`` false).

    It is the load the step would commit if the driven actuators gave zero force (``replace_forces``
    with zeros): the other actuators' forces through the standard transmission, with tendon and joint
    force limits and gravity compensation. ``device`` is the Sim's (see ``replace_forces``).
    """
    zeros = np.zeros_like(d.actuator_force[:, outputs(m)])
    return d.qfrc_applied + replace_forces(m, d, used, zeros, device)['qfrc_actuator']


def replace_forces(m, d, used, force, device='reference'):
    """``actuator_force`` with ``force`` on the driven actuators, ``qfrc_actuator`` recomputed to match.

    The new forces go through the standard transmission (``actuation``): tendon force limits, then
    ``actuator_moment^T`` force plus gravity compensation, clipped to the joints' ``actfrcrange``. Joint
    loads that ordinary actuation adds beyond that transmission of its own forces are kept. A driven
    actuator in a group turned off by ``opt.disableactuator`` gets zero force, as in ordinary actuation.

    Ordinary actuation under a PD law is always the standard ``actuation`` operator, so its joint loads
    are the transmission of its forces through ``actuator_moment``. A PD law cannot replace the force of
    a cam or slider-crank actuator (whose load does not go through ``actuator_moment``):
    ``actuation.Options`` allows one drive per step, so ``drive`` and ``implicit_pd`` together are
    refused, and ``Sim.attach`` takes one ``Options`` per topic.

    ``device`` is the Sim's: both transmissions run the ``transmit`` kernel of ``actuation`` on ``"sim"`` and
    ``"trn"`` (``chain.actuation_transmit``), its NumPy reference on ``"reference"``.
    """
    slots = outputs(m)
    # ordinary actuation gives no force to actuators of disabled groups; a law gives none either
    force = np.where(switched_on(m), force, 0)
    actuator_force = d.actuator_force.copy()
    actuator_force[:, slots] = np.where(used, force, d.actuator_force[:, slots])
    _, ordinary = _chain.actuation_transmit(m, d, d.actuator_force, device=device)
    actuator_force, load = _chain.actuation_transmit(m, d, actuator_force, device=device)
    return {'actuator_force': actuator_force, 'qfrc_actuator': (d.qfrc_actuator - ordinary) + load}


def _unsupported(model, G=1):
    raise NotImplementedError('actuation Options.pd_law: this implicit PD law runs on the host between the step\'s '
                              'kernels; it has no kernel of its own')


def has_device_build(module):
    """True when the law module ``module`` has a device kernel (``build``) and so runs on every device."""
    return callable(getattr(module, 'build', None))


def extension(model, law, device='reference', *, nenv=None, dtype=None):
    """Declare a PD law, ``(name, module, constants)``, in place of the implicit PD step on ``device``.

    ``nenv`` and ``dtype`` reach the law's ``check`` when it takes them as keywords (``chain.check_arguments``).
    """
    name, module, constants = law
    check = getattr(module, 'check', None)
    if check is not None:
        check(model, constants, **_chain.check_arguments(check, nenv, dtype))
    base = layout.table(model)
    specs = [layout.FieldSpec(port, shape, 'bool' if dtype == np.bool_ else 'real', 'post_actuation', port)
             for port, (shape, dtype) in pd_fields(model).items() if port not in base]
    fields = tuple((field, f'{name}_{field}', shape, kind) for field, shape, kind in module.state(constants))
    inputs = set(getattr(module, 'INPUTS', ()))
    # replace_forces and actuator_load send forces through the transmission, which adds gravity compensation
    reads = [*IMPLICIT_PD.reads, 'qfrc_actuator', 'qfrc_gravcomp', *module.READS]
    writes = list(module.WRITES)
    for field, full, shape, kind in fields:
        specs.append(layout.FieldSpec(full, shape, kind, 'post_actuation', full))
        reads.append(full)
        if field not in inputs:
            writes.append(full)
    binding = Binding(SEGMENT, tuple(dict.fromkeys(reads)), tuple(dict.fromkeys(writes)))
    infinite = frozenset(full for field, full, _, _ in fields if field in getattr(module, 'INFINITE', ()))
    constants = dict(constants)
    law_constants = dict(constants)
    if 'device' in inspect.signature(module.apply).parameters:
        constants['device'] = device

    def commit(m, d, ignore):
        state = {field: getattr(d, full) for field, full, _, _ in fields}
        outputs, changed = module.apply(m, d, state, **constants)
        _chain.diverged(d.nenv, ignore, {**{key: outputs.get(key) for key in module.WRITES},
                                         **{full: changed.get(field) for field, full, _, _ in fields}}, infinite)
        updates = {}
        for field, full, _, _ in fields:
            if field in changed:
                target = getattr(d, full)
                updates[full] = _chain.stored(full, changed[field], target)
        for key in module.WRITES:
            target = getattr(d, key)
            updates[key] = np.asarray(outputs[key]).astype(target.dtype, copy=False).reshape(target.shape)
        return {}, updates

    checked = binding.reads
    if has_device_build(module):
        # the fields its kernel takes, which makes the same check in each environment's row on the devices
        checked = ('qvel', 'qfrc_actuator', *module.READS, *(full for _, full, _, _ in fields))

    def run(m, d):
        # the chain's rule (chain.per_environment), the same on every device the host apply runs on: an environment
        # with a non-finite read, or whose law outputs or state come out non-finite, keeps the loads of ordinary
        # actuation and its law state; the law never receives a non-finite value
        _, updates = _chain.per_environment(d, checked, lambda batch, ignore: commit(m, batch, ignore),
                                            lambda batch, bad: {}, infinite)
        return d.replace(**updates)

    if has_device_build(module):
        names = {field: full for field, full, _, _ in fields}

        def build(m, G=1):
            return module.build(m, binding, names, law_constants, G)

        implementation = plan.Implementation(binding, run, build)
    else:
        implementation = plan.Implementation(binding, run, _unsupported, host=True, host_trainium=True)
    return step_extension.StepExtension(binding, 'post_actuation', tuple(specs), implementation=implementation)


def declared(model):
    """The declared PD law extension of a model, or None."""
    return next((item for item in plan.declarations(model)
                 if isinstance(item, plan.StepExtension) and item.binding.segment == SEGMENT), None)


def set_inputs(sim, env_ids=None, **inputs):
    """Write implicit PD ports and law inputs for the selected environments."""
    from neuron_sim.errors import OptionsError

    law = declared(sim._model)
    if law is None:
        raise OptionsError('actuation Options.pd_law: no implicit PD law is declared')
    allowed = {spec.name for spec in law.state} - set(law.binding.writes)
    if inputs.keys() - allowed:
        raise OptionsError(f'actuation Options.pd_law: not PD law inputs: {sorted(inputs.keys() - allowed)}')
    if sim._adapter:
        sim.write(env_ids, **inputs)
        return
    ids = sim._env_ids(env_ids)
    updates = {}
    for name, value in inputs.items():
        target = getattr(sim._data, name)
        shape = (len(ids), *target.shape[1:])
        if not isinstance(value, np.ndarray) or value.dtype != target.dtype or value.shape != shape:
            raise ValueError(f'{name}: expected shape {shape} and dtype {target.dtype}')
        updates[name] = value.copy()
    for name, value in updates.items():
        getattr(sim._data, name)[ids] = value
