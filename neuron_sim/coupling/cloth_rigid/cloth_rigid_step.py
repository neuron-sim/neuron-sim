"""Opt-in, same-frame cloth and articulated rigid load settlement.

The public route is sim.attach(ns.coupling.Options(ns.coupling.Link("cloth", "rigid", ...))) and
sim.solver('coupling'). enable() is the lower-level function: it declares the same step on a Sim
with nothing else attached and gives no solver handle.

The step runs in the ``coupling`` phase, after the velocity pass and before the acceleration. It puts the
cloth's load on the bodies in ``qfrc_coupling`` only, and the coupled acceleration
(step_physics_hooks.coupled_acceleration) adds that to the applied forces. So the model needs no actuators,
and ``qfrc_actuator`` and the actuator force sensors report the drives alone.

On cpu the link needs no kernel toolchain. The simulator and trainium paths load the kernel modules
when they build their programs.

A diverged environment does not stop the batch. An environment whose cloth holds a NaN or an Inf in the position
or velocity of a live node (:func:`diverged`), or whose bodies hold one in ``xipos``, ``xquat``, ``cvel``,
``subtree_com``, ``cdof`` or ``xpos``, is held on cpu and simulator: the operators see a finite stand-in for the
row, the row keeps its cloth state, its exchange outputs show no exchange (``exchange_active_id`` -1, zero vectors),
its rigid frame ports show its own bodies, and it puts no load on its bodies (``qfrc_coupling`` zero). A row whose
exchange loads come out non-finite in the step puts no load on its bodies either; its cloth takes the step, so a
read shows the diverged cloth and :func:`diverged` names it. When every environment is held the step does not run.
On trainium the resident program holds a row whose body pose is not finite in the same way (it reads ``xipos``,
``xquat``, ``cvel``, ``subtree_com`` and ``cdof``, not ``xpos``; ``cloth_rigid_resident._boundary``), and a held
row takes no seam command that frame. It goes on stepping a row whose cloth diverged; that row's load on the
bodies is zero whenever it is not finite (``cloth_rigid_resident._project``). ``sim.solver('coupling').diverged()``
names the row on every device and ``Sim.reset`` of the environment recovers it.
"""

import dataclasses
from collections.abc import Mapping
from functools import partial
from types import ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.core import cloth_step_state as cloth
from neuron_sim.cloth.core.cloth_step_entry import host as entry_host
from neuron_sim.cloth.core.cloth_step_entry import reference as entry_reference
from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports
from neuron_sim.coupling.exchange.coupling_history_reset.static import EMPTY
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.primitives.vector_math.reference import quat_inv, rotate
from neuron_sim.runtime import plan, step_extension
from neuron_sim.runtime.extension import step_physics_hooks
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cloth_rigid_step",
    summary="Opt-in, same-frame cloth and articulated rigid load settlement.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "diverged", "resident_extension", "enable", "update"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

_RIGID = ('exchange_xpos', 'exchange_xquat', 'exchange_body_velocity', 'exchange_omega')
_LINKS = tuple(key for key in ports.READS if key.startswith('exchange_') and key not in _RIGID)
_CLOTH = tuple('cloth_' + name for name in cloth.STATE)
_OUTPUTS = tuple('cloth_' + name for name in cloth.BINDING.writes)
# ``xpos`` (body origins) keeps the attachments on their bodies when a centre-of-mass pass moves ``xipos``
# (_record_offset).
BINDING = Binding('cloth_rigid_step',
                  ('xipos', 'xquat', 'cvel', 'cdof', 'subtree_com', *_CLOTH, *_LINKS, 'xpos'),
                  (*_OUTPUTS, *_RIGID, *ports.WRITES, 'qfrc_coupling'))
_PHASE = 'coupling'


def _items(item):
    """The step items of the link whose step is ``item``: the step and the coupled acceleration that applies
    its ``qfrc_coupling``."""
    return item, step_physics_hooks.coupled_acceleration()
_KEY = entry_reference.BINDING.segment
_VARIANT = 'cloth_rigid_step.variant'


def _com_pass(model):
    """True when the model declares a centre-of-mass pass (any ``ns.randomize.Options``,
    ``ns.rigid.Options(body_override=True)``): ``xipos`` then follows the per-environment record."""
    return any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
               for item in plan.declarations(model))


def _record_offset(model, data):
    """``exchange_local_offset`` measured from the record centre of mass of each attachment's body.

    The offsets are measured from the model's centre of mass (``body_ipos``) and placed from ``xipos``. A
    centre-of-mass pass publishes ``xipos = xpos + R @ ipos`` with the record ``ipos``; shifting each offset by
    ``body_ipos - ipos`` (body axes) keeps its tie point at ``xpos + R @ (body_ipos + offset)``, on the body.
    """
    record = rotate(data.xipos - data.xpos, quat_inv(data.xquat))
    shift = np.asarray(model.body_ipos, data.dtype)[None] - record
    offset = data.exchange_local_offset
    body = data.exchange_body
    mounted = (body >= 0) & (body < model.nbody)
    rows = np.broadcast_to(np.arange(data.nenv)[:, None], body.shape)
    moved = offset.copy()
    moved[mounted] = offset[mounted] + shift[rows[mounted], body[mounted]]
    return moved.astype(offset.dtype, copy=False)


def _snapshot(mesh, data):
    fields = {spec.name: getattr(data, 'cloth_' + spec.name) for spec in cloth.FIELDS}
    return mesh.data_class(data.nenv, data.dtype, **fields)


# node blocks the simulator's commit kernel tries, in order, until it fits a partition (None: every node at once)
_COMMIT_BLOCKS = (None, 2048, 1024, 512, 256)


def _commit_program(mesh):
    """The simulator's commit: the cloth motion under the predicted and exchange forces, node by node
    (``cloth_node_step``), a block of nodes at a time with its tables in HBM, so it fits a partition for any
    sheet the cloth leaves take. Its values are those of the trainium commit (``cloth_rigid_resident._commit``)."""
    # The kernel modules need the kernel toolchain; only the simulator and trainium paths load them.
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
    from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
    from neuron_sim.runtime import conv as _conv

    sizes = batch._specs(mesh.binding)
    specs = {name: sizes[name] for name in ('count', 'fixed', 'position', 'velocity', 'mass')}
    specs.update(dt=sizes['mass'], total=sizes['position'], exchange=sizes['position'])

    def emit(cx, block):
        fields = cx.fields
        count = batch._load(cx, fields['count'])
        empty = np.empty((0, 3), int)
        outputs = {}
        for start, rows in batch._chunks(mesh.nnode, block):
            borrowed = set(range(len(cx.shapes))) - cx.free
            part = {name: batch._load(cx, fields[name], start, rows)
                    for name in ('fixed', 'position', 'velocity', 'mass', 'dt', 'total', 'exchange')}
            nodes = batch._index(cx, rows)
            if start:
                cx.issue('offset', nodes, nodes, float(start))
            live = batch._prefix(cx, nodes, count)
            cx.fields = dict(external_force=cx.binary('add', part['total'], part['exchange']),
                             damping=cx.binary('fill', part['mass'], 0.), fixed=cx.select(live, part['fixed'], 1.),
                             position=part['position'], velocity=part['velocity'], mass=part['mass'],
                             dt=part['dt'], target_position=part['position'],
                             target_velocity=cx.binary('fill', part['velocity'], 0.))
            motion = cloth_node_step.emit(cx, (rows, empty, empty))
            cx.fields = fields
            result = dict(zip(cloth_node_step.BINDING.writes, motion, strict=True))
            result['velocity'] = batch._choose(cx, live, result['velocity'], part['velocity'])
            for name, tile in result.items():
                if name not in outputs:
                    outputs[name] = batch._output(cx, mesh.nnode, tile.shape[1])
                batch._store(cx, outputs[name], start, tile)
            batch._release_except(cx, borrowed)
        return outputs

    for block in _COMMIT_BLOCKS:
        try:
            return specs, batch._table_program('cloth_rigid_commit', 1, specs, partial(emit, block=block), set())
        except _conv.CapacityError as error:
            failure = error
    raise failure


def _execute(program, data, launch):
    # The kernel modules need the kernel toolchain; only the simulator and trainium paths load them.
    from neuron_sim.cloth.core.cloth_batch_state import kernel as batch

    updates = batch._run(program, data, launch)
    return data.replace(**{name: value.reshape(getattr(data, name).shape).astype(getattr(data, name).dtype, copy=False)
                           for name, value in updates.items()})


# body fields whose non-finite value holds an environment (rigid side of the hold rule)
_BODIES = ('xipos', 'xquat', 'cvel', 'subtree_com', 'cdof', 'xpos')


def diverged(state):
    """(env,) bool: the environments whose cloth holds a NaN or an Inf in the position or velocity of a live node
    (a node slot below the environment's ``cloth_count``).

    ``state`` is the link state (a mapping such as ``sim.solver('coupling').read()`` returns) or the step batch.
    """
    get = state.get if isinstance(state, Mapping) else (lambda name: getattr(state, name))
    position, velocity = np.asarray(get('cloth_position')), np.asarray(get('cloth_velocity'))
    live = np.arange(position.shape[1]) < np.asarray(get('cloth_count')).reshape(-1, 1)
    bad = ~(np.isfinite(position).all(axis=-1) & np.isfinite(velocity).all(axis=-1))
    return (bad & live).any(axis=1)


def _held(data):
    """(env,) bool: the rows the step holds: :func:`diverged`, or a non-finite body field of ``_BODIES``."""
    bad = diverged(data)
    for name in _BODIES:
        value = np.asarray(getattr(data, name))
        bad = bad | ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    return bad


def _fed(data, bad):
    """The batch with the rows ``bad`` replaced by a finite row (``_joined.stand_in``); the cloth environment
    identities stay, since the cloth operators refuse a repeated one."""
    if not bad.any():
        return data
    from neuron_sim.coupling.wiring import _joined

    names = [item.name for item in dataclasses.fields(data) if item.name not in ('nenv', 'dtype', 'cloth_env_id')]
    return data.replace(**{name: _joined.stand_in(getattr(data, name), bad) for name in names})


def _quiet(source, quiet):
    """``source`` with no active slot, and zero point and reaction, in the rows ``quiet``: those rows put no load
    on their bodies and the merge never sees their values."""
    from neuron_sim.coupling.wiring import _rigid

    # the merge kernel's from_exchange gives a probe around the source on the simulator; _rigid.quiet takes both
    return _rigid.quiet(source, quiet)


def _blown(loads, active):
    """(env,) bool: the rows whose exchange gives a non-finite target position or point force on an active link."""
    used = np.asarray(active, bool) & (np.asarray(loads.active_id) >= 0)
    finite = np.isfinite(loads.target_position).all(axis=-1) & np.isfinite(loads.point_force).all(axis=-1)
    return (used & ~finite).any(axis=1)


def _step(model, data, launch=None):
    """Evaluate material loads once; discard the uncoupled trial motion. Holds a diverged row (module docstring)."""
    bad = _held(data)
    result = data if bad.all() else _advance(model, _fed(data, bad), launch, bad)
    if not bad.any():
        return result
    from neuron_sim.coupling.wiring import _joined

    # cloth outputs: the state the step reads keeps its value; scratch the step only writes is zero in the batch
    updates = {name: _joined.keep(getattr(result, name), getattr(data, name), bad) for name in _OUTPUTS}
    updates.update({name: _joined.keep(getattr(result, name), -1 if name == 'exchange_active_id' else 0, bad)
                    for name in ports.WRITES})
    omega = data.cvel[..., :3]
    speed = data.cvel[..., 3:] + np.cross(omega, data.xipos - data.subtree_com[:, model.body_rootid])
    own = dict(exchange_xpos=data.xipos, exchange_xquat=data.xquat, exchange_body_velocity=speed,
               exchange_omega=omega)
    updates.update({name: _joined.keep(getattr(result, name), own[name], bad) for name in _RIGID})
    updates['qfrc_coupling'] = _joined.keep(result.qfrc_coupling, 0, bad)
    return data.replace(**updates)


def _advance(model, data, launch, held):
    """The step on a batch without a held row; the rows ``held`` (finite stand-ins) put no load on their bodies."""
    mesh, params = model.stat[_KEY]
    variant, constants = model.stat.get(_VARIANT, (None, {}))
    wet = variant == 'cloth_wet_anchor'
    current = _snapshot(mesh, data)
    dt = params['dt']
    trial = None
    if launch is None:
        from neuron_sim.cloth.core.cloth_step_entry import reference as entry
        from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as exchange
        from neuron_sim.coupling.exchange.coupling_generalized_load import reference as project
        from neuron_sim.coupling.exchange.coupling_history_reset import reference as history
        from neuron_sim.coupling.exchange.coupling_point_motion import reference as motion
        from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as merge

        if not wet:
            trial = entry.run(model, current)
    else:
        # The kernel modules need the kernel toolchain; only the simulator and trainium paths load them.
        from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
        from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry
        from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel as exchange
        from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as project
        from neuron_sim.coupling.exchange.coupling_history_reset import kernel as history
        from neuron_sim.coupling.exchange.coupling_point_motion import kernel as motion
        from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as merge

        if not wet:
            program = model.cache((_KEY, 'trial'), lambda: cloth_step_entry.build(batch.Bound(model.stat[_KEY])))
            trial = program.run(current, launch)

    reset = history.run(np.zeros(data.nenv, bool), None, EMPTY)
    if reset.history is not EMPTY or reset.claimed_slot is not EMPTY:
        raise ValueError('stateless cloth links cannot claim prior impulses')
    ids = np.broadcast_to(np.arange(model.nbody, dtype=np.int32), data.xipos.shape[:2])
    valid = np.ones_like(ids, bool)
    fixed = np.broadcast_to(~body_dof_mask(model).any(axis=1), ids.shape)
    identity = np.zeros_like(data.xquat)
    identity[..., 0] = 1
    omega = data.cvel[..., :3]
    options = {}
    if launch is not None:
        options = dict(launch=launch, program=model.cache(
            'cloth_boundary', lambda: motion.build((model.nbody, model.nbody))))
    boundary = motion.run(np.zeros_like(data.xipos), identity, data.subtree_com[:, model.body_rootid],
                          data.cvel[..., 3:], omega, ids, data.xipos, valid, valid, **options)
    frame = data.replace(exchange_xpos=boundary.point_position, exchange_xquat=data.xquat,
                         exchange_body_velocity=boundary.point_velocity, exchange_omega=omega,
                         cloth_seam_active=data.cloth_seam_active if wet else trial.seam_active)
    if _com_pass(model):
        # Offsets are measured from the model's centre of mass; follow a drawn or overridden one. The shifted
        # offsets serve this exchange only: exchange_local_offset is not an output.
        frame = frame.replace(exchange_local_offset=_record_offset(model, data))
    moved = None
    if variant == 'cloth_rigid_coupling':
        from neuron_sim.coupling.wiring import cloth_rigid_coupling

        loads = cloth_rigid_coupling.run(model, ports.inputs(frame), frame.cloth_mass, frame.cloth_fixed, fixed, dt,
                                         launch)
    elif wet:
        from neuron_sim.coupling.wiring import cloth_wet_anchor

        loads, moved = cloth_wet_anchor.run(model, ports.inputs(frame), frame.cloth_mass, frame.cloth_fixed, fixed,
                                            data.moisture, dt, constants, launch)
    else:
        if launch is not None:
            # a sheet without seams runs the exchange kernel without seam ports, as the trainium program does
            axes = (max(1, mesh.nnode), max(1, mesh.nface), mesh.nseam, max(1, model.nbody),
                    max(1, data.exchange_active.shape[1]))
            options['program'] = model.cache('cloth_exchange', lambda: exchange.build(axes))
        loads = exchange.run(**ports.inputs(frame), **options)
    # a held row, or one whose exchange came out non-finite, puts no load on its bodies
    quiet = held | _blown(loads, data.exchange_active)
    source = _quiet(merge.from_exchange('cloth', loads, data.exchange_attachment_id, data.exchange_body,
                                        data.exchange_active, 0., dt), quiet)
    args = data.xipos, fixed, 0., dt, (source,)
    if launch is None:
        merged = merge.run(*args)
    else:
        config, packed = merge.bind(*args)
        kernel = model.cache(('cloth_merge', config), lambda: merge.build(config))
        merged = merge.unpack(_execute(kernel, packed, launch), config)
    args = (model, data.cdof, data.subtree_com, ids, ids, merged.body_impulse, merged.angular_impulse,
            data.xipos, dt, valid, fixed)
    if moved is not None:
        if launch is None:
            coupling = project.run(*args).qfrc_coupling
        else:
            kernel = model.cache('cloth_project', lambda: project.build(model, model.nbody))
            coupling = _execute(kernel, project.pack(*args), launch).qfrc_coupling
        # The wet step has no hinge, seam or external load: that scratch of the step is zero.
        updates = {name: np.zeros_like(getattr(current, name)) for name in cloth.SCRATCH}
        updates.update(moved)
    elif launch is None:
        from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step as integrate

        coupling = project.run(*args).qfrc_coupling
        live = np.arange(mesh.nnode) < current.count[:, None]
        empty = np.empty((0, 3), int)
        result = integrate(empty, trial.triangle_force[:, :0], np.empty((0, 4), int), trial.bending_force[:, :0],
                           trial.total_force + loads.node_force, current.mass, current.position, current.velocity,
                           current.fixed | ~live, current.position, dt, target_velocity=np.where(
                               live[..., None], 0, current.velocity))
        updates = result._asdict()
    else:
        kernel = model.cache('cloth_project', lambda: project.build(model, model.nbody))
        coupling = _execute(kernel, project.pack(*args), launch).qfrc_coupling
        specs, kernel = model.cache('cloth_commit', lambda: _commit_program(mesh))
        values = dict(vars(current), total=trial.total_force, exchange=loads.node_force,
                      dt=np.broadcast_to(dt, current.mass.shape))
        updates = {name: value.reshape(getattr(current, name).shape) for name, value in
                   batch._run(kernel, batch._pack(specs, values, data.nenv), launch).items()}
    committed = (current if wet else trial).replace(**updates)
    outputs = {'cloth_' + name: getattr(committed, name) for name in cloth.BINDING.writes}
    outputs.update(zip(ports.WRITES, loads, strict=True))
    outputs['exchange_active_id'] = loads.active_id.astype(np.int32)
    if quiet.any():
        coupling = np.where(quiet[:, None], np.zeros((), coupling.dtype), coupling)
    return frame.replace(**outputs, qfrc_coupling=coupling)


def _build(model, G=1):
    if G != 1:
        raise ValueError('cloth coupling uses G=1')
    # The kernel modules need the kernel toolchain; only the simulator and trainium paths load them.
    from neuron_sim.runtime import conv as _conv

    return _conv.LocalPlan(lambda data, launch: _step(model, data, launch))


def _pack(mesh, snapshot, bodies, attachments, face_active):
    cloth.unpack(mesh, snapshot)
    shape = (snapshot.nenv, bodies, 3)
    zeros = np.zeros(shape, snapshot.dtype)
    rigid = dict(env_id=snapshot.env_id, xpos=zeros, xquat=np.zeros((*shape[:2], 4), snapshot.dtype),
                 body_velocity=zeros, omega=zeros)
    initial = ports.pack(mesh, snapshot, rigid, attachments, face_active=face_active)
    active = initial['exchange_active']
    targets = initial['exchange_body'][active]
    if np.any((targets < 0) | (targets >= bodies)):
        raise ValueError('invalid active body slot')
    for row, mask in zip(initial['exchange_attachment_id'], active, strict=True):
        keys = row[mask]
        if (keys < 0).any() or len(np.unique(keys)) != len(keys):
            raise ValueError('invalid or duplicate attachment ID')
    return {key: initial[key] for key in (*_CLOTH, *_LINKS)}


def resident_extension(mesh, snapshot, attachments, *, nbody, dt, face_active=True, **parameters):
    """Declare the resident step and its initial arrays, as used by enable() and ns.coupling.Options.

    The step runs in the ``coupling`` phase; declare it with ``_items(item)``, which adds the coupled
    acceleration that applies its ``qfrc_coupling``.
    """
    # The kernel modules need the kernel toolchain; only the simulator and trainium paths load them.
    from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident

    bound = cloth_step_entry.bind(mesh, dt=dt, **parameters)
    initial = _pack(mesh, snapshot, nbody, attachments, face_active)
    initial.update(resident.parameters(bound, snapshot.nenv))
    fields = resident.extension(mesh, nbody, initial['exchange_active'].shape[1]).state
    command = FieldSpec('cloth_seam_command', (mesh.nseam,), 'int', _PHASE, 'cloth_seam_command', zero=-1)
    force = FieldSpec('qfrc_coupling', ('nv',), 'real', _PHASE, 'qfrc_coupling')
    item = step_extension.StepExtension(resident.STEP, _PHASE, (*fields, command, force), exclusive='cloth',
                                        static_config=((_KEY, bound.model),))
    module = ModuleType(ops.label(resident.STEP.segment, 'kernel'))
    module.BINDING = resident.STEP
    module.build_resident = resident.build_resident
    if ops.provide(resident.STEP.segment, 'kernel', module).BINDING != resident.STEP:
        raise ValueError(f'conflicting segment: {module.__name__}')
    return item, initial


def enable(sim, mesh, snapshot, attachments, *, face_active=True, **parameters):
    """Bind cloth snapshot and exchange port inputs to a float32 Sim, using its timestep.

    The model needs no actuators: the cloth's load on the bodies goes to ``qfrc_coupling``.
    """
    if sim._device not in ('reference', 'sim', 'trn'):
        raise NotImplementedError('cloth coupling requires device cpu, simulator or trainium')
    if not mesh.nnode or not snapshot.nenv or snapshot.nenv != sim._data.nenv or any(
            data.dtype != np.float32 for data in (snapshot, sim._data)):
        raise ValueError('expected matching nonempty float32 batches')
    dt = np.float32(sim._model.opt.timestep)
    if np.float32(parameters.pop('dt', dt)) != dt:
        raise ValueError('cloth and rigid timesteps must match')
    if sim._device == 'trn':
        item, initial = resident_extension(mesh, snapshot, attachments, nbody=sim._model.nbody, dt=dt,
                                           face_active=face_active, **parameters)
        return step_extension.enable(sim, *_items(item), **initial)
    static = entry_host.bind_material(mesh, dt=dt, **parameters)
    initial = _pack(mesh, snapshot, sim._model.nbody, attachments, face_active)
    links = initial['exchange_active'].shape[1]
    fields = ports.extension(mesh, sim._model.nbody, links, segment=BINDING.segment).state
    force = FieldSpec('qfrc_coupling', ('nv',), 'real', _PHASE, 'qfrc_coupling')
    item = step_extension.StepExtension(BINDING, _PHASE, (*fields, force), exclusive='cloth',
                                        static_config=((_KEY, static),))
    role = 'reference' if sim._device == 'reference' else 'kernel'
    module = ModuleType(ops.label(BINDING.segment, role))
    module.BINDING = BINDING
    if role == 'reference':
        module.run = _step
    else:
        module.build = _build
    if ops.provide(BINDING.segment, role, module).BINDING != BINDING:
        raise ValueError(f'conflicting segment: {module.__name__}')
    step_extension.enable(sim, *_items(item), **initial)


def update(sim, attachments, *, snapshot=None, face_active=True):
    """Replace links; only devices cpu and simulator allow a replacement snapshot.

    On trn write cloth_seam_command each frame as int32: -1 keeps history,
    0 releases and 1 reconnects before the damage evaluation. Commands persist
    until overwritten, like the attachment inputs.
    """
    mesh, _ = sim._model.stat[_KEY]
    if sim._device == 'trn':
        if snapshot is not None:
            raise ValueError('resident motion is device-owned; use cloth_seam_command for seam changes')
        snapshot = mesh.data_class(sim._data.nenv, sim._data.dtype, **{
            spec.name: sim._data.spare['reset']['cloth_' + spec.name] for spec in cloth.FIELDS})
        values = _pack(mesh, snapshot, sim._model.nbody, attachments, face_active)
        return sim.write(**{key: values[key] for key in _LINKS})
    if snapshot is None:
        snapshot = _snapshot(mesh, sim._data)
    if not np.array_equal(snapshot.env_id, sim._data.cloth_env_id):
        raise ValueError('environment order must match the rigid batch')
    values = _pack(mesh, snapshot, sim._model.nbody, attachments, face_active)
    if values['exchange_active'].shape != sim._data.exchange_active.shape:
        raise ValueError('attachment capacity changed')
    sim._data = sim._data.replace(**values)
