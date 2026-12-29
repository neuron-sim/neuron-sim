"""Read-only, row-aligned world-point dynamics queries."""

from collections import Counter, defaultdict

import numpy as np

from neuron_sim.rigid.core.dynamics_query.static import (DERIVED, QUERY_SHAPES, RESIDENT, STATE, BodyFrame,
                                                          DynamicsQuery, Frame, body_records, resident_binding)
from neuron_sim.runtime import device_names
from neuron_sim.runtime.device_names import canonical


def extension():
    from neuron_sim.runtime.layout import FieldSpec
    from neuron_sim.runtime.step_extension import StepExtension

    state = tuple(FieldSpec(name, shape, 'int' if name == 'body_ids' else 'real', 'advance', name)
                  for name, shape in QUERY_SHAPES.items())
    return StepExtension(RESIDENT, 'advance', state)


def _resident(model, data, env, bodies, points):
    from neuron_sim.runtime import launcher, layout, step_extension
    from neuron_sim.runtime import device as _device
    from neuron_sim.sim import Sim

    if not isinstance(data, _device.DeviceData):
        raise TypeError('device trainium requires resident DeviceData')
    _single_partition(data)
    fields = data.fields.copy()
    item = extension()
    for spec in item.state:
        dtype = np.int32 if spec.kind == 'int' else np.float32
        fields[spec.name] = (layout.field_shapes(spec, model)[0], np.dtype(dtype))
    outputs = {name: np.empty((len(env), *fields[name][0]), data.dtype) for name in RESIDENT.writes}
    records = body_records(model)
    reads = (*STATE, *(() if records is None else records[1]))
    if len(env) and model.nv:
        scope = model if item in step_extension.declarations(model) else model.cache(
            (__name__, 'scope'), lambda: step_extension.with_extensions(model, item))
        key = (__name__, 'workspace')
        if key not in data.spare:
            buffers = {name: [None] for name in QUERY_SHAPES}
            data.spare[key] = _device.DeviceData(_device._ROWS, data.dtype, fields, buffers, {})
        view = data.spare[key]
        buffers = Sim._buffers(data.recorder)
        if records is None:
            program = launcher._resident_kernel(scope, view, RESIDENT)
        else:
            from neuron_sim.rigid.core.dynamics_query import kernel

            # The step's own body records feed the centre-of-mass pass, as in the step.
            program = launcher._resident_kernel(scope, view, resident_binding(model), kernel.build_resident)
        groups, occurrences = defaultdict(list), Counter()
        for index, row in enumerate(env):
            groups[int(row) // _device._ROWS, occurrences[row]].append(index)
            occurrences[row] += 1
        for (batch, _), indices in groups.items():
            lanes = env[indices] % _device._ROWS
            for name in reads:
                if name in program.specs:
                    view.tensors[name] = [data.tensors[name][batch]]
            for name, values in (('points', points), ('body_ids', bodies)):
                packed = np.zeros((_device._ROWS, *values.shape[1:]), values.dtype)
                packed[lanes] = values[indices]
                view.tensors[name][0] = buffers.write(array=packed, name=name, tensor=view.tensors[name][0])
            _device._resident_launch(program, view, _device._LaunchLog(), dict(bytes_in=0, uploads=0))
            for name, result in outputs.items():
                result[indices] = buffers.read(view.tensors[name][0])[lanes]
    return DynamicsQuery(outputs['jacp'].swapaxes(1, 2), outputs['jacr'].swapaxes(1, 2),
                         outputs['mass'], outputs['gravity'], outputs['coriolis'])


def _single_partition(data):
    """Refuse trainium state split across cores or placed with several environments per partition.

    These routes pack 128 rows of one core's resident state; a split simulation keeps its rows on each core.
    """
    from neuron_sim.errors import UnsupportedSettingError

    if getattr(data, 'shards', ()):
        raise UnsupportedSettingError('dynamics queries and inverse dynamics need one core on trainium; '
                                      f'this simulation is split across {len(data.shards)} cores')
    if getattr(data, 'envs_per_partition', 1) > 1:
        raise UnsupportedSettingError('dynamics queries and inverse dynamics need envs_per_partition 1 on '
                                      f'trainium; this simulation keeps {data.envs_per_partition}')


def _ids(values, limit, name):
    if isinstance(values, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise TypeError(f'{name} must not contain booleans')
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise TypeError(f'{name} must be a one-dimensional integer sequence')
    if np.any(ids < 0) or np.any(ids >= limit):
        raise IndexError(f'{name} out of range')
    return ids.astype(np.int32)


def query(model, data, body_ids, points, *, env_ids=None, device='reference') -> DynamicsQuery:
    """One body and world point per selected environment, in order (repeats allowed).

    Return jacp/jacr [N,3,nv], mass [N,nv,nv], gravity/coriolis [N,nv].
    The latter is the whole velocity-dependent bias (centrifugal and Coriolis forces, plus the
    tendon-armature bias of spatial tendons, as the step adds it).

    When the step uses per-environment body records (``ns.rigid.Options(body_override=...)`` or randomized
    body mass, centre of mass or inertia), mass, gravity and bias come from each environment's own
    records, as in the step.
    """
    device = canonical(device)
    if device not in ('reference', 'sim', 'trn'):
        raise ValueError(f'device must be {device_names.EXPECTED}')
    if device == 'sim' and data.dtype != np.float32:
        raise TypeError('sim requires float32')
    env = np.arange(data.nenv) if env_ids is None else _ids(env_ids, data.nenv, 'env_ids')
    bodies = _ids(body_ids, model.nbody, 'body_ids')
    count, width = len(env), model.nv
    points = np.asarray(points)
    if len(bodies) != count or points.shape != (count, 3) or points.dtype.kind not in 'iuf':
        raise ValueError('expected body_ids [N] and real world points [N,3]')
    points = points.astype(data.dtype, copy=False)
    if not np.isfinite(points).all():
        raise ValueError('world points must be finite')
    if device == 'trn':
        return _resident(model.cast(data.dtype), data, env, bodies, points)

    def placeholder(*shape, dtype=data.dtype):
        return np.broadcast_to(np.zeros((), dtype), (count, *shape))

    outputs = (placeholder(width, 3), placeholder(width, 3), placeholder(width, width),
               placeholder(width), placeholder(width))
    derived = (getattr(data, name) for name in DERIVED)
    columns = (*(getattr(data, name)[env] for name in STATE),
               *(placeholder(*field.shape[1:], dtype=field.dtype) for field in derived), points, bodies, *outputs)
    records = body_records(model)
    if records is None:
        frame = Frame(count, data.dtype, *columns)
    else:
        frame = BodyFrame(count, data.dtype, *columns,
                          *(np.asarray(getattr(data, name)[env]).astype(data.dtype, copy=False) for name in records[1]))
    if count and width:
        model = model.cast(data.dtype)
        from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES

        if device == 'reference':
            from neuron_sim.rigid.core.body_override_com_pos import reference as body_override_com_pos
            from neuron_sim.rigid.core.com_pos import reference as com_pos
            from neuron_sim.rigid.core.dynamics_query import reference as dynamics_query
            from neuron_sim.rigid.core.kinematics import reference as kinematics
            from neuron_sim.rigid.tendons.tendon import reference as tendon

            def execute(stage, current):
                return stage.run(model, current)

            def centre(current):
                return body_override_com_pos.run(model, current, {name: getattr(current, name) for name in OVERRIDES})
        else:
            from neuron_sim.rigid.core.body_override_com_pos import kernel as body_override_com_pos
            from neuron_sim.rigid.core.com_pos import kernel as com_pos
            from neuron_sim.rigid.core.dynamics_query import kernel as dynamics_query
            from neuron_sim.rigid.core.kinematics import kernel as kinematics
            from neuron_sim.rigid.tendons.tendon import kernel as tendon

            def execute(stage, current):
                return stage.build(model).simulate(current)

            def centre(current):
                return execute(body_override_com_pos, current)

        frame = execute(kinematics, frame)
        frame = centre(frame) if records is not None else execute(com_pos, frame)
        if np.any(model.tendon_armature):
            frame = execute(tendon, frame)
        frame = execute(dynamics_query, frame)
    return DynamicsQuery(frame.jacp.swapaxes(1, 2), frame.jacr.swapaxes(1, 2), frame.mass,
                         frame.gravity, frame.coriolis)


def dynamics_query(sim, body_ids, points, *, env_ids=None) -> DynamicsQuery:
    """Query a Sim without forwarding, stepping or modifying its Data.

    On trainium the simulation must sit on one core with ``envs_per_partition`` 1; otherwise this raises
    :class:`~neuron_sim.errors.UnsupportedSettingError`.
    """
    return query(sim._model, sim._data, body_ids, points, env_ids=env_ids, device=sim._device)


def inverse_dynamics(sim, qacc):
    """Return continuous qfrc_inverse at the current Trainium state.

    When the step uses per-environment body records (``ns.rigid.Options(body_override=...)`` or randomized
    body mass, centre of mass or inertia), the forces come from each environment's own records, as in the step.

    A model with constraint rows (joint limits, contacts, equalities, friction loss) gets the reaction of the rows
    at the requested acceleration, as on the cpu and simulator devices and MuJoCo's ``mj_inverse``: the passes of
    the forward pass that the rows and the smooth forces come from (:func:`_reaction_steps`: collision, contact
    material, constraint assembly and its row extensions, as the step runs them) run on the resident state, with
    every field they write in storage of the query's own, so no published tensor of the Sim is written.

    Parameters
    ----------
    sim : Sim
        A Sim on trainium with its state on one core and one environment per partition.
    qacc : ndarray
        ``(nenv, nv)`` joint accelerations in the Sim dtype.

    Returns
    -------
    ndarray
        ``(nenv, nv)`` joint forces that produce ``qacc`` at the current state.

    Raises
    ------
    NotImplementedError
        The Sim is not on trainium, or the model has tendon armature or ``INVDISCRETE``; the message names which.
        The cpu and simulator devices evaluate those.
    UnsupportedSettingError
        The state is split across cores (``ns.shards``) or packed several environments per partition
        (``ns.envs_per_partition``); also a NotImplementedError.
    TypeError
        ``qacc`` is not an array of the Sim dtype.
    ValueError
        ``qacc`` is not ``(nenv, nv)``.

    Every environment is computed on its own row: a row of ``qacc`` that is not finite (for example the
    stored acceleration of an environment that diverged) gives a result row that is not finite, and the
    other rows are unaffected, as on the cpu and simulator devices.
    """
    from neuron_sim.runtime import launcher, plan
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.core.inverse.static import constrained
    from neuron_sim.types import EnableBit

    data = sim._data
    if sim._device != 'trn':
        raise NotImplementedError('inverse_dynamics requires Trainium')
    _single_partition(data)
    model = sim._model
    reasons = [reason for reason, present in (
        ('tendon armature', np.any(model.tendon_armature)),
        ('INVDISCRETE', model.opt.enableflags & EnableBit.INVDISCRETE)) if present]
    if reasons:
        raise NotImplementedError(f'inverse dynamics on trainium needs continuous dynamics without tendon armature; '
                                  f'this model has {", ".join(reasons)}')
    if not isinstance(qacc, np.ndarray) or qacc.dtype != data.dtype:
        raise TypeError('qacc must be a float32 array')
    if qacc.shape != (data.nenv, model.nv):
        raise ValueError('expected qacc[nenv,nv]')
    if not qacc.size:
        return np.empty_like(qacc)
    view = _reaction_view(model, data) if constrained(model) else _smooth_view(model, data)
    _write_rows(view, 'qacc', qacc)
    launcher.set_recorder(data.recorder)
    if constrained(model):
        _run_reaction_steps(model, view)
    else:
        zero = plan.Step('zero', 'qfrc_constraint', 'acceleration', 'constraints')
        records = body_records(model)
        centre = 'com_pos' if records is None else records[0]
        # Tendon springs and dampers enter qfrc_passive from the tendon lengths and velocities, as in the step:
        # the tendon pass after the centre of mass, and the velocity pass (with the actuator moments it reads).
        tendons = ('tendon',) if model.ntendon else ()
        velocity = (*(('transmission',) if model.nu else ()), 'velocity') if model.ntendon else ()
        for stage in ('kinematics', centre, *tendons, 'crb', *velocity, 'com_vel', 'rne', 'passive', zero):
            launcher.run_segment(model, view, stage, device='trn')
    launcher.run_segment(model, view, 'inverse', device='trn')
    return _device.read(view, 'qfrc_inverse', np.arange(data.nenv), data.recorder)


def _smooth_view(model, data):
    """The query's own batch for a model without constraint rows: the state (and body records) of ``data``, every
    other field its own, allocated on the first query and reused."""
    from neuron_sim.runtime import device as _device

    key = (__name__, 'inverse')
    if key not in data.spare:
        tensors = {name: [None] * len(slots) for name, slots in data.tensors.items()}
        data.spare[key] = _device.DeviceData(data.nenv, data.dtype, data.fields, tensors, {}, recorder=data.recorder)
    view = data.spare[key]
    records = body_records(model)
    for name in (*STATE, *(() if records is None else records[1])):
        view.tensors[name] = data.tensors[name]
    return view


def _write_rows(view, name, values):
    """Write ``values`` (one row per environment) into the query's own tensors of ``name``, batch by batch."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.sim import Sim

    buffers = Sim._buffers(view.recorder)
    slots = view.tensors[name]
    for batch, start in enumerate(range(0, view.nenv, _device._ROWS)):
        rows = values[start:start + _device._ROWS]
        packed = np.zeros((_device._ROWS, *values.shape[1:]), values.dtype)
        packed[:len(rows)] = rows
        slots[batch] = buffers.write(array=packed, name=name, tensor=slots[batch])


def _step_ports(step):
    """``(reads, writes)``: the batch fields plan step ``step`` (a segment, an extension or a movement) reads and
    writes."""
    from neuron_sim.runtime import launcher, plan

    if step.kind == 'segment':
        try:
            binding = launcher._import(step.name, 'static').BINDING
        except launcher.MissingSegment:
            binding = launcher._import(step.name, 'kernel').BINDING
        return binding.reads, binding.writes
    if step.kind == 'extension':
        binding = step.extension.binding
        return (tuple(plan.batch_field(step.extension, port) for port in binding.reads),
                tuple(plan.batch_field(step.extension, port) for port in binding.writes))
    destination, _, source = step.name.partition('<-')
    return ((source.strip(),) if source else ()), (destination.strip(),)


def _reaction_steps(model):
    """The steps of ``model``'s forward pass that the trainium inverse with constraint rows runs, in plan order.

    The position and velocity stages of the step plan, pruned to the steps whose outputs the inverse kernel reads
    (``M``, ``qfrc_bias``, ``qfrc_passive``, the constraint rows and the contact friction), directly or through a
    later kept step: kinematics, the centre-of-mass pass the step uses, tendons, ``crb``, collision, contact
    material and constraint assembly with their extensions, ``com_vel``, ``rne`` and ``passive``. The camera and
    light pass, the factorization, sensors, actuation and the smooth acceleration do not enter the inverse and
    are left out; ``qacc`` is the requested acceleration.
    """
    from neuron_sim.runtime import plan
    from neuron_sim.rigid.core.inverse import kernel as inverse

    def build():
        schedule = plan.build_plan(model)
        steps = [step for step in schedule.steps
                 if step.stage in ('position', 'velocity') and step.group not in ('pre_step', 'coupling')]
        needed = set(inverse.build(model).input_names) - {'qacc'}
        kept = []
        for step in reversed(steps):
            reads, writes = _step_ports(step)
            if needed.intersection(writes):
                kept.append(step)
                needed = needed.difference(writes).union(reads)
        return tuple(reversed(kept))

    return model.cache((__name__, 'reaction steps'), build)


def _reaction_view(model, data):
    """The resident batch ``data`` with every field :func:`_reaction_steps` and the inverse write held in storage
    of the query's own (``data.spare``), allocated on the first query and reused; the fields they only read are
    the Sim's own tensors, read in place. The launches swap and allocate in the query's own spare and workspace
    storage too, so no tensor of the Sim is written.

    A field a step reads before any step writes it and also writes (the contact overflow flags and counters,
    which collision adds to) starts from the Sim's initial value, or zero, in the query's storage and then keeps
    what earlier queries added: those counters are the query's own, never published, and nothing the inverse
    reads depends on them.
    """
    from neuron_sim.runtime import launcher

    data = launcher.bind_batch(model, data)
    store = data.spare.setdefault((__name__, 'reaction'), dict(tensors={}, spare={}, workspaces={}))
    written = {'qacc', 'qfrc_inverse'}
    for step in _reaction_steps(model):
        written.update(_step_ports(step)[1])
    tensors = store['tensors']
    for name in written:
        tensors.setdefault(name, [None] * len(data.tensors[name]))
    zeros = {name: np.zeros((), data.fields[name][1]) for name in written if name not in data.initial}
    return data.replace(tensors={**data.tensors, **tensors}, spare=store['spare'], workspaces=store['workspaces'],
                        written=set(data.written), initial={**data.initial, **zeros})


def _run_reaction_steps(model, view):
    """Run :func:`_reaction_steps` on ``view`` as the trainium step runs them (a forward: extensions commit their
    forward outputs)."""
    from neuron_sim.runtime import launcher

    steps, resident = launcher._resident_steps(model, view, list(_reaction_steps(model)))
    frame = {}
    for index, step in enumerate(steps):
        if resident.get(index) is launcher._HOST_STAGE:
            launcher._run_host_stage(model, view, step, True)
        elif step.kind == 'extension':
            launcher._run_extension(model, view, step, frame, True, resident[index])
        else:
            launcher.run_segment(model, view, step.name if step.kind == 'segment' else step, device='trn')
