"""Adapters between the invocation patterns of the kernel roles and one operator call.

A kernel role is written in one of a few shapes. The functions here turn each shape into a plain
call. They add no computation: each one only chains calls that the unit and the runtime already
define, in the order the unit and the runtime define them.

==========  ================================================  ==========================
pattern     what the kernel role defines                      adapter
==========  ================================================  ==========================
entry       an array-level function next to ``build``         none: it is called as it is
prepared    ``prepare`` or ``bind``, and ``build``            :func:`prepared`
segment     ``build(model, G=1)`` for a stage of the step     :func:`segment`
schedule    ``build(model)`` returning a list of stages       :func:`segment`
ports       ``build(...)`` only                               :func:`launch_ports`
resident    ``build`` returning a resident plan or program    :func:`resident`
emitter     ``emit(cx, ...)`` only                            none: not callable alone
==========  ================================================  ==========================

Exact call sequences
--------------------
``entry`` (no adapter). ``ops.run("pbd_velocity_recovery", timestep, original_position,
projected_position, inv_mass, valid, device="simulator")`` calls the kernel role's
``pbd_velocity_recovery(...)`` with the same arguments. That function validates the arrays, calls
``build``, cuts batches with ``Kernel.batches`` and launches each with ``Kernel.simulate_batch``.

``prepared``. For ``texture_pyramid``: ``spec, data = bind(atlas, regions)``, ``kernel = build(spec)``,
``result = kernel.simulate(data)``, return ``{"rgb": result.rgb, "valid": result.valid}``. For a unit
whose ``bind`` returns data alone, such as ``action_slew_profile``: ``data = bind(ctrl, dt, ...)``,
``kernel = build(m=data.ctrl.shape[1])`` from the declared ``build_arguments``, then the same.

``segment`` and ``schedule``. ``launcher.run_segment(model, data, "com_pos", device=device)``. The
launcher finds the reference or the kernel by name, exactly as inside a simulation step, and for a
schedule runs the scheduled stages in order.

``ports``. ``kernel = ops.build("drive_power", nu=nu, nv=nv, group_slots=slots)``, then for every
batch of ``kernel.batches(data)``: ``kernel.simulate_batch(*batch)``; the output tiles are
concatenated and cut to the number of environments. A kernel that spans P > 1 partitions per
environment (``mpm_wide_step``) turns each output tile back into environments with
``kernel.placement(port).join``, as ``Kernel.simulate`` does.

``resident``. ``root = build(model)``; a plan is expanded against the base fields plus the declared
state of the step item that owns it (:func:`resident_program`); constant inputs that are not on the
device yet are uploaded; ``resident_plan.Bound(program, data).run()``, through the item's port names
when ``Sim.attach`` stored its fields under qualified names. Device only.

``emitter`` (no adapter). ``scatter_contact_geometry`` defines ``emit(cx, ...)`` and a host helper. It is
emitted inside the ``build`` of other kernels and cannot be called alone.

A schedule or a local plan cannot be launched port by port, and an emitter cannot be called at all:
:func:`launch_ports` and the registry raise ``DeviceUnavailable`` and say what to use instead.
"""

import re
from types import SimpleNamespace

import numpy as np

from neuron_sim.ops.registry import DeviceUnavailable

__all__ = ['evaluate', 'launch_ports', 'port_names', 'prepared', 'resident', 'resident_owner', 'resident_program',
           'run_resident', 'segment']

_PARTITIONS = 128
_EXPRESSION = re.compile(r'[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|\[\d+\])*')
_PART = re.compile(r'[A-Za-z_][A-Za-z0-9_]*|\[\d+\]')


def evaluate(expression, data):
    """Evaluate a ``build_arguments`` expression on the data a ``prepare`` function returned.

    An expression is an attribute path with optional integer indices: ``"ctrl.shape[1]"`` is
    ``data.ctrl.shape[1]`` and ``"nenv"`` is ``data.nenv``. Nothing else is accepted.
    """
    if not _EXPRESSION.fullmatch(expression):
        raise ValueError(f'unsupported build argument expression {expression!r}')
    value = data
    for part in _PART.findall(expression):
        value = value[int(part[1:-1])] if part.startswith('[') else getattr(value, part)
    return value


def prepared(prepare, build, build_arguments=()):
    """Return an array-level kernel call made from a unit's ``prepare`` (or ``bind``) and ``build``.

    The returned function takes the arguments of ``prepare`` and performs, in this order:

    1. ``bound = prepare(*args, **kwargs)``: the unit validates and broadcasts the caller's arrays.
    2. Without ``build_arguments``: ``spec, data = bound`` and ``kernel = build(spec)``.
       With ``build_arguments``: ``data = bound`` and ``kernel = build(**keywords)``, each keyword
       evaluated on ``data`` with :func:`evaluate`.
    3. ``result = kernel.simulate(data)``: all batches, reshaped to the host arrays in ``data``.
    4. Return ``{name: getattr(result, name) for name in kernel.writes}``.

    Example: ``texture_pyramid`` (``bind`` returns ``(spec, data)``); ``action_slew_profile``
    (``bind`` returns data, declared with ``build_arguments=(("m", "ctrl.shape[1]"),)``).
    """
    def call(*args, **kwargs):
        bound = prepare(*args, **kwargs)
        if build_arguments:
            data = bound
            kernel = build(**{keyword: evaluate(expression, data) for keyword, expression in build_arguments})
        else:
            try:
                spec, data = bound
            except (TypeError, ValueError):
                raise TypeError(f'{getattr(prepare, "__name__", "prepare")} did not return (spec, data); '
                                'the operator must declare build_arguments') from None
            kernel = build(spec)
        if not hasattr(data, 'dtype'):
            raise TypeError(f'{getattr(prepare, "__name__", "prepare")} returned {type(data).__name__}, not a batch: '
                            'Kernel.simulate needs a Data with dtype and a host array of every output')
        result = kernel.simulate(data)
        return {name: getattr(result, name) for name in kernel.writes}

    call.__name__ = getattr(prepare, '__name__', 'prepared')
    call.__doc__ = getattr(prepare, '__doc__', None)
    call.__wrapped__ = prepare
    return call


def segment(name, device):
    """Return ``stage(model, data)`` that runs one stage of the simulation step on ``device``.

    It performs ``launcher.run_segment(model, data, name, device=device)`` and returns the batch
    the launcher returns. ``device`` is ``'reference'``, ``'sim'`` or ``'trn'``. On ``'reference'`` the
    launcher calls the unit's reference ``run(model, data)``; on ``'sim'`` it builds the kernel
    and simulates it (a schedule runs its stages in order); on ``'trn'`` the batch is uploaded if
    it is not on the device yet and stays there. A missing implementation raises the launcher's
    ``MissingSegment``. ``model`` and ``data`` are the engine model and batch and must hold every
    field the stage reads.

    Example: ``com_pos`` (segment).
    """
    from neuron_sim.runtime.device_names import canonical

    device = canonical(device)

    def stage(model, data):
        from neuron_sim.runtime import executor, launcher

        if device == 'sim':
            # Pin the kernels of this stage to the simulator even inside an enclosing device block.
            with executor.using('sim'):
                return launcher.run_segment(model, data, name, device=device)
        return launcher.run_segment(model, data, name, device=device)

    stage.__name__ = name
    stage.__doc__ = f'Run the {name!r} stage of the simulation step on the engine model and batch.'
    return stage


def port_names(kernel):
    """Return ``(inputs, outputs)``: the physical port names of a built kernel, in call order."""
    reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    return tuple(reads), tuple(writes)


def launch_ports(kernel, ports):
    """Run a built kernel on one array per input port and return ``{output port: array}``.

    ``ports`` maps every input port name to an array whose first axis is the environment. The
    rest of each array must reshape to the port's physical tile ``(rows, width)``. The function
    performs, in this order:

    1. ``data = SimpleNamespace(nenv=nenv, **arrays)``.
    2. For every ``batch`` of ``kernel.batches(data)`` (128 environments times the kernel's group
       size, the last batch padded by repeating environment zero):
       ``outputs = kernel.simulate_batch(*batch)``.
    3. Each output tile ``(128, G, rows, width)`` becomes ``(128 * G, rows, width)``; the batches
       are concatenated and cut to ``nenv``.

    A kernel that spans P > 1 partitions per environment (``kernel.partitions``) lays every input out
    with ``kernel.placement(port).spread``, so one launch covers ``128 / P`` environments. Each output
    tile is turned back into environments with ``kernel.placement(port).join``, as ``Kernel.simulate``
    does. The tail of one environment is the tail of the input port of the same name when there is one;
    otherwise it is read from the tile, and a ``"wide"`` output then keeps its padding elements
    (``rows * P`` of them, see ``runtime.layout.TILES`` for what the padding holds); a wide output whose
    tile is not in the ``(rows, 1, wide_rows, *rest)`` form and has no input of the same name raises
    ValueError.

    The device is the one selected with ``runtime.executor.using``; ``ops.launch`` does that.
    Works for every object that is a kernel, including the result of a ``prepared`` build.
    Example: ``drive_power`` (built from sizes), ``texture_pyramid`` (built from its pyramid layout).
    """
    if not callable(getattr(kernel, 'batches', None)) or not callable(getattr(kernel, 'simulate_batch', None)):
        raise DeviceUnavailable(
            f'a {type(kernel).__name__} is not a kernel with ports and cannot be launched port by port. '
            'A schedule or a local plan runs as a stage: ops.run(name, model, data, device=...). '
            'A resident plan runs on device data: ops.run(name, model, data, device="trainium").')
    reads, writes = port_names(kernel)
    missing = [name for name in reads if name not in ports]
    unknown = [name for name in ports if name not in reads]
    if missing or unknown:
        raise TypeError(f'{kernel.segment}: missing ports {missing}, unknown ports {unknown}; expected {reads}')
    arrays = {name: np.asarray(ports[name]) for name in reads}
    if any(array.ndim < 1 for array in arrays.values()):
        raise ValueError(f'{kernel.segment}: every port needs the environment axis first')
    counts = sorted({array.shape[0] for array in arrays.values()})
    if len(counts) != 1 or counts[0] < 1:
        raise ValueError(f'{kernel.segment}: ports must agree on one or more environments, got {counts}')
    nenv = counts[0]
    data = SimpleNamespace(nenv=nenv, **arrays)
    wide = getattr(kernel, 'partitions', 1) != 1
    chunks = {name: [] for name in writes}
    for batch in kernel.batches(data):
        outputs = kernel.simulate_batch(*batch)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        for name, tile in zip(writes, outputs, strict=True):
            if wide:
                chunks[name].append(_join(kernel, name, tile, arrays.get(name)))
            else:
                chunks[name].append(_per_environment(tile, kernel.G))
    return {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}


def _per_environment(tile, group):
    """Reshape one physical output tile to one row per environment of its batch."""
    tile = np.asarray(tile)
    if tile.shape[:2] == (_PARTITIONS, group):
        return tile.reshape(_PARTITIONS * group, *tile.shape[2:])
    return tile.reshape(_PARTITIONS * group, -1)


def _join(kernel, name, tile, host=None):
    """The output tile of port ``name`` of a kernel with P > 1, as ``(kernel.batch_envs, *tail)``.

    ``host`` is the caller's input array of the same port name, or None. Its tail is the tail of one
    environment, as ``Kernel.simulate`` uses the host field. Without it the tail is read from the tile,
    whose leading axis holds the stored rows of the batch (``placement.rows()``):

    - a ``"replicated"`` or ``"compact"`` output keeps the rest of the tile, without a group axis of
      length 1, as the tail;
    - a ``"wide"`` output needs the tile form ``(rows, 1, wide_rows, *rest)`` that ``conv.Context`` lays
      out; its tail is ``(wide_rows * P, *rest)``, padding elements included. A wide tile in another form
      (a flattened row) cannot be put back without the environment's tail and raises ValueError.
    """
    placement = kernel.placement(name)
    envs = kernel.batch_envs
    tile = np.asarray(tile)
    if host is not None:
        return placement.join(tile, envs, tuple(host.shape[1:]))
    leading = placement.rows(kernel.G)
    grouped = tile.ndim >= 2 and tile.shape[:2] == (leading, 1)
    if tile.ndim < 1 or tile.shape[0] != leading:
        raise ValueError(f'{kernel.segment}: output {name} has tile shape {tile.shape}, which does not hold '
                         f'{leading} stored rows of {envs} environments')
    row = tile.shape[2:] if grouped else tile.shape[1:]
    if not placement.wide:
        return placement.join(tile, envs, tuple(row))
    if not grouped or not row:
        raise ValueError(f'{kernel.segment}: the wide output {name} has tile shape {tile.shape}; its environment '
                         'layout cannot be read from it. Pass an input port of the same name, or run the kernel '
                         'with kernel.simulate(data)')
    return placement.join(tile, envs, (row[0] * placement.partitions, *row[1:]))


def resident_owner(model, ports, binding=None):
    """The declared step item whose state the resident root with ``ports`` reads and commits, or None.

    ``ports`` are the root's input and commit names; ``binding`` is the unit's ``BINDING`` when known.
    The item is found in this order, among the declared ``StepExtension`` items of ``model``:

    1. the item whose binding is ``binding``;
    2. the item whose binding has the same reads and writes as ``binding`` (a resident unit declares its
       own segment name over the ports of the step it replaces, as ``cloth_resident`` does);
    3. otherwise, when some port is not a ``layout.table`` field, the item whose ports hold all such ports
       (carried state only when no other item does).

    Returns None when the root reads and commits only ``layout.table`` fields and nothing matched.
    Raises ValueError when two items match in the same step of this order: the call does not guess.
    """
    from neuron_sim.runtime import layout, plan

    items = [item for item in plan.declarations(model) if isinstance(item, plan.StepExtension)]
    found = []
    if binding is not None:
        found = [item for item in items if item.binding == binding]
        if not found:
            found = [item for item in items
                     if (item.binding.reads, item.binding.writes) == (binding.reads, binding.writes)]
    if not found:
        extra = set(ports) - layout.table(model).keys()
        if not extra:
            return None
        found = [item for item in items if extra <= {*item.binding.reads, *item.binding.writes}]
        if len(found) > 1:
            found = [item for item in found if not isinstance(item, plan.CarriedState)] or found
    if len(found) > 1:
        names = ', '.join(sorted(item.binding.segment for item in found))
        raise ValueError(f'the resident root with ports {sorted(ports)} could belong to more than one declared '
                         f'step item ({names}); build it with ops.build and pass the unit binding to run_resident')
    return found[0] if found else None


def _root_ports(root):
    from neuron_sim.runtime import resident_plan

    if isinstance(root, resident_plan.Program):
        return (root.specs.keys() - root.slots.keys()) | root.commits.keys()
    return root.inputs.keys() | root.outputs.keys()


def resident_program(model, root, binding=None):
    """Return ``(program, item)``: the resident Program of ``root`` and the declared item that owns it.

    ``item`` is :func:`resident_owner` of the root's ports (None when the root reads only
    ``layout.table`` fields). A ``resident_plan.Program`` is returned as it is. A ``resident_plan.Plan``
    is expanded the way the step expands a declared item's resident Plan: with no owning item,
    ``resident_plan.build(model, root)``; with one, ``resident_plan.build(launcher.resident_scope(model,
    item.binding), root)``, so the topic's declared state resolves by its port names, also when
    ``Sim.attach`` stored it under a qualified name. Runs on the host only; nothing is launched.
    """
    from neuron_sim.runtime import launcher, resident_plan

    if not isinstance(root, (resident_plan.Program, resident_plan.Plan)):
        raise TypeError(f'expected a resident plan or program, not a {type(root).__name__}')
    item = resident_owner(model, _root_ports(root), binding)
    if isinstance(root, resident_plan.Program):
        return root, item
    if item is None:
        return resident_plan.build(model, root), item
    return resident_plan.build(launcher.resident_scope(model, item.binding), root), item


def run_resident(model, data, root, binding=None):
    """Run a resident plan or program once on device-resident ``data`` and return its launch records.

    ``root`` is what a resident unit's ``build`` returned; ``binding`` is the unit's ``BINDING`` (given by
    :func:`resident`), used to find the declared item that owns the root. The function performs, in
    this order:

    1. ``program, item = resident_program(model, root, binding)``: a ``resident_plan.Plan`` is expanded
       against the base fields plus the declared state of ``item``; a ``resident_plan.Program`` is used
       as it is.
    2. When ``item`` stores ports under other batch fields (``Sim.attach`` qualified ``position`` to
       ``cloth_position`` because another topic declares ``position``), the program runs on
       ``launcher.port_view(model, data, item.binding)``, the batch with those fields also under the port
       names.
    3. ``device._stage_inputs(data, inputs, None)`` uploads the program's constant inputs that are
       still deferred (by their batch field names), as the device dispatch does before a resident launch.
    4. ``resident_plan.Bound(program, view).run()`` compiles the leaves, executes every batch and
       swaps the committed fields into the view.
    5. Every committed tensor list is put back into ``data`` under its batch field and marked written.

    ``data`` must be the device batch of a ``Sim`` created on the device. There is no simulator form.
    A batch split across cores (``ns.shards``) and a batch packed with ``envs_per_partition`` above 1 raise
    :class:`~neuron_sim.errors.UnsupportedSettingError` (also a NotImplementedError) before any input is staged.
    """
    from neuron_sim.runtime import device, launcher, resident_plan

    program, item = resident_program(model, root, binding)
    if not isinstance(data, device.DeviceData):
        raise TypeError('a resident composition needs the device-resident batch of a Sim on the device')
    if data.shards:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('a resident composition called by name runs on one core; the batch is '
                                      'sharded')
    if getattr(data, 'envs_per_partition', 1) > 1:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('a resident composition called by name needs envs_per_partition 1; '
                                      'envs_per_partition > 1 runs only the whole fused step')
    stored = {} if item is None else launcher._stored(model, item.binding)
    inputs = program.specs.keys() - program.slots.keys()
    device._stage_inputs(data, {stored.get(name, name) for name in inputs}, None)
    if not stored:
        return resident_plan.Bound(program, data).run()
    view = launcher.port_view(model, data, item.binding).replace(written=set())
    launches = resident_plan.Bound(program, view).run()
    for name in program.commits:
        field = stored.get(name, name)
        data.tensors[field] = view.tensors[name]
        data.written.add(field)
    return launches


def _binding(name):
    """The ``BINDING`` of the unit ``name``'s kernel role, or None."""
    from neuron_sim.ops.registry import MissingOperator, locate

    try:
        return getattr(locate(name, 'kernel'), 'BINDING', None)
    except MissingOperator:
        return None


def resident(build, name='resident'):
    """Return ``composition(model, data, *arguments, **options)`` for a resident unit's ``build``.

    It performs ``root = build(model, *arguments, **options)`` and then
    ``run_resident(model, data, root, binding)``, where ``binding`` is the ``BINDING`` of the unit
    ``name`` (``ops.locate(name, 'kernel').BINDING``; None when ``name`` is not a unit or has none).
    ``name`` also labels the function. Example: ``pbd_resident`` (``build(model)``).

    A unit whose ``build`` does not take the model first (``fem_rigid_resident``,
    ``sph_rigid_resident``) is built with ``ops.build`` and run with :func:`run_resident`.
    """
    def composition(model, data, *arguments, **options):
        return run_resident(model, data, build(model, *arguments, **options), _binding(name))

    composition.__name__ = name
    composition.__doc__ = f'Build the resident composition {name!r} for the model and run it once on device data.'
    return composition
