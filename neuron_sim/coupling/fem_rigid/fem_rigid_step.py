"""Opt-in, left-sampled FEM substeps and one rigid settlement.

The link runs in the ``coupling`` phase, after the velocity pass and before the acceleration: its load on the
bodies goes to ``qfrc_coupling`` only, and the coupled acceleration (step_physics_hooks.coupled_acceleration)
adds it to the applied forces. So the model needs no actuators, and ``qfrc_actuator`` (and the actuator force
sensors) carry the drives alone.

The attachment anchors are measured from the model's centres of mass (``body_ipos``). A centre-of-mass pass
(any ``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) moves ``xipos`` to the record centre
of mass; the host step then places the anchors from ``xpos + xmat @ body_ipos`` (:func:`_anchor_frame`), so
they stay on the body, and the resident (trainium) step is refused next to such a pass (:func:`_refuse_com_pass`).

A mesh whose elastic step does not fit one SBUF partition runs on the wide path on the simulator
(``extension(..., partitions=128)``, which ``scene.build`` passes): the material response is the four wide stages
of ``fem_resident`` (one environment over the 128 partitions of a launch), the link exchange keeps the links and
bodies whole in every partition and meets the mesh nodes on the matrix engine
(``fem_rigid_exchange.kernel._build_wide``), and the commit and the field sums are wide kernels
(:func:`_wide_nodal`, :func:`_wide_adder`). Node sums add in the matrix engine's order, so the wide link matches the
reference device to float32 rounding, not bit for bit. Material history, the ``fem_rigid_attachment`` variant,
link terms and device trainium keep one partition and are refused on the wide path: history and trainium by
:func:`_link_partitions`, link terms, ``temperature`` and variants by ``coupling.solver._fem_rigid_wide_extras``
(the variant also by ``coupling.solver._fem_rigid``).

A diverged environment does not stop the batch. An environment whose FEM holds a NaN or an Inf in the position or
velocity of a node (:func:`diverged`), or whose bodies hold one in a field the step reads from the rigid side
(``xipos``, ``xquat``, ``cvel``, ``subtree_com``, ``cdof``, ``xpos``, ``xmat``), is held on cpu and simulator: the
operators see a finite stand-in for the row, the row keeps its FEM state, its link traces show no exchange
(``link_active_id`` -1, zero vectors), its ``substep_position`` repeats its position, and it puts no load on its
bodies (``qfrc_coupling`` and the impulses zero). ``fem_frame`` advances in every row.
A row whose link loads come out non-finite in the step puts no load on its bodies either; its FEM takes the step,
so a read shows the diverged nodes and :func:`diverged` names it. When every environment is held only
``fem_frame`` advances. On trainium the resident program holds a row whose body pose is not finite in the same way
(it reads ``xipos``, ``xquat``, ``cvel``, ``subtree_com`` and ``cdof``, not ``xpos`` or ``xmat``), except that the
row's other material outputs (strains, stresses, forces) are left as the step computed them
(``fem_rigid_resident.frame``). It goes on stepping a row whose FEM diverged; that row's load on the bodies is zero
whenever it is not finite. ``sim.solver('coupling').diverged()`` names the row on every device and ``Sim.reset`` of
the environment recovers it.
"""

import dataclasses
from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.fem_rigid import fem_rigid_ports as ports
from neuron_sim.runtime import layout, step_extension
from neuron_sim.fem.core import step_fem
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.coupling.fem_rigid import fem_rigid_substep_windows as clock
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import Binding, Model, make_data_class

OPERATOR = Operator(
    name="fem_rigid_step",
    summary="Opt-in, left-sampled FEM substeps and one rigid drive settlement.",
    reference=(),
    kernel=(),
    static=(),
    host=("diverged", "extension", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

_Sum = make_data_class(('left', 'right', 'total'))
_RIGID = ('xipos', 'xquat', 'cvel', 'subtree_com', 'cdof', 'xpos', 'xmat')
_IMPULSES = ('body_impulse', 'angular_impulse', 'support_impulse', 'support_angular_impulse')
_VARIANT = __name__ + '.variant'
# Partitions per environment of the wide link: the wide FEM path of step_fem and build_fem (one environment per
# launch).
_WIDE = 128
_NODAL_PORTS = ('element_force', 'valid', 'external_force', 'inv_mass', 'fixed', 'position', 'velocity', 'dt')
_NodalData = make_data_class(_NODAL_PORTS + ('internal_force', 'total_force'))


def _adder(width, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(group)
    context.binary('add', context.temp(width, 1), context.temp(width, 1))
    shape = context.shapes[0]
    context.instructions['DMA'] = 3

    @nki.jit
    def add(left, right):
        first = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        second = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        total = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        output = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=first, src=left)
        nisa.dma_copy(dst=second, src=right)
        nisa.tensor_tensor(dst=total, data1=first, data2=second, op=nl.add, engine=nisa.vector_engine)
        nisa.dma_copy(dst=output, src=total)
        return output

    return _conv.Kernel('fem_rigid_add', ('left', 'right'), ('total',), group, context.instructions,
                        context.slot_bytes, add, (shape, shape))


def _wide_adder(width):
    """``_adder`` on the wide layout: the ``width`` values of one environment over the 128 partitions of a launch
    (``ceil(width / 128)`` rows), so a field sum of a mesh beyond one partition fits. Elementwise, so the sums
    are the same bits as ``_adder``'s."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(1, _WIDE)
    rows = layout.wide_rows(width, _WIDE)
    context.binary('add', context.temp(rows, 1), context.temp(rows, 1))
    shape = context.shapes[0]
    context.instructions['DMA'] = 3

    @nki.jit
    def add(left, right):
        first = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        second = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        total = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        output = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=first, src=left)
        nisa.dma_copy(dst=second, src=right)
        nisa.tensor_tensor(dst=total, data1=first, data2=second, op=nl.add, engine=nisa.vector_engine)
        nisa.dma_copy(dst=output, src=total)
        return output

    return _conv.Kernel('fem_rigid_add', ('left', 'right'), ('total',), 1, context.instructions,
                        context.slot_bytes, add, (shape, shape), partitions=_WIDE,
                        port_tiles=dict.fromkeys(('left', 'right', 'total'), 'wide'))


def _wide_nodal_emit(cx, xs, corners, element_force, valid, external_force, inv_mass, fixed, position, velocity,
                     dt):
    """``fem_nodal_step.emit`` on wide tiles: the masked corner forces summed into the nodes on the matrix engine
    (``fem_resident._scatter_corners``), then the same node update. Returns internal, total, position, velocity."""
    import nki.language as nl

    from neuron_sim.fem.core import fem_resident

    local = cx.temp(*element_force.shape)
    cx.issue('fill', local, local, 0.)
    for col in range(12):
        cx.issue('copy_if', local.cols(col), element_force.cols(col), valid)
    internal = fem_resident._scatter_corners(cx, xs, local, corners, 3)
    cx.release(local)
    total = cx.binary('add', internal, external_force)
    moved = cx.temp(*position.shape)
    speed = cx.temp(*velocity.shape)
    magnitude = cx.binary('mask_bits', dt, 0x7fffffff)
    hold = cx.temp(*dt.shape, nl.int32)
    cx.issue('le', hold, magnitude, 0.)
    cx.release(magnitude)
    cx.issue('copy_if', hold, fixed, fixed)
    for axis in range(3):
        new_v, new_x = speed.cols(axis), moved.cols(axis)
        cx.issue('mul', new_v, inv_mass, total.cols(axis))
        cx.issue('mul', new_v, dt, new_v)
        cx.issue('add', new_v, velocity.cols(axis), new_v)
        cx.issue('mul', new_x, dt, new_v)
        cx.issue('add', new_x, position.cols(axis), new_x)
        cx.issue('copy_if', new_v, velocity.cols(axis), hold)
        cx.issue('copy_if', new_x, position.cols(axis), hold)
    cx.release(hold)
    return internal, total, moved, speed


def _wide_nodal(mesh):
    """The node update of the link's commit (``fem_nodal_step``) at ``layout.partitions(mesh)`` partitions per
    environment: every port a wide field (``valid`` pads with 0), the corner table (``fem_resident._layout``)
    loaded as a constant. Run it with :func:`_run_wide_nodal`."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.fem.core import fem_resident
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    partitions = layout.partitions(mesh)
    xs = fem_resident._layout(np.asarray(mesh.tets), mesh.nnode, partitions)
    cx = _conv.Context(1, partitions)
    widths = {'element_force': 12, 'external_force': 3, 'position': 3, 'velocity': 3}
    tiles = {name: cx.temp(xs.tet_rows if name in ('element_force', 'valid') else xs.node_rows, widths.get(name, 1),
                           nl.int32 if name in ('valid', 'fixed') else nl.float32) for name in _NODAL_PORTS}
    corners = cx.temp(xs.tet_rows, 4)
    table = xs.corners.reshape(cx.shapes[corners.slot]).copy()
    outputs = tuple(tile.slot for tile in _wide_nodal_emit(cx, xs, corners, **tiles))
    declared = fem_resident._declared_bytes('rigid_nodal', cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(_NODAL_PORTS)
    cx.instructions['DMA'] += count + 1 + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        nisa.dma_copy(dst=slots[count], src=_conv.shared_constant(table))
        exchange.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    types = tuple(np.int32 if name in ('valid', 'fixed') else np.float32 for name in _NODAL_PORTS)
    writes = ('internal_force', 'total_force', 'position', 'velocity')
    return _conv.Kernel('fem_rigid_nodal', _NODAL_PORTS, writes, 1, cx.instructions, declared, kernel,
                        shapes[:count], types, partitions=partitions,
                        port_tiles=dict.fromkeys(_NODAL_PORTS + writes, 'wide'), port_fills={'valid': 0.})


def _run_wide_nodal(kernel, element_force, valid, external_force, inv_mass, fixed, position, velocity, dt):
    """``fem_nodal_step``'s ``run`` for a :func:`_wide_nodal` kernel: one launch per ``128 / P`` environments, each
    field laid out by its placement and joined back."""
    from neuron_sim.fem.core.fem_nodal_step.reference import FemNodalStep

    nenv, nodes = position.shape[:2]
    elements = (nenv, element_force.shape[1])
    data = _NodalData(nenv, position.dtype, element_force=element_force, valid=np.broadcast_to(valid, elements),
                      external_force=external_force, inv_mass=np.broadcast_to(inv_mass, (nenv, nodes)),
                      fixed=np.broadcast_to(fixed, (nenv, nodes)), position=position, velocity=velocity,
                      dt=np.broadcast_to(dt, (nenv, nodes)), internal_force=np.empty_like(position),
                      total_force=np.empty_like(position))
    result = kernel.simulate(data)
    return FemNodalStep(result.internal_force, result.total_force, result.position, result.velocity)


def _build(model, G=1):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as coupling_generalized_load
    from neuron_sim.coupling.exchange.coupling_point_motion import kernel as coupling_point_motion
    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as coupling_wrench_merge
    from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import kernel as fem_rigid_exchange
    from neuron_sim.fem.core import fem_step_entry

    model = model.cast(np.float32)
    links, _, history = model.stat[__name__]
    mesh = model.stat[__name__ + '.mesh']
    variant = model.stat.get(_VARIANT)
    wide = layout.partitions(mesh) > 1
    if wide and (history or variant or G != 1):
        raise ValueError('fem_rigid_step: the wide path needs G=1, the elastic advance and the default exchange; '
                         'material history and the fem_rigid_attachment variant keep one partition per environment')
    material = fem_step_entry.build(mesh, G, history=history)
    if wide:
        nodal = model.cache((__name__, 'wide_nodal'), lambda: _wide_nodal(mesh))
        sample = fem_rigid_exchange._cached_wide(links)
    else:
        nodal = fem_nodal_step.build(mesh.tets, mesh.nnode, G)
        sample = None if variant else fem_rigid_exchange.build(links, G)
    motion = coupling_point_motion.build((model.nbody, model.nbody), G)
    projection = coupling_generalized_load.build(model, G=G)

    def run(data, launch):
        def routed(kernel):
            leaf = copy(kernel)
            leaf.simulate_batch = partial(launch, kernel)
            return leaf

        def add(left, right):
            width = left[0].size
            if wide:
                kernel = model.cache((__name__, 'wide_add', width), lambda: _wide_adder(width))
                flat = tuple(value.reshape(len(value), width) for value in (left, right))
                total = routed(kernel).simulate(_Sum(data.nenv, data.dtype, *flat, np.empty_like(flat[0]))).total
                return total.reshape(left.shape)
            kernel = model.cache((__name__, 'add', width, G), lambda: _adder(width, G))
            return routed(kernel).simulate(_Sum(data.nenv, data.dtype, left, right, np.empty_like(left))).total

        def merge(*args):
            layout, batch = coupling_wrench_merge.bind(*args)
            kernel = model.cache((__name__, 'merge', G), lambda: coupling_wrench_merge.build(layout, G))
            return coupling_wrench_merge.unpack(routed(kernel).simulate(batch), layout)

        def project(*args):
            batch = coupling_generalized_load.pack(model, *args)
            return coupling_generalized_load.unpack(routed(projection).simulate(batch))

        if variant == 'fem_rigid_attachment':
            from neuron_sim.coupling.wiring import fem_rigid_attachment

            exchange = partial(fem_rigid_attachment.run, model, links, mesh.reference, launch=launch)
        else:
            exchange = routed(sample).simulate
        if wide:
            # the staged form of the wide stages launches its kernels itself; the commit is the wide nodal kernel
            respond, update = partial(_respond, material, launch=launch), partial(_run_wide_nodal, routed(nodal))
        else:
            respond, update = routed(material).simulate, routed(nodal).run
        return _run(model, data, partial(coupling_point_motion.run, program=motion, launch=launch),
                    exchange, respond, update, add, coupling_wrench_merge.from_exchange, merge, project)

    return _conv.LocalPlan(run)


def _respond(material, nodes, *, launch):
    """The material response of the wide path: the staged ``fem_step_entry`` plan run on host ``nodes``."""
    return material.run(nodes, launch)


def _numpy_ref(model, data):
    from neuron_sim.coupling.exchange.coupling_generalized_load import reference as coupling_generalized_load
    from neuron_sim.coupling.exchange.coupling_point_motion import reference as coupling_point_motion
    from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as coupling_wrench_merge
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
    from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step

    links, _, history = model.stat[__name__]
    mesh = model.stat[__name__ + '.mesh']
    exchange = partial(fem_rigid_exchange.run, links)
    if model.stat.get(_VARIANT) == 'fem_rigid_attachment':
        from neuron_sim.coupling.wiring import fem_rigid_attachment

        exchange = partial(fem_rigid_attachment.run, model, links, mesh.reference)
    return _run(model, data, coupling_point_motion.run, exchange,
                partial(step_fem._run, mesh, history=history), partial(fem_nodal_step, mesh.tets), np.add,
                coupling_wrench_merge.from_exchange, coupling_wrench_merge.run,
                partial(coupling_generalized_load.run, model))


def _com_pass(model):
    """True when the model declares a centre-of-mass pass: ``xipos`` then follows the per-environment record."""
    from neuron_sim.runtime import plan

    return any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
               for item in plan.declarations(model))


def _refuse_com_pass(sim):
    """Refuse the resident (trainium) step next to a centre-of-mass pass.

    The resident step places the anchors from ``xipos``, measured from the model's centre of mass, so a drawn
    or overridden centre of mass would pull the attached nodes toward a point off the tie point on the body.
    """
    from neuron_sim.errors import UnsupportedSettingError

    if sim._device == 'trn' and _com_pass(sim._model):
        raise UnsupportedSettingError(
            'coupling Options.links: the fem-rigid link on device "trainium" places its attachment anchors from the '
            "model's centre of mass; it cannot run with per-environment body records (any ns.randomize.Options, "
            'which declares them even with material ranges only, or ns.rigid.Options(body_override=True)); '
            'use device "cpu" or "simulator"')


def _anchor_frame(model, data):
    """The world point each body's anchors are measured from: the model's centre of mass ``body_ipos``.

    Without a centre-of-mass pass this is ``xipos``. With one, ``xipos = xpos + xmat @ ipos`` follows the record
    ``ipos``, and the anchors (``local_anchor``, measured from ``body_ipos``) are placed from
    ``xpos + xmat @ body_ipos``, which keeps them at their tie points on the body.
    """
    if not _com_pass(model):
        return data.xipos
    xmat = data.xmat.reshape(data.nenv, model.nbody, 3, 3)
    ipos = np.asarray(model.body_ipos, data.dtype)
    return (data.xpos + np.einsum('ebij,bj->ebi', xmat, ipos)).astype(data.dtype)


def diverged(state):
    """(env,) bool: the environments whose FEM holds a NaN or an Inf in the position or velocity of a node.

    ``state`` is the link state (a mapping such as ``sim.solver('coupling').read()`` returns) or the step batch.
    Every node counts: the mesh is the same in every environment, so no node is padding.
    """
    get = state.get if isinstance(state, Mapping) else (lambda name: getattr(state, name))
    position, velocity = np.asarray(get('position')), np.asarray(get('velocity'))
    return ~(np.isfinite(position).all(axis=(1, 2)) & np.isfinite(velocity).all(axis=(1, 2)))


def _held(data):
    """(env,) bool: the rows the step holds: :func:`diverged`, or a non-finite rigid field of ``_RIGID``."""
    bad = diverged(data)
    for name in _RIGID:
        value = np.asarray(getattr(data, name))
        bad = bad | ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    return bad


def _fed(data, bad):
    """The batch with the rows ``bad`` replaced by a finite row (``_joined.stand_in``); ``env_id`` and
    ``fem_frame`` stay, since the link frame refuses a repeated environment identity."""
    if not bad.any():
        return data
    from neuron_sim.coupling.wiring import _joined

    names = [item.name for item in dataclasses.fields(data)
             if item.name not in ('nenv', 'dtype', 'env_id', 'fem_frame')]
    return data.replace(**{name: _joined.stand_in(getattr(data, name), bad) for name in names})


def _quiet(source, quiet):
    """``source`` with no active slot, and zero point and reaction, in the rows ``quiet``: those rows put no load
    on their bodies and the merge never sees their values."""
    from neuron_sim.coupling.wiring import _rigid

    # the merge kernel's from_exchange gives a probe around the source on the simulator; _rigid.quiet takes both
    return _rigid.quiet(source, quiet)


def _run(model, data, motion, sample, material, nodal, add, source, merge, project):
    """One frame of the link; holds a diverged row (module docstring).

    Each row counts its own frames in ``fem_frame`` (``Sim.reset`` of a row restarts its count). The substep
    schedule is the same at every frame (``fem_rigid_substep_windows.build_windows`` uses the frame number as a
    version label only), so rows whose counts differ step together.
    """
    bad = _held(data)
    result = data if bad.all() else _advance(model, _fed(data, bad), bad, motion, sample, material, nodal, add,
                                             source, merge, project)
    if not bad.any():
        return result
    from neuron_sim.coupling.wiring import _joined

    _, _, history = model.stat[__name__]
    # the FEM state the step reads keeps its value
    updates = {name: _joined.keep(getattr(result, name), getattr(data, name), bad) for name in _outputs(history)}
    updates.update({'link_' + spec.name: _joined.keep(getattr(result, 'link_' + spec.name), spec.zero, bad)
                    for spec in exchange.WRITES})
    updates.update({name: _joined.keep(getattr(result, name), 0, bad) for name in (*_IMPULSES, 'qfrc_coupling')})
    held = np.broadcast_to(data.position[:, None], data.substep_position.shape)
    updates['substep_position'] = _joined.keep(result.substep_position, held, bad)
    updates['fem_frame'] = data.fem_frame + 1
    return data.replace(**updates)


def _advance(model, data, held, motion, sample, material, nodal, add, source, merge, project):
    """The frame on a batch without a held row; the rows ``held`` (finite stand-ins) put no load on their bodies."""
    links, edges, history = model.stat[__name__]
    scalar = np.dtype(data.dtype).type
    interval = scalar(model.opt.timestep)
    rows = tuple(clock.Partition(key, edges, (0, edges[-1])) for key in data.env_id)
    config = clock.StepConfig(interval, edges[-1], rows)
    step = int(data.fem_frame.min())
    windows = clock.build_windows(config, step)
    settlements = clock.SettlementCursor(step).commit(config, windows)
    nodes = state.FemData(data.nenv, data.dtype, **{spec.name: getattr(data, spec.name) for spec in state.FIELDS})
    slots = np.broadcast_to(np.arange(model.nbody, dtype=np.int32), data.body_fixed.shape)
    identity = np.zeros_like(data.xquat)
    identity[..., 0] = 1
    omega = data.cvel[..., :3]
    # The exchange places each anchor at frame + rotate(local_anchor, xquat), with the velocity of the body at
    # frame; the merged loads below take their moments from the anchor points about xipos.
    frame = _anchor_frame(model, data)
    com = motion(np.zeros_like(data.xipos), identity, data.subtree_com[:, model.body_rootid],
                 data.cvel[..., 3:], omega, slots, frame, True, True)
    bodies = SimpleNamespace(xpos=frame, xquat=data.xquat, body_velocity=com.point_velocity,
                             omega=omega, body_fixed=data.body_fixed)
    ledger = ports.Frame(links, len(edges) - 1)
    positions = []
    for index, advance in enumerate(windows.advances[0]):
        entry = ledger.read(index, nodes, bodies, data)
        result = sample(entry)
        ledger.stage(result)
        dt = np.full_like(nodes.dt, advance.dt)
        response = material(nodes.replace(dt=dt))
        force = response.element_force if history else add(response.elastic_force, response.viscous_force)
        load = result.node_force if history else add(response.nodal_load, result.node_force)
        moved = nodal(force, nodes.valid, load, response.inv_mass, nodes.fixed, nodes.position, nodes.velocity, dt)
        nodes = response.replace(position=moved.position, velocity=moved.velocity, total_force=moved.total_force)
        if not history:
            nodes = nodes.replace(reaction=add(response.reaction, result.node_reaction))
        positions.append(nodes.position)
    trace = ledger.commit()
    # a held row, or one whose link loads came out non-finite, puts no load on its bodies
    used = np.asarray(data.active, bool)[:, None] & (trace.active_id >= 0)
    finite = np.isfinite(trace.anchor_position).all(axis=-1) & np.isfinite(trace.point_force).all(axis=-1)
    quiet = held | (used & ~finite).any(axis=(1, 2))
    sources = []
    for index, span in enumerate(settlements[0].spans):
        start, end = (interval * (scalar(tick) / scalar(config.ticks)) for tick in (span.start, span.end))
        block = SimpleNamespace(**{name: getattr(trace, name)[:, index] for name in ports.LINK_WRITES})
        sources.append(_quiet(source('fem', block, np.broadcast_to(links.link_id, data.active.shape),
                                     np.broadcast_to(links.body_id, data.active.shape), data.active, start, end),
                              quiet))
    merged = merge(data.xipos, data.body_fixed, 0, interval, sources)
    projected = project(data.cdof, data.subtree_com, slots, slots, merged.body_impulse, merged.angular_impulse,
                        data.xipos, interval, np.ones_like(data.body_fixed), data.body_fixed)
    outputs = {name: getattr(nodes, name) for name in _outputs(history)}
    outputs.update({name: _zero_rows(getattr(merged, name), quiet) for name in _IMPULSES})
    outputs.update({'link_' + spec.name: getattr(trace, spec.name).astype(np.int32) if spec.kind == 'int'
                    else getattr(trace, spec.name) for spec in exchange.WRITES})
    return data.replace(**outputs, fem_frame=data.fem_frame + 1, substep_position=np.stack(positions, axis=1),
                        qfrc_coupling=_zero_rows(projected.qfrc_coupling, quiet))


def _zero_rows(value, rows):
    """``value`` with the rows ``rows`` ((env,) bool) zero, in its dtype; ``value`` itself when no row is set."""
    if not rows.any():
        return value
    value = np.asarray(value)
    return np.where(rows.reshape(-1, *(1,) * (value.ndim - 1)), np.zeros((), value.dtype), value)


def _outputs(history):
    return state.HISTORY_BINDING.writes + ('total_force',) if history else state.BINDING.writes


def _build_resident(model, G=1):
    from neuron_sim.coupling.fem_rigid import fem_rigid_resident

    if layout.partitions(model.stat[__name__ + '.mesh']) > 1:
        raise NotImplementedError(_TRAINIUM_WIDE)
    links, edges, history = model.stat[__name__]
    config = clock.StepConfig(np.float32(model.opt.timestep), edges[-1],
                              (clock.Partition(0, edges, (0, edges[-1])),))
    windows = clock.build_windows(config, 0)
    settlement, = clock.SettlementCursor(0).commit(config, windows)
    durations = tuple(span.source.dt for span in settlement.spans)
    return fem_rigid_resident.frame(model, model.stat[__name__ + '.mesh'], links, durations, history, G)


_TRAINIUM_WIDE = (
    'the fem-rigid link on device "trainium" keeps the mesh in one SBUF partition per environment: its resident '
    'program reads the rigid bodies, stored one partition per environment, and the wide FEM fields, stored over '
    '128 partitions per environment, and the runtime cannot yet move a field between those two layouts inside one '
    'program; use device "simulator" or "cpu", or a mesh whose step fits one partition')


def _link_partitions(sim, partitions, history):
    """Partitions per environment of the link's FEM step: 1, or ``_WIDE`` for the wide path on the simulator.

    None (the default) and 1 keep one partition; cpu checks the value and keeps one partition, as
    ``ns.fem.Options`` does. 128 is the wide
    path: the elastic advance on device simulator. Other values, material history and device trainium are refused
    with the reason.
    """
    if partitions is None:
        return 1
    # checked on every device, so a value refused on simulator and trainium is refused on cpu too
    if isinstance(partitions, (bool, np.bool_)) or not isinstance(partitions, (int, np.integer)) \
            or partitions not in (1, _WIDE):
        raise ValueError(f'fem-rigid link: partitions per environment is 1 or {_WIDE}, got {partitions!r}')
    if partitions == 1 or sim._device == 'reference':
        return 1
    if history:
        raise ValueError('fem-rigid link: the wide path (partitions=128) needs the elastic advance; material history '
                         'keeps one partition per environment')
    if sim._device == 'trn':
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'fem-rigid link: {_TRAINIUM_WIDE}')
    return _WIDE


def _bound(base, mesh, declaration, declared_body_id=None, body_id=None, link_id=None):
    """The exchange model of ``declaration`` in live mesh, body and link order (``fem_rigid_ports.bind``)."""
    ids = np.arange(base.nbody)
    return ports.bind(declaration, mesh, ids if declared_body_id is None else declared_body_id,
                      ids if body_id is None else body_id, link_id=link_id)


def _wide_link_bytes(base, mesh, declaration, declared_body_id=None, body_id=None, link_id=None):
    """SBUF bytes per partition of the wide exchange kernel of the links (``fem_rigid_exchange.kernel``), or None
    when its live tiles already pass one partition; ``scene.build`` refuses a scene that does not fit with it."""
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import kernel as fem_rigid_exchange

    links = _bound(base, mesh, declaration, declared_body_id, body_id, link_id)
    return fem_rigid_exchange._wide_bytes(links.cast(np.float32))


def extension(sim, mesh, data, declaration, controls, *, edges=(0, 1), history=False,
              declared_body_id=None, body_id=None, link_id=None, partitions=None):
    """Prepare a self-contained declaration for the public extension loader.

    ``partitions`` (None, 1 or 128) is the partitions per environment of the FEM step on the simulator: 128 runs
    the wide path for a mesh whose step does not fit one partition (the elastic advance only; refused on
    trainium), None and 1 keep one partition, cpu ignores it.
    """
    base = sim._model
    if data.nenv != sim._data.nenv or not data.nenv or data.dtype != sim._data.dtype:
        raise ValueError('expected a nonempty FEM batch matching Sim')
    state.validate(mesh, data)
    partitions = _link_partitions(sim, partitions, history)
    edges = clock.Partition(0, tuple(edges), (0, edges[-1])).material
    links = _bound(base, mesh, declaration, declared_body_id, body_id, link_id)
    if not mesh.ntet or not links.nlink or links.dtype != data.dtype:
        raise ValueError('expected nonempty links and mesh in Sim precision')
    if partitions > 1:
        from neuron_sim.runtime.conv import CAPACITY, CapacityError     # nki: only the simulator reaches here

        need = _wide_link_bytes(base, mesh, declaration, declared_body_id, body_id, link_id)
        if need is None or need > CAPACITY:
            raise CapacityError(f'fem-rigid link: {links.nlink:,} links need '
                                f'{"more than " + format(CAPACITY, ",") if need is None else format(need, ",")} bytes '
                                f'per partition in the wide exchange, which keeps every link in each of the 128 '
                                f'partitions; at most {CAPACITY:,} fit')
    if max(data.env_id.max(), links.link_id.max()) > np.iinfo(np.int32).max:
        raise ValueError('identities must fit int32')
    sizes = dict(nnode=mesh.nnode, ntet=mesh.ntet, nmaterial=mesh.nmaterial, nlink=links.nlink)
    arrays = {spec.name: getattr(mesh, spec.name).copy() for spec in state.MODEL_FIELDS}
    if (sizes.keys() | arrays.keys()) & (base.sizes.keys() | base.arrays.keys()):
        raise ValueError('FEM model field conflict')
    count = len(edges) - 1
    trace = tuple(replace(spec, name='link_' + spec.name, put='link_' + spec.name, shape=(count, *spec.shape))
                  for spec in exchange.WRITES)
    inputs = tuple(spec for spec in exchange.READS if spec.name in (*ports.LINK_READS, 'body_fixed'))
    extra = tuple(FieldSpec(name, shape, kind, 'fem', name) for name, shape, kind in (
        ('fem_frame', (), 'int'), ('substep_position', (count, 'nnode', 3), 'real'),
        ('qfrc_coupling', ('nv',), 'real'), *((name, ('nbody', 3), 'real') for name in _IMPULSES)))
    name = 'fem_rigid_history' if history else 'fem_rigid_elastic'
    reads = _RIGID + ('fem_frame',) + tuple(spec.name for spec in state.FIELDS + inputs)
    writes = _outputs(history) + tuple(spec.name for spec in trace + extra)
    binding = Binding(name, reads, writes)
    fields = tuple(replace(spec, shape=tuple(sizes.get(dim, dim) for dim in spec.shape))
                   for spec in state.FIELDS + inputs + trace + extra)
    # The mesh model of the material response; on the wide path it carries the partitions, so fem_step_entry gives
    # the staged form of the wide stages.
    material = Model(base.opt, sizes, arrays, {} if partitions == 1 else {layout.PARTITIONS: partitions}, data.dtype)
    # Not a drive phase: the step plan schedules drive extensions only on models with actuators.
    item = step_extension.StepExtension(binding, 'coupling', fields, exclusive='fem',
                                        static_config=((__name__, (links, edges, history)),
                                                       (__name__ + '.mesh', material)))
    role = 'reference' if sim._device == 'reference' else 'kernel'
    module = ModuleType(ops.label(name, role))
    module.BINDING = binding
    module.run, module.build = _numpy_ref, _build
    module.build_resident = _build_resident
    if ops.provide(name, role, module).BINDING != binding:
        raise ValueError('conflicting FEM rigid entry')
    initial = {spec.name: getattr(data, spec.name) for spec in state.FIELDS}
    initial.update({key: getattr(controls, key) for key in ports.LINK_READS})
    initial['env_id'] = data.env_id.astype(np.int32)
    initial['body_fixed'] = np.broadcast_to(~body_dof_mask(base).any(axis=1), (data.nenv, base.nbody))
    return item, initial


def enable(sim, mesh, data, declaration, controls, *, edges=(0, 1), history=False,
           declared_body_id=None, body_id=None, link_id=None, partitions=None):
    """Bind live-order controls and common material ticks to one rigid step, with the coupled acceleration."""
    from neuron_sim.runtime.extension import step_physics_hooks

    item, initial = extension(sim, mesh, data, declaration, controls, edges=edges, history=history,
                              declared_body_id=declared_body_id, body_id=body_id, link_id=link_id,
                              partitions=partitions)
    step_extension.enable(sim, item, step_physics_hooks.coupled_acceleration(), **initial)
