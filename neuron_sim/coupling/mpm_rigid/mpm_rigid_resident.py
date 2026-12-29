"""G=1 quadratic PIC advance as a typed child of a resident plan.

The owner supplies aligned particle history and current boundary slots. Only
the exchange advances bodies; its impulse exports are records, not new loads.
"""

from dataclasses import replace
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling import kernel as mpm_rigid_coupling
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import kernel as mpm_rigid_exchange
from neuron_sim.coupling.wiring import _finite, _keep
from neuron_sim.rigid.core.solve_m import kernel as solve_m
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.mpm.core.mpm_quadratic_transfer import kernel as pic
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as rigid
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="mpm_rigid_resident",
    summary="Resident quadratic PIC rebuild, rigid exchange and gather, then one projected Euler commit.",
    reference=(),
    kernel=("build", "BINDING", "validate_frame", "program", "integrated"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

_STAGES = (rigid.REBUILD, rigid.BINDING, rigid.GATHER)
_CLEAR = tuple(name for name in state.CLEAR if not any(name in stage.writes for stage in _STAGES))
# the body fields whose non-finite value holds an environment, as on cpu (mpm_rigid_step._BODIES)
_BODIES = ('xpos', 'xquat', 'xipos', 'cvel', 'cdof', 'subtree_com')
# the step outputs a held row shows as zero although the step reads them (mpm_rigid_step._LOADS)
_LOADS = ('qfrc_coupling', 'merged_impulse', 'merged_moment')
# the local hold flag of integrated(): 1.0 where the environment steps, 0.0 where it is held
_HOLD = 'mpm_finite'


def _binding(base, fields):
    sources = set(base.reads) - {'grid_position', 'wall_velocity'}
    outputs = ()
    for stage in _STAGES:
        sources.update(set(stage.reads) - set(outputs))
        outputs += stage.writes
    inputs = tuple(field.name for field in fields if field.name in sources)
    return Binding('mpm_rigid_resident', inputs, outputs + _CLEAR)


BINDING = _binding(state.BINDING, state.FIELDS + rigid.FIELDS)


def validate_frame(data):
    """Check version vectors at ingestion, before uploading a new frame."""
    version = data.particle_version
    if ((version < 0).any() or (version == np.iinfo(np.int32).max).any()
            or (data.grid_version != version).any() or (data.response_version != version).any()):
        raise ValueError('expected committed particle, grid and response versions')
    if (data.contact_version != version + 1).any():
        raise ValueError('stale contact version')


def _active(cx):
    mass = cx.fields['particle_mass']
    positive = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    return cx.binary('mul', positive, cx.binary('copy', cx.fields['particle_valid']))


def _rebuild(cx, dims, tables):
    def constant(array, rows):
        tile = cx.temp(rows, array.shape[-1], nl.int32 if array.dtype == np.int32 else nl.float32)
        tables.append((tile.slot, np.broadcast_to(array, cx.shapes[tile.slot]).copy()))
        return tile

    fields = cx.fields
    for name in _CLEAR:
        cx.issue('fill', fields[name], fields[name], 0)
    active = _active(cx)
    local = cx.temp(dims.nparticle, 3)
    origin, spacing = fields['grid_origin'], fields['grid_spacing']
    inverse = emit_recip(cx, spacing, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    coordinates = np.array(list(product(*map(range, dims.grid_shape))), dtype=np.float32)
    nodes = constant(coordinates, dims.nnode)
    grid = fields['grid_position']
    scale = cx.temp(1, 81)
    for axis in range(3):
        for size, target in ((dims.nparticle, local), (dims.nnode, grid)):
            ones = cx.temp(size, 1)
            cx.issue('fill', ones, ones, 1.)
            cx.issue('mul_rows', target.cols(axis), ones, origin.cols(axis))
        delta = cx.binary('sub', fields['particle_position'].cols(axis), local.cols(axis))
        cx.issue('mul_rows', local.cols(axis), delta, inverse.cols(axis))
        offset = cx.binary('mul_rows', nodes.cols(axis), spacing.cols(axis))
        cx.issue('add', grid.cols(axis), grid.cols(axis), offset)
        pic._special(cx, 'gradient', scale.cols(axis), pic._expand(cx, inverse.cols(axis)))
    offsets = np.array(list(product(range(3), repeat=3)), dtype=np.float32).T
    stencil = tuple(constant(row, dims.nparticle) for row in offsets)
    indices = constant(np.arange(dims.nnode, dtype=np.int32)[:, None], dims.nnode)
    fields.update(position=local, mass=fields['particle_mass'], velocity=fields['particle_velocity'])
    with pic._scratch(cx):
        pic._stencil(cx, tuple((size, 0., 1.) for size in dims.grid_shape), stencil, active)
    gradient = fields['weight_gradient']
    cx.issue('mul_rows', gradient, gradient, scale)
    pic._scatter(cx, indices, active)
    one = cx.temp(1, 1, nl.int32)
    cx.issue('fill', one, one, 1)
    cx.ops.append(('increment', fields['grid_version'].ref(), fields['particle_version'].ref(), one.ref()))
    cx.instructions['GpSimd'] += 1


def _gather(cx):
    fields = cx.fields
    active = _active(cx)
    recovered = fields['particle_velocity_new']
    cx.fields = dict(fields, particle_velocity=recovered, particle_valid=active,
                     position=fields['particle_position'], velocity_new=recovered,
                     position_next=cx.temp(*recovered.shape))
    mpm_grid_to_particle.emit(cx)
    mpm_particle_advection.emit(cx)
    fields['particle_position'] = cx.fields['position_next']
    for axis in range(3):
        cx.issue('copy_if', fields['particle_velocity'].cols(axis), recovered.cols(axis), active)
    fields['particle_version'] = fields['response_version']
    cx.fields = fields


def _execute(slots, ops):
    for instruction in ops:
        if instruction[0] == 'increment':
            _, target, source, one = instruction
            nisa.tensor_tensor(dst=_conv._view(slots, target), data1=_conv._view(slots, source),
                               data2=_conv._view(slots, one), op=nl.add, engine=nisa.gpsimd_engine)
        else:
            mpm_rigid_exchange._execute(slots, (instruction,))


def _transfer(binding, dims, specs, emit=None):
    cx = _conv.Context(1)
    tables = []
    for name in dict.fromkeys(binding.reads + binding.writes):
        spec = specs[name]
        rows = spec.shape[0] if spec.shape and name not in ('grid_origin', 'grid_spacing') else 1
        dtype = nl.float32 if spec.dtype == np.float32 else nl.int32
        cx.fields[name] = cx.temp(rows, prod(spec.shape) // rows, dtype)
    if emit is not None:
        emit(cx)
    elif binding is rigid.GATHER:
        _gather(cx)
    else:
        _rebuild(cx, dims, tables)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    count = len(binding.reads)
    cx.instructions['DMA'] += count + len(tables) + len(outputs)

    if count > 16:
        raise ValueError(f'{binding.segment}: {count} reads exceed the 16 of a transfer leaf')

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None, arg10=None,
               arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14,
                   arg15)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        for slot, values in tables:
            nisa.dma_copy(dst=slots[slot], src=_conv.shared_constant(values))
        _execute(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    dtypes = tuple(specs[name].dtype.type for name in binding.reads)
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, 1, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)


def build(model):
    """Return a composable resident Plan with the nonempty device ports of the quadratic PIC exchange."""
    return model.cache(__name__, lambda: _build(model))


def _build(model):
    step = state.build(model, 0)
    dims = step.dimensions
    if dims.nneighbor != 27:
        raise ValueError('quadratic exchange requires 27 neighbors')
    if not dims.nparticle:
        raise ValueError('resident PIC requires nonzero particle capacity')
    fields = step.fields + rigid.FIELDS
    binding = _binding(step.binding, fields)
    specs = {}
    for field in fields:
        shape = layout.field_shapes(field, model)[0]
        if prod(shape):
            specs[field.name] = resident.Tensor(shape, np.float32 if field.kind == 'real' else np.int32)
    inputs = {name: specs[name] for name in binding.reads if name in specs}
    latest = {name: name for name in inputs}
    values, steps = {}, []
    rebuild = replace(rigid.REBUILD, writes=rigid.REBUILD.writes + _CLEAR)
    for kernel in (_transfer(rebuild, dims, specs), mpm_rigid_exchange.build(model),
                   _transfer(rigid.GATHER, dims, specs)):
        reads = {name: latest[name] for name in kernel.input_names or kernel.reads}
        writes = {name: 'next_' + name for name in kernel.output_names or kernel.writes}
        auxiliary = {name: specs[name] for name in reads.keys() | writes.keys()}
        steps.append(resident.Stage(kernel.segment, kernel, reads, writes, auxiliary=auxiliary))
        values.update({value: specs[name] for name, value in writes.items()})
        latest.update(writes)
    outputs = {name: latest[name] for name in binding.writes if name in specs}
    return resident.Plan(inputs, values, tuple(steps), outputs)


def program(model):
    """Expand local extension ports, which are not in the global layout table."""
    child = build(model)
    specs = dict(child.inputs)
    steps = []
    for stage in child.steps:
        targets = set(stage.outputs.values())
        if (not set(stage.inputs.values()) <= specs.keys() or targets & specs.keys()
                or len(targets) != len(stage.outputs)):
            raise ValueError(f'invalid resident dependencies: {stage.name}')
        specs.update({name: child.values[name] for name in targets})
        steps.append(resident._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs))
    return resident.Program(tuple(steps), specs, {name: name for name in child.values}, child.outputs)


def _motion(cx, model):
    fields = cx.fields
    spin = fields['omega']
    cx.issue('copy', spin, fields['cvel'].cols(0, 3))
    offsets = cx.temp(model.nbody, 3)
    for body, root in enumerate(model.body_rootid):
        cx.issue('sub', offsets.rows(body, 1), fields['xipos'].rows(body, 1), fields['subtree_com'].rows(int(root), 1))
    cx.issue('add', fields['body_velocity'], fields['cvel'].cols(3, 3), _math.emit_cross(cx, spin, offsets))
    if 'point' in fields:
        owners = mpm_rigid_exchange._body_rows(cx)
        positions = mpm_rigid_coupling._gather(cx, fields['xpos'], owners)
        rotations = mpm_rigid_coupling._gather(cx, fields['xquat'], owners)
        points = cx.binary('add', positions, _math.emit_rotate(cx, fields['local_anchor'], rotations))
        cx.issue('fill', fields['point'], fields['point'], 0.)
        for axis in range(3):
            cx.issue('copy_if', fields['point'].cols(axis), points.cols(axis), fields['enabled'])


def _hold(cx, model):
    """The hold flag of every environment, from the state at the start of the step.

    The flag is 1.0 where the step advances the environment and 0.0 where it holds it, as the host step (cpu and
    simulator) holds it (``mpm_rigid_step._held``): a live particle (valid, with a positive mass, as in
    :func:`_active`) with a NaN or an Inf in its position or velocity (``mpm_rigid_step.diverged``), or a NaN or
    an Inf in a body field of :data:`_BODIES`. A slot that is not live does not count.
    """
    fields = cx.fields
    live = _active(cx)
    parts = [_finite.masked(cx, fields[name], live) for name in ('particle_position', 'particle_velocity')]
    fields[_HOLD] = _finite.finite_all(cx, [*parts, *(fields[name] for name in _BODIES)])


def _loads(cx, model):
    """Project the merged impulses onto the degrees of freedom, add the load and solve the acceleration.

    A held environment (hold flag 0, :func:`_hold`) puts no load on its bodies, and neither does one whose body
    impulse or moment, or the generalized load they give, holds a NaN or an Inf: its ``qfrc_coupling``,
    ``merged_impulse`` and ``merged_moment`` are zero and its ``qacc`` is the solve without the load, as the host
    step (cpu and simulator) gives such a row. The values are cleared with a select, not a product, since a NaN
    times zero is a NaN; a row the step advances whose load is finite gives the same bits as without the clear. A
    held row shows a zero ``point_velocity`` and keeps its ``contact_version``; every other row advances it.
    """
    fields = cx.fields
    cx.model = model
    loads = []
    for source in ('body_impulse', 'angular_impulse'):
        load = cx.binary('copy', fields[source])
        for axis in range(3):
            cx.issue('copy', load.cols(axis), cx.select(fields['fixed'], cx.binary('fill', load.cols(axis), 0.),
                                                       fields[source].cols(axis)))
        loads.append(load)
    projected = _math.emit_apply_ft(cx, model, fields['cdof'], fields['subtree_com'], *loads,
                                    fields['xipos'], range(model.nbody))
    scaled = cx.binary('mul_rows', projected, emit_recip(cx, fields['dt']))
    # 1.0 in an environment the step advances whose load is finite on every degree of freedom and whose impulses
    # are finite (a product of two 0/1 flags)
    finite = _finite.finite_all(cx, [scaled, fields['body_impulse'], fields['angular_impulse']])
    cx.issue('mul', finite, finite, fields[_HOLD])
    for source, target in (('body_impulse', 'merged_impulse'), ('angular_impulse', 'merged_moment')):
        cx.issue('fill', fields[target], fields[target], 0.)
        mask = _finite.row_mask(cx, fields[source], finite)
        cx.issue('copy_if', fields[target], fields[source], mask)
    cx.issue('fill', fields['qfrc_coupling'], fields['qfrc_coupling'], 0.)
    cx.issue('copy_if', fields['qfrc_coupling'], scaled, _finite.row_mask(cx, scaled, finite))
    cx.issue('add', fields['qfrc_smooth'], fields['qfrc_smooth'], fields['qfrc_coupling'])
    rhs = cx.binary('add', fields['qfrc_smooth'], fields['qfrc_constraint'])
    solve_m.emit_solve(cx, fields['qLD'], fields['qLDiagInv'], rhs, fields['qacc'])
    if 'wall_velocity' in fields:
        velocity = fields['point_velocity']
        cx.issue('fill', velocity, velocity, 0.)
        cx.issue('copy_if', velocity, fields['wall_velocity'],
                 _finite.row_mask(cx, fields['wall_velocity'], fields[_HOLD]))
    one = cx.temp(1, 1, nl.int32)
    cx.issue('fill', one, one, 1)
    version = fields['contact_version']
    advanced = cx.temp(1, 1, nl.int32)
    cx.ops.append(('increment', advanced.ref(), version.ref(), one.ref()))
    cx.instructions['GpSimd'] += 1
    # a held row keeps its contact version (an int32 copy under the float32 flag)
    cx.issue('copy_if', version, advanced, fields[_HOLD])


def integrated(model, extension):
    """Project the single PIC impulse record onto entry axes, then advance Euler once.

    A diverged environment is held as the host step (cpu and simulator) holds it (``mpm_rigid_step._step``). The
    first leaf, ``mpm_rigid_hold`` (:func:`_hold`), gives its flag. The keep leaves ``mpm_rigid_keep_<k>``
    (``_keep.stages``) commit, in a held row, the outputs of the PIC chain the step reads (particles, material
    history, particle, grid and response versions) as they were at the start of the step and the ones it only
    writes (contact points, grid scratch, the exchange's body records and impulses) as zero. The loads leaf puts no
    load on its bodies, which take the free Euler step, shows a zero ``point_velocity`` and keeps its
    ``contact_version``. Every other row commits what the step computed, with the same bits.
    """
    fields = layout.table(model) | {field.name: field for field in extension.state}
    specs = {}
    for name in (*extension.binding.reads, *extension.binding.writes, 'qacc', 'qacc_warmstart'):
        field = fields[name]
        shape = layout.field_shapes(field, model)[0]
        if prod(shape):
            specs[name] = resident.Tensor(shape, np.float32 if field.kind == 'real' else np.int32)
    specs[_HOLD] = _keep.FLAG
    inputs, values, steps = {}, {}, []
    latest = {'rigid_xpos': 'xipos', 'rigid_xquat': 'xquat'}

    def append(name, target, reads, writes, auxiliary=None):
        sources = {port: latest.get(port, port) for port in reads}
        inputs.update({key: key for key in sources.values() if key not in values})
        results = {port: name + '_' + port for port in writes}
        values.update({key: specs[port] if port == _HOLD else port for port, key in results.items()})
        steps.append(resident.Stage(name, target, sources, results, auxiliary=auxiliary or {}))
        latest.update(results)

    def adapter(name, reads, writes, emit):
        binding = Binding(name, tuple(key for key in reads if key in specs),
                          tuple(key for key in writes if key in specs))
        kernel = _transfer(binding, None, specs, lambda context: emit(context, model))
        local = {port: specs[port] for port in (*binding.reads, *binding.writes) if port == _HOLD}
        append(name, kernel, binding.reads, binding.writes, local)

    adapter('mpm_rigid_hold', ('particle_position', 'particle_velocity', 'particle_valid', 'particle_mass',
                               *_BODIES), (_HOLD,), _hold)
    flag = latest[_HOLD]
    adapter('mpm_rigid_motion', ('xpos', 'xquat', 'xipos', 'subtree_com', 'cvel', 'rigid_id', 'boundary_body_id',
                                 'local_anchor', 'enabled'), ('body_velocity', 'omega', 'point'), _motion)
    child = build(model)
    child = replace(child, steps=tuple(replace(stage, auxiliary={}) for stage in child.steps))
    append('pic', child, child.inputs, child.outputs)
    # A held row commits the outputs of the PIC chain the step reads as they were at the start of the step and the
    # ones it only writes as zero (mpm_rigid_step._step on cpu and simulator); the loads leaf reads the kept values.
    reads = set(extension.binding.reads)
    items = []
    for name in extension.binding.writes:
        if name in specs and latest.get(name, name).startswith(('pic_', 'mpm_rigid_motion_')):
            old = name if name in reads and name not in _LOADS else None
            items.append((name, specs[name], name, latest[name], old, 0))
    inputs.update({old: old for *_, old, _fallback in items if old is not None and old not in values})
    kept, local, committed = _keep.stages('mpm_rigid_keep', items, flag)
    steps.extend(kept)
    values.update(local)
    latest.update(committed)
    adapter('mpm_rigid_loads', ('body_impulse', 'angular_impulse', 'fixed', 'dt', 'cdof', 'subtree_com', 'xipos',
                                'qfrc_smooth', 'qfrc_constraint', 'qLD', 'qLDiagInv', 'wall_velocity',
                                'contact_version', _HOLD),
            ('merged_impulse', 'merged_moment', 'qfrc_coupling', 'qfrc_smooth', 'qacc', 'point_velocity',
             'contact_version'), _loads)
    euler = integrate_euler.build(model)
    append('euler', euler, euler.input_names, euler.output_names)
    outputs = {name: latest[name] for name in extension.binding.writes if name in specs}
    return resident.Plan(inputs, values, tuple(steps), outputs)
