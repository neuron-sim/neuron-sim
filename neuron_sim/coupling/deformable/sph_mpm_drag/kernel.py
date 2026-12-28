"""Environment-local SPH–MPM drag, with one resident row per node-phase."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('sph_mpm_drag',
                  ('particle_mass', 'particle_momentum', 'grid_mass', 'grid_momentum', 'node_index', 'weight',
                   'particle_valid', 'neighbor_valid', 'region', 'phase_mask', 'drag', 'dt'),
                  ('interface_velocity', 'relative_velocity', 'particle_impulse', 'grid_impulse',
                   'particle_momentum', 'grid_momentum', 'supported'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _vector(cx, op, dst, src, arg=None):
    cx.ops.append((op, dst.ref(), src.ref(), None if arg is None else arg.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'sum_grid':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), axis=(2, 3),
                               op=nl.add, engine=nisa.vector_engine)
        elif op in ('match_node', 'difference'):
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]),
                               op=nl.equal if op == 'match_node' else nl.subtract, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _finite(cx, field):
    magnitude = cx.binary('mask_bits', field, 0x7fffffff)
    result = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    return result


def _positive(cx, field, enabled, floor=0.):
    valid = _finite(cx, field)
    zero = cx.binary('fill', field, 0.)
    positive = cx.binary('gt', field, floor) if floor else cx.binary('greater', field, zero)
    cx.issue('mul', valid, valid, positive)
    cx.issue('copy_if', zero, valid, enabled)
    cx.release(valid)
    cx.release(positive)
    return zero


def _state(cx, mass, momentum, enabled, floor=0.):
    valid = _positive(cx, mass, enabled, floor)
    for axis in range(3):
        finite = _finite(cx, momentum.cols(axis))
        cx.issue('mul', valid, valid, finite)
        cx.release(finite)
    inverse = prim_recip.emit_recip_or(cx, mass, valid, 0.)
    velocity = cx.temp(*momentum.shape)
    for axis in range(3):
        safe = cx.select(valid, momentum.cols(axis), 0.)
        cx.issue('mul', velocity.cols(axis), safe, inverse)
        cx.release(safe)
    return valid, inverse, velocity


def _commit(cx, momentum, impulse):
    updated = cx.binary('add', momentum, impulse)
    changed = cx.binary('mask_bits', impulse, 0x7fffffff)
    cx.issue('copy_if', momentum, updated, changed)
    cx.release(changed)
    cx.release(updated)


def emit(cx, nphase):
    fields = cx.fields
    mass, momentum, grid_mass, grid_momentum, index, weight, particles, neighbors, region, phases, drag, dt = (
        fields[name] for name in BINDING.reads)
    interface, relative, impulse, reaction, supported = (fields[name] for name in (
        'interface_velocity', 'relative_velocity', 'particle_impulse', 'grid_impulse', 'supported'))
    count, width = weight.shape
    rows = grid_mass.shape[0]
    # a particle or a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its
    # reciprocal is inf
    active, inverse, velocity = _state(cx, mass, momentum, particles, NODE_TINY)
    occupied, grid_inverse, grid_velocity = _state(cx, grid_mass, grid_momentum, phases, NODE_TINY)
    available = cx.select(occupied, grid_mass, 0.)
    cx.release(occupied)
    allowed = cx.select(region, active, 0.)
    cx.release(active)
    valid = _positive(cx, weight, neighbors)
    basis = cx.select(valid, weight, 0.)
    cx.release(valid)
    ordinal = cx.temp(rows, 1, nl.int32)
    for node in range(rows // nphase):
        block = ordinal.rows(node * nphase, nphase)
        cx.issue('fill', block, block, node)

    shares = []
    total = cx.temp(count, 1)
    term = cx.temp(rows, 1)
    for particle in range(count):
        share = cx.binary('fill', available, 0.)
        for slot in range(width):
            _vector(cx, 'match_node', term, ordinal, index.rows(particle, 1).cols(slot))
            cx.issue('mul_rows', term, term, basis.rows(particle, 1).cols(slot))
            cx.issue('add', share, share, term)
        cx.issue('mul', share, share, available)
        cx.issue('mul_rows', share, share, allowed.rows(particle, 1))
        _vector(cx, 'sum_grid', total.rows(particle, 1), share)
        shares.append(share)
    for tile in (ordinal, basis, available, allowed):
        cx.release(tile)
    # a total at or below the smallest normal float32 is no support (its reciprocal is inf)
    cx.issue('gt', supported, total, NODE_TINY)
    normalization = prim_recip.emit_recip_or(cx, total, supported, 0.)
    cx.release(total)
    load = cx.binary('fill', grid_mass, 0.)
    for particle, share in enumerate(shares):
        cx.issue('mul_rows', share, share, normalization.rows(particle, 1))
        cx.issue('add', load, load, share)
    cx.release(normalization)

    response = cx.temp(count, 1)
    for particle, share in enumerate(shares):
        cx.issue('mul', term, share, load)
        cx.issue('mul', term, term, grid_inverse)
        _vector(cx, 'sum_grid', response.rows(particle, 1), term)
        for axis in range(3):
            _vector(cx, 'difference', term, grid_velocity.cols(axis), velocity.rows(particle, 1).cols(axis))
            cx.issue('mul', term, term, share)
            _vector(cx, 'sum_grid', relative.rows(particle, 1).cols(axis), term)
    for tile in (load, grid_inverse, grid_velocity):
        cx.release(tile)
    cx.issue('add', response, response, inverse)
    cx.release(inverse)
    cap = prim_recip.emit_recip_or(cx, response, supported, 0.)
    cx.release(response)
    strength = cx.binary('mul', drag, dt)
    scale = cx.binary('fill', cap, 1.)
    cx.issue('mul_rows', scale, scale, strength)
    cx.release(strength)
    limited = cx.binary('greater', scale, cap)
    cx.issue('copy_if', scale, cap, limited)
    cx.release(limited)
    cx.issue('fill', interface, interface, 0.)
    for axis in range(3):
        cx.issue('copy_if', interface.cols(axis), velocity.cols(axis), supported)
        cx.issue('mul', impulse.cols(axis), relative.cols(axis), scale)
    cx.issue('add', interface, interface, relative)
    cx.release(velocity)
    cx.release(scale)
    cx.issue('fill', reaction, reaction, 0.)
    for particle, share in enumerate(shares):
        for axis in range(3):
            cx.issue('mul_rows', term, share, impulse.rows(particle, 1).cols(axis))
            cx.issue('sub', reaction.cols(axis), reaction.cols(axis), term)
        cx.release(share)
    cx.release(term)
    _commit(cx, momentum, impulse)
    _commit(cx, grid_momentum, reaction)


def build(m=None, G=1, *, nparticle, nnode, nphase, nneighbor):
    """Specialize capacities only. Enabled stencil indices must be local to the grid."""
    sizes = nparticle, nnode, nphase, nneighbor
    if any(type(size) is not int or size < 0 for size in sizes) or not min(sizes[:3]):
        raise ValueError('positive particle/node/phase counts and nonnegative stencil width required')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nnode=nnode,
                                                            nphase=nphase, nneighbor=nneighbor))
    cx = _conv.Context(G)
    rows = nnode * nphase
    stencil = (nparticle, nneighbor)
    tails = ((nparticle, 1), (nparticle, 3), (rows, 1), (rows, 3), stencil, stencil,
             (nparticle, 1), stencil, (nparticle, 1), (rows, 1), (1, 1), (1, 1))
    reads = []
    for pos, (name, tail) in enumerate(zip(BINDING.reads, tails, strict=True)):
        dtype = nl.int32 if pos in (4, 6, 7, 8, 9) else nl.float32
        if nneighbor or name in ('particle_momentum', 'grid_momentum'):
            reads.append(name)
            cx.fields[name] = cx.temp(*tail, dtype)
    for name in BINDING.writes[:4]:
        cx.fields[name] = cx.temp(rows if name == 'grid_impulse' else nparticle, 3)
    cx.fields['supported'] = cx.temp(nparticle, 1, nl.int32)
    if nneighbor:
        emit(cx, nphase)
    else:
        for name in (*BINDING.writes[:4], 'supported'):
            tile = cx.fields[name]
            cx.issue('fill', tile, tile, 0)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(reads) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(particle_mass, particle_momentum, grid_mass, grid_momentum, node_index, weight,
               particle_valid, neighbor_valid, region, phase_mask, drag, dt):
        return launch((particle_mass, particle_momentum, grid_mass, grid_momentum, node_index, weight,
                       particle_valid, neighbor_valid, region, phase_mask, drag, dt))

    @nki.jit
    def empty(particle_momentum, grid_momentum):
        return launch((particle_momentum, grid_momentum))

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(reads)])
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if nneighbor else empty, shapes[:len(reads)], types, input_names=tuple(reads))


def sph_mpm_drag(particle_mass, particle_momentum, grid_mass, grid_momentum, node_index, weight, particle_valid,
                 neighbor_valid, region, phase_mask, drag, dt):
    """The reference's call on the kernel: the same arguments, broadcast as the reference broadcasts them.

    Returns ``{output: array}`` with the fields of the reference's result (not the kernel's ``supported``), in
    float32 and the reference's shapes.
    """
    particle_mass = np.asarray(particle_mass, np.float32)
    grid_mass = np.asarray(grid_mass, np.float32)
    weight = np.asarray(weight, np.float32)
    nenv, nparticle = particle_mass.shape
    nnode, nphase = grid_mass.shape[1:]
    nneighbor = weight.shape[2]

    def field(value, tail, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))

    particle, grid, stencil = (nparticle,), (nnode, nphase), (nparticle, nneighbor)
    fields = dict(
        particle_mass=particle_mass, particle_momentum=field(particle_momentum, (nparticle, 3)), grid_mass=grid_mass,
        grid_momentum=field(grid_momentum, (*grid, 3)), node_index=field(node_index, stencil, np.int32),
        weight=weight, particle_valid=field(particle_valid, particle, bool),
        neighbor_valid=field(neighbor_valid, stencil, bool), region=field(region, particle, bool),
        phase_mask=field(phase_mask, grid, bool), drag=field(drag, ()), dt=field(dt, ()),
        interface_velocity=np.empty((nenv, nparticle, 3), np.float32),
        relative_velocity=np.empty((nenv, nparticle, 3), np.float32),
        particle_impulse=np.empty((nenv, nparticle, 3), np.float32),
        grid_impulse=np.empty((nenv, *grid, 3), np.float32), supported=np.empty((nenv, nparticle), bool))
    kernel = build(nparticle=nparticle, nnode=nnode, nphase=nphase, nneighbor=nneighbor)
    result = kernel.simulate(_Data(nenv, np.float32, **fields))
    return {name: getattr(result, name) for name in BINDING.writes[:-1]}
