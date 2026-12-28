"""Resident NKI sweep and phase-local PIC transfer following the reference phase exchange."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_phase_exchange',
                  ('mass', 'momentum', 'mass_gradient', 'friction', 'material', 'node_index', 'weight',
                   'particle_valid', 'neighbor_valid'),
                  ('outgoing', 'impulse', 'velocity', 'particle_velocity'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    total = cx.binary('add', product.cols(0), product.cols(1))
    cx.issue('add', total, total, product.cols(2))
    cx.release(product)
    return total


def _inv_length(cx, vector, threshold):
    square = _dot(cx, vector, vector)
    active = cx.binary('ge', square, threshold)
    safe = cx.select(active, square, 1.)
    cx.release(square)
    factor = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    cx.release(safe)
    return factor, active


def _exchange(cx, first, second, gradient, inverse, occupied):
    mass, momentum, friction, impulse, velocity = (cx.fields[name] for name in
                                                 ('mass', 'momentum', 'friction', 'impulse', 'velocity'))
    left, right = 3 * first, 3 * second
    normal = cx.binary('sub', gradient.cols(right, 3), gradient.cols(left, 3))
    factor, hit = _inv_length(cx, normal, 1e-30)
    for axis in range(3):
        cx.issue('mul', normal.cols(axis), normal.cols(axis), factor)
    cx.release(factor)
    relative = cx.binary('sub', velocity.cols(left, 3), velocity.cols(right, 3))
    closing = _dot(cx, relative, normal)
    zero = cx.binary('fill', closing, 0.)
    approaching = cx.binary('greater', closing, zero)
    cx.release(zero)
    for mask in (occupied.cols(first), occupied.cols(second), approaching):
        cx.issue('mul', hit, hit, mask)
    cx.release(approaching)
    for axis in range(3):
        cx.issue('mul', normal.cols(axis), normal.cols(axis), closing)
    cx.issue('sub', relative, relative, normal)
    inv_speed, moving = _inv_length(cx, relative, 2.**-126)
    fraction = cx.binary('mul', friction, closing)
    cx.release(closing)
    cx.issue('mul', fraction, fraction, inv_speed)
    cx.release(inv_speed)
    below = cx.binary('lt', fraction, 1.)
    limited = cx.select(below, fraction, 1.)
    cx.release(below)
    cx.release(fraction)
    cx.issue('mul', limited, limited, moving)
    cx.release(moving)
    for axis in range(3):
        cx.issue('mul', relative.cols(axis), relative.cols(axis), limited)
    cx.release(limited)
    cx.issue('add', relative, relative, normal)
    cx.release(normal)

    larger = cx.binary('greater', mass.cols(first), mass.cols(second))
    small = cx.select(larger, mass.cols(second), mass.cols(first))
    inv_large = cx.select(larger, inverse.cols(first), inverse.cols(second))
    cx.release(larger)
    denominator = cx.binary('mul', small, inv_large)
    cx.release(inv_large)
    cx.issue('offset', denominator, denominator, 1.)
    scale = _inverse(cx, denominator)
    cx.release(denominator)
    cx.issue('mul', scale, scale, small)
    cx.release(small)
    for axis in range(3):
        component = relative.cols(axis)
        cx.issue('mul', component, component, scale)
        transfer = cx.select(hit, component, 0.)
        for phase, operation in ((first, 'sub'), (second, 'add')):
            column = 3 * phase + axis
            delta = impulse.cols(column)
            cx.issue(operation, delta, delta, transfer)
            updated = cx.binary('add', momentum.cols(column), delta)
            cx.issue('mul', updated, updated, inverse.cols(phase))
            cx.issue('copy_if', velocity.cols(column), updated, hit)
            cx.release(updated)
        cx.release(transfer)
    for tile in (relative, hit, scale):
        cx.release(tile)


def _pic(cx, nodes, phases):
    fields = cx.fields
    index, material, weight = (fields[name] for name in ('node_index', 'material', 'weight'))
    address = cx.binary('copy', index)
    cx.issue('scale', address, address, float(phases))
    phase = cx.binary('copy', material)
    for slot in range(index.shape[1]):
        cx.issue('add', address.cols(slot), address.cols(slot), phase)
    cx.release(phase)
    keys = cx.temp(*index.shape, nl.int32)
    cx.issue('copy', keys, address)
    cx.release(address)
    zero = cx.binary('fill', weight, 0.)
    positive = cx.binary('greater', weight, zero)
    cx.release(zero)
    filtered = cx.select(positive, weight, 0.)
    cx.release(positive)
    grid = cx.temp(nodes * phases, 3)
    cx.ops.append(('flatten', grid.ref(), fields['velocity'].ref(), None))
    cx.instructions['Vector'] += 1
    cx.fields = dict(fields, grid_velocity=grid, node_index=keys, weight=filtered)
    mpm_grid_to_particle.emit(cx)
    cx.fields = fields
    for tile in (grid, filtered, keys):
        cx.release(tile)


def emit(cx):
    mass, momentum, gradient = (cx.fields[name] for name in BINDING.reads[:3])
    outgoing, impulse, velocity, _ = (cx.fields[name] for name in BINDING.writes)
    nodes, phases = mass.shape
    # a phase mass at or below the smallest normal float32 is absent (mpm_grid_update.static.held): its reciprocal
    # is inf
    tiny = cx.binary('fill', mass, NODE_TINY)
    occupied = cx.binary('greater', mass, tiny)
    cx.release(tiny)
    safe = cx.select(occupied, mass, 1.)
    inverse = _inverse(cx, safe)
    cx.release(safe)
    cx.issue('fill', impulse, impulse, 0.)
    for column in range(3 * phases):
        phase = column // 3
        for source, dest in ((momentum, velocity), (gradient, outgoing)):
            masked = cx.select(occupied.cols(phase), source.cols(column), 0.)
            cx.issue('mul', dest.cols(column), masked, inverse.cols(phase))
            cx.release(masked)
    for first in range(phases):
        for second in range(first + 1, phases):
            _exchange(cx, first, second, outgoing, inverse, occupied)
    cx.release(inverse)
    cx.release(occupied)
    cx.issue('add', outgoing, momentum, impulse)
    _pic(cx, nodes, phases)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, _ = instruction
        if kind == 'flatten':
            target = slots[dest[0]]
            nisa.tensor_copy(dst=target, src=slots[source[0]].reshape(target.shape), engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


class PhaseKernel(_conv.Kernel):
    def batches(self, data):
        """Validate active addresses before narrowing to int32; never replace device masks."""
        nodes, phases = self.shapes[0][-2:]
        for env in range(data.nenv):
            for particle, phase in enumerate(data.material[env]):
                if not data.particle_valid[env, particle]:
                    continue
                for slot, node in enumerate(data.node_index[env, particle]):
                    if 0 <= node < nodes and 0 <= phase < phases:
                        continue
                    key = env, particle, slot
                    if data.neighbor_valid[key] and data.weight[key] > 0:
                        field = 'node index' if not 0 <= node < nodes else 'material'
                        raise IndexError(f'active {field} outside grid')
        ports = SimpleNamespace(nenv=data.nenv, **{name: getattr(data, name) for name in self.reads})
        ports.friction = np.broadcast_to(data.friction, (data.nenv, nodes))
        yield from super().batches(ports)


def build(m=None, G=1, *, nnode, nphase, nparticle, nneighbor):
    """Specialize dimensions only; use batches for the reference's bounds checks and friction broadcasting."""
    sizes = (nnode, nphase, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive grid, phase, particle and stencil sizes')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nphase=nphase,
                                                           nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    grid = (nnode, 3 * nphase)
    stencil = (nparticle, nneighbor)
    tails = ((nnode, nphase), grid, grid, (nnode, 1), (nparticle, 1), stencil, stencil, (nparticle, 1), stencil)
    types = (np.float32,) * 4 + (np.int32, np.int32, np.float32, np.int32, np.int32)
    for name, tail, dtype in zip(BINDING.reads, tails, types, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if dtype == np.int32 else nl.float32)
    for name, tail in zip(BINDING.writes, (grid, grid, grid, (nparticle, 3)), strict=True):
        cx.fields[name] = cx.temp(*tail)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(results)

    @nki.jit
    def kernel(mass, momentum, mass_gradient, friction, material, node_index, weight, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        inputs = (mass, momentum, mass_gradient, friction, material, node_index, weight, particle_valid, neighbor_valid)
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[num], dtype=nl.float32, buffer=nl.shared_hbm) for num in results]
        for index, num in enumerate(results):
            nisa.dma_copy(dst=outputs[index], src=slots[num])
        return outputs[0], outputs[1], outputs[2], outputs[3]

    return PhaseKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                       kernel, shapes[:len(tails)], types)
