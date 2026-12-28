"""Resident MPM boundary impulses, attribution, moments and virtual work."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.mpm.material.mpm_multimaterial.kernel import _equal, _positive, _reduce, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('mpm_boundary_reactions', (
    'position', 'grid_mass', 'before', 'after', 'wall_velocity', 'reference', 'dt',
    'mass', 'material', 'node_index', 'weight', 'particle_valid', 'neighbor_valid',
), (
    'node_impulse', 'particle_impulse', 'material_impulse', 'unassigned_impulse', 'particle_power',
    'material_power', 'unassigned_power', 'reaction_impulse', 'force', 'torque', 'power',
))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _shares(cx):
    fields = cx.fields
    grid, mass, weight = fields['grid_mass'], fields['mass'], fields['weight']
    active = _positive(cx, mass)
    cx.issue('mul', active, active, fields['particle_valid'])
    enabled = _positive(cx, weight)
    cx.issue('mul', enabled, enabled, fields['neighbor_valid'])
    for slot in range(weight.shape[1]):
        cx.issue('mul', enabled.cols(slot), enabled.cols(slot), active)
    cx.release(active)
    contributions = cx.select(enabled, weight, 0.)
    for slot in range(weight.shape[1]):
        valid_mass = cx.select(enabled.cols(slot), mass, 0.)
        cx.issue('mul', contributions.cols(slot), contributions.cols(slot), valid_mass)
        cx.release(valid_mass)
    cx.release(enabled)
    support = cx.temp(*grid.shape)
    shares = []
    for node in range(grid.shape[0]):
        match = _equal(cx, fields['node_index'], node)
        selected = cx.select(match, contributions, 0.)
        cx.release(match)
        amount = cx.temp(*mass.shape)
        cx.issue('sum_cols', amount, selected)
        cx.release(selected)
        _reduce(cx, support.rows(node, 1), amount)
        shares.append(amount)
    cx.release(contributions)
    deficit = cx.binary('greater', grid, support)
    denominator = cx.select(deficit, grid, support)
    # a denominator at or below the smallest normal float32 divides as 1 (mpm_grid_update.static.held): its
    # reciprocal is inf
    tiny = cx.binary('fill', denominator, NODE_TINY)
    positive = cx.binary('greater', denominator, tiny)
    cx.release(tiny)
    safe = cx.select(positive, denominator, 1.)
    cx.release(positive)
    cx.release(denominator)
    inverse = _inverse(cx, safe)
    cx.release(safe)
    gap = cx.binary('sub', grid, support)
    cx.release(support)
    missing = cx.select(deficit, gap, 0.)
    cx.release(deficit)
    cx.release(gap)
    cx.issue('mul', missing, missing, inverse)
    for node, share in enumerate(shares):
        cx.issue('mul_rows', share, share, inverse.rows(node, 1))
    cx.release(inverse)
    return shares, missing


def _wall(cx, fields, occupied, inverse_dt):
    grid, impulse = fields['grid_mass'], fields['node_impulse']
    delta = cx.binary('sub', fields['after'], fields['before'])
    cx.issue('fill', impulse, impulse, 0.)
    for axis in range(3):
        part = delta.cols(axis)
        cx.issue('mul', part, part, grid)
        cx.issue('copy_if', impulse.cols(axis), part, occupied)
    cx.release(delta)
    magnitude = cx.binary('abs', impulse)
    loaded = cx.temp(*grid.shape)
    cx.issue('sum_cols', loaded, magnitude)
    cx.release(magnitude)
    force = cx.temp(*impulse.shape)
    arm = cx.binary('fill', impulse, 1.)
    cx.issue('mul_rows', arm, arm, fields['reference'])
    cx.issue('sub', arm, fields['position'], arm)
    velocity = cx.binary('fill', impulse, 0.)
    for axis in range(3):
        cx.issue('mul_rows', force.cols(axis), impulse.cols(axis), inverse_dt)
        cx.issue('copy_if', velocity.cols(axis), fields['wall_velocity'].cols(axis), loaded)
    power = emit_dot3(cx, force, velocity)
    cx.release(velocity)
    moment = emit_cross(cx, arm, force)
    cx.release(arm)
    cx.release(force)
    for axis in range(3):
        clean = cx.select(loaded, moment.cols(axis), 0.)
        _reduce(cx, fields['torque'].cols(axis), clean)
        cx.release(clean)
        _reduce(cx, fields['reaction_impulse'].cols(axis), impulse.cols(axis))
    cx.release(loaded)
    cx.release(moment)
    _reduce(cx, fields['power'], power)
    for name in ('reaction_impulse', 'torque', 'power'):
        cx.issue('neg', fields[name], fields[name])
    for axis in range(3):
        cx.issue('mul', fields['force'].cols(axis), fields['reaction_impulse'].cols(axis), inverse_dt)
    return power


def _allocate(cx, source, shares, missing, masks, unassigned, particles, materials):
    cx.issue('mul', unassigned, source, missing)
    cx.issue('fill', particles, particles, 0.)
    for node, share in enumerate(shares):
        term = cx.binary('mul_rows', share, source.rows(node, 1))
        cx.issue('add', particles, particles, term)
        cx.release(term)
    for phase, mask in enumerate(masks):
        selected = cx.select(mask, particles, 0.)
        _reduce(cx, materials.rows(phase, 1), selected)
        cx.release(selected)


def emit(cx):
    fields = cx.fields
    boundaries = fields['reference'].shape[0]
    shares, missing = _shares(cx)
    occupied = _positive(cx, fields['grid_mass'])
    inverse_dt = _inverse(cx, fields['dt'])
    masks = [_equal(cx, fields['material'], phase) for phase in range(fields['material_power'].shape[0] // boundaries)]
    for boundary in range(boundaries):
        local = fields.copy()
        for name in ('before', 'after', 'wall_velocity', 'reference', *BINDING.writes):
            count = fields[name].shape[0] // boundaries
            local[name] = fields[name].rows(boundary * count, count)
        power = _wall(cx, local, occupied, inverse_dt)
        for axis in range(3):
            _allocate(cx, local['node_impulse'].cols(axis), shares, missing, masks,
                      local['unassigned_impulse'].cols(axis), local['particle_impulse'].cols(axis),
                      local['material_impulse'].cols(axis))
        _allocate(cx, power, shares, missing, masks, local['unassigned_power'], local['particle_power'],
                  local['material_power'])
        cx.release(power)
    for tile in (*shares, *masks, missing, occupied, inverse_dt):
        cx.release(tile)


@dataclass(kw_only=True)
class ReactionKernel(_conv.Kernel):
    nmaterial: int

    def batches(self, data):
        """Check active addresses before int32 conversion and broadcast shared ports."""
        nodes = self.shapes[0][2]
        boundaries = self.shapes[5][2]
        if data.before.shape != (data.nenv, boundaries, nodes, 3) or data.after.shape != data.before.shape:
            raise ValueError('expected per-boundary grid velocities')
        step = np.asarray(data.dt, dtype=np.float32)
        if step.ndim or not np.isfinite(step) or step <= 0:
            raise ValueError('dt must be a positive finite scalar')
        active = (data.particle_valid & (data.mass > 0))[..., None] & data.neighbor_valid & (data.weight > 0)
        if (active & ((data.node_index < 0) | (data.node_index >= nodes))).any():
            raise IndexError('active node outside grid')
        if (active.any(axis=2) & ((data.material < 0) | (data.material >= self.nmaterial))).any():
            raise IndexError('active material outside grid')
        ports = SimpleNamespace(nenv=data.nenv, **{name: getattr(data, name) for name in self.reads})
        ports.dt = np.broadcast_to(step, (data.nenv,))
        ports.reference = np.broadcast_to(data.reference, (data.nenv, boundaries, 3))
        ports.wall_velocity = np.broadcast_to(data.wall_velocity, data.before.shape)
        yield from super().batches(ports)


def build(m=None, G=1, *, nnode, nparticle, nneighbor, nmaterial, nboundary):
    sizes = (nnode, nparticle, nneighbor, nmaterial, nboundary)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive integer capacities')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle,
                       nneighbor=nneighbor, nmaterial=nmaterial, nboundary=nboundary))
    cx = _conv.Context(G)
    grid = (nboundary * nnode, 3)
    wall = (nboundary, 3)
    stencil = (nparticle, nneighbor)
    particle = (nparticle, 1)
    tails = ((nnode, 3), (nnode, 1), grid, grid, grid, wall, (1, 1), particle, particle, stencil, stencil,
             particle, stencil, grid, (nboundary * nparticle, 3), (nboundary * nmaterial, 3), grid,
             (nboundary * nparticle, 1), (nboundary * nmaterial, 1), (nboundary * nnode, 1), wall, wall, wall,
             (nboundary, 1))
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        integer = name in ('material', 'node_index', 'particle_valid', 'neighbor_valid')
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails)

    @nki.jit
    def kernel(position, grid_mass, before, after, wall_velocity, reference, dt, mass, material,
               node_index, weight, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, grid_mass, before, after, wall_velocity, reference, dt, mass, material,
                  node_index, weight, particle_valid, neighbor_valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in results]
        for index, slot in enumerate(results):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return tuple(outputs)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return ReactionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                          kernel, shapes[:count], types, nmaterial=nmaterial)
