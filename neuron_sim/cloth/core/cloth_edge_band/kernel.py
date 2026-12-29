"""Static cloth boundary incidence and runtime bilateral edge loads."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import hypot
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _rescale
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ClothEdgeBand(NamedTuple):
    edges: np.ndarray
    loop_id: np.ndarray
    rest_length: np.ndarray
    length: np.ndarray
    extension: np.ndarray
    extension_rate: np.ndarray
    edge_valid: np.ndarray
    tension: np.ndarray
    edge_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray


BINDING = Binding('cloth_edge_band', ('position', 'velocity', 'stiffness', 'damping', 'pretension', 'region', 'fixed'),
                  ClothEdgeBand._fields[3:])


def boundary_loops(triangles, node_count):
    faces = np.asarray(triangles)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (face, 3)')
    if any(not 0 <= node < node_count for node in faces.flat):
        raise IndexError('cloth node index out of bounds')
    unique = set()
    incidence = Counter()
    for face in faces:
        key = tuple(sorted(map(int, face)))
        if len(set(key)) != 3 or key in unique:
            raise ValueError('repeated triangle or vertex')
        unique.add(key)
        incidence.update(combinations(key, 2))
    neighbors = defaultdict(list)
    pairs = []
    for (left, right), count in sorted(incidence.items()):
        if count > 2:
            raise ValueError('non-manifold edge')
        if count == 1:
            pairs.append((left, right))
            neighbors[left].append(right)
            neighbors[right].append(left)
    labels = {}
    component = 0
    for root in sorted(neighbors):
        if len(neighbors[root]) != 2:
            raise ValueError('non-manifold boundary vertex')
        if root not in labels:
            stack = [root]
            while stack:
                node = stack.pop()
                if node not in labels:
                    labels[node] = component
                    stack.extend(neighbors[node])
            component += 1
    return np.asarray(pairs, dtype=faces.dtype).reshape(-1, 2), np.array([labels[left] for left, _ in pairs], int)


def _difference(cx, state, starts, ends):
    delta = _conv.gather_static(cx, state, ends)
    origin = _conv.gather_static(cx, state, starts)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    return delta


def _unit_and_length(cx, tangent):
    restore = _rescale(cx, tangent)
    square = emit_dot3(cx, tangent, tangent)
    valid = cx.binary('ge', square, 2.**-149)
    safe = cx.select(valid, square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    cx.release(safe)
    cx.issue('mul', square, square, inverse)
    cx.issue('mul', square, square, restore)
    for axis in range(3):
        cx.issue('mul', tangent.cols(axis), tangent.cols(axis), inverse)
    _release(cx, inverse, restore)
    return square, valid


def emit(cx, edges, rest):
    fields = cx.fields
    nodes = fields['position'].shape[0]
    total = cx.temp(nodes, 3)
    cx.issue('fill', total, total, 0.)
    if len(edges):
        starts, ends = edges.T.tolist()
        tangent = _difference(cx, fields['position'], starts, ends)
        length, valid = _unit_and_length(cx, tangent)
        flag = cx.temp(len(edges), 1, nl.int32)
        cx.issue('copy', flag, valid)
        extension = cx.binary('sub', length, rest)
        relative = _difference(cx, fields['velocity'], starts, ends)
        rate = emit_dot3(cx, relative, tangent)
        cx.release(relative)
        elastic, viscous, preload = (cx.select(fields['region'], fields[name], 0.)
                                     for name in ('stiffness', 'damping', 'pretension'))
        cx.issue('mul', elastic, elastic, extension)
        cx.issue('mul', viscous, viscous, rate)
        response = cx.binary('add', elastic, viscous)
        cx.issue('add', response, response, preload)
        tension = cx.select(valid, response, 0.)
        _release(cx, response, valid)
        cx.issue('scale', elastic, elastic, 0.5)
        cx.issue('add', elastic, elastic, preload)
        cx.release(preload)
        cx.issue('mul', elastic, elastic, extension)
        cx.issue('mul', viscous, viscous, rate)
        force = cx.temp(len(edges), 6)
        for axis in range(3):
            cx.issue('mul', force.cols(axis), tension, tangent.cols(axis))
        cx.release(tangent)
        cx.issue('neg', force.cols(3, 3), force.cols(0, 3))
        _conv.scatter_add_static(cx, total, starts, force.cols(0, 3))
        _conv.scatter_add_static(cx, total, ends, force.cols(3, 3))
        fields.update(length=length, extension=extension, extension_rate=rate, edge_valid=flag, tension=tension,
                      edge_force=force, energy=elastic, dissipation=viscous)
    reaction = cx.temp(nodes, 3)
    cx.issue('fill', reaction, reaction, 0.)
    negative = cx.binary('neg', total)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fields['fixed'])
    cx.release(negative)
    fields.update(node_force=total, reaction=reaction)


@dataclass(kw_only=True)
class BandKernel(_conv.Kernel):
    edges: np.ndarray
    loop_id: np.ndarray
    rest_length: np.ndarray

    def prepare(self, position, velocity, stiffness, damping=0., pretension=0., region=True, fixed=False):
        if position.shape[1:] != self.shapes[0][2:] or position.shape != velocity.shape:
            raise ValueError('expected matching node states (env, node, 3)')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 states')
        shape = (len(position), len(self.edges))
        region = np.broadcast_to(region, shape)
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if region.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')

        def coefficient(value):
            array = np.broadcast_to(np.asarray(value, np.float32), shape)
            if any(not 0 <= item < np.inf for item in array[region]):
                raise ValueError('expected finite nonnegative band coefficients')
            return array

        return SimpleNamespace(nenv=len(position), position=position, velocity=velocity, region=region, fixed=fixed,
                               stiffness=coefficient(stiffness), damping=coefficient(damping),
                               pretension=coefficient(pretension))

    def unpack(self, batches, nenv):
        chunks = {name: [] for name in self.writes}
        for batch in batches:
            for name, value in zip(self.output_names, batch, strict=True):
                tail = value.shape[2:]
                if name == 'edge_force':
                    tail = (len(self.edges), 2, 3)
                elif tail[-1] == 1:
                    tail = tail[:1]
                chunks[name].append(value.reshape(128 * self.G, *tail))
        for name, parts in chunks.items():
            if parts:
                chunks[name] = np.concatenate(parts)[:nenv]
            else:
                tail = {'node_force': self.shapes[0][2:], 'reaction': self.shapes[0][2:],
                        'edge_force': (len(self.edges), 2, 3)}.get(name, (len(self.edges),))
                chunks[name] = np.empty((nenv, *tail), np.float32)
        chunks['edge_valid'] = chunks['edge_valid'].astype(bool)
        return ClothEdgeBand(self.edges, self.loop_id, self.rest_length, **chunks)

    def run(self, *args, **kwargs):
        data = self.prepare(*args, **kwargs)
        return self.unpack((self.simulate_batch(*batch) for batch in self.batches(data)), data.nenv)


def build(reference, triangles, G=1):
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if reference.dtype != np.float32:
        raise TypeError('expected float32 reference')
    edges, labels = boundary_loops(triangles, len(reference))
    rest = np.array([hypot(*(reference[end] - reference[start])) for start, end in edges], np.float32)
    if any(not 0 < item < np.inf for item in rest):
        raise ValueError('expected positive finite boundary rest lengths')
    cx = _conv.Context(G)
    inputs = BINDING.reads if len(edges) else ('position', 'fixed')
    for name in inputs:
        if name in ('position', 'velocity'):
            cx.fields[name] = cx.temp(len(reference), 3)
        elif name == 'fixed':
            cx.fields[name] = cx.temp(len(reference), 1, nl.int32)
        else:
            cx.fields[name] = cx.temp(len(edges), 1, nl.int32 if name == 'region' else nl.float32)
    rest_tile = cx.temp(len(edges), 1) if len(edges) else None
    constants = (np.broadcast_to(rest[:, None], cx.shapes[rest_tile.slot]).copy(),) if len(edges) else ()
    emit(cx, edges, rest_tile)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in names)
    cx.instructions['DMA'] += len(inputs) + len(constants) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        for index, value in enumerate(constants):
            nisa.dma_copy(dst=slots[len(args) + index], src=_conv.shared_constant(value))
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, velocity, stiffness, damping, pretension, region, fixed):
        return launch((position, velocity, stiffness, damping, pretension, region, fixed))

    @nki.jit
    def closed(position, fixed):
        return launch((position, fixed))

    types = tuple(np.int32 if name in ('region', 'fixed') else np.float32 for name in inputs)
    return BandKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel if len(edges) else closed, shapes[:len(inputs)], types, inputs, names,
                      edges=edges, loop_id=labels, rest_length=rest)


def cloth_edge_band(reference, position, velocity, triangles, stiffness, damping=0., pretension=0.,
                    region=True, fixed=False, *, G=1):
    return build(reference, triangles, G).run(position, velocity, stiffness, damping, pretension, region, fixed)
