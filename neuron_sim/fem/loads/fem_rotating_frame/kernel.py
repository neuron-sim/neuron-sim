"""Consistent moving-frame loads on a static tetrahedral mesh."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, emit_cross
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.types import Binding

BINDING = Binding(
    'fem_rotating_frame',
    ('density', 'position', 'velocity', 'origin', 'acceleration', 'omega', 'alpha', 'valid', 'fixed', 'moment_origin'),
    ('translation', 'centrifugal', 'coriolis', 'euler', 'total_load', 'free_load', 'reaction', 'force', 'moment'),
)
FemRotatingFrame = namedtuple('FemRotatingFrame', BINDING.writes)


def _sum(cx, parts):
    result = cx.binary('copy', parts[0])
    for part in parts[1:]:
        cx.issue('add', result, result, part)
    return result


def _integrate(cx, tets, volume, density, valid, field):
    """Apply the four consistent mass rows to all twelve channels together."""
    assembled = cx.temp(*field.shape)
    cx.issue('fill', assembled, assembled, 0.)
    if tets:
        mass = cx.select(valid, density, 0.)
        cx.issue('mul', mass, mass, volume)
        cx.issue('scale', mass, mass, .25)
        weights = _join(cx, *([mass] * 12))
        cx.release(mass)
        corners = [gather_static(cx, field, indices) for indices in zip(*tets, strict=True)]
        combined = _sum(cx, corners)
        for local in corners:
            cx.issue('add', local, combined, local)
            cx.issue('scale', local, local, .2)
            cx.issue('mul', local, local, weights)
        for elem, nodes in enumerate(tets):
            for node, local in zip(nodes, corners, strict=True):
                target = assembled.rows(node, 1)
                cx.issue('add', target, target, local.rows(elem, 1))
        _release(cx, weights, combined, *corners)
    loads = tuple(cx.binary('copy', assembled.cols(offset, 3)) for offset in range(0, 12, 3))
    cx.release(assembled)
    return loads


def emit(cx, tets, volume, density, position, velocity, origin, acceleration, omega, alpha,
         valid, fixed, moment_origin):
    """Borrow resident input tiles; return nine independently owned output tiles."""
    nodes = position.shape[0]
    radius, translation, spin, angular = [gather_static(cx, vector, [0] * nodes)
                                          for vector in (origin, acceleration, omega, alpha)]
    cx.issue('sub', radius, position, radius)
    tangent = emit_cross(cx, spin, radius)
    centrifugal = emit_cross(cx, spin, tangent)
    coriolis = emit_cross(cx, spin, velocity)
    euler = emit_cross(cx, angular, radius)
    _release(cx, tangent, spin, angular, radius)
    cx.issue('scale', coriolis, coriolis, 2.)
    field = _join(cx, translation, centrifugal, coriolis, euler)
    _release(cx, translation, centrifugal, coriolis, euler)
    cx.issue('scale', field, field, -1.)
    loads = _integrate(cx, tets, volume, density, valid, field)
    cx.release(field)
    total = _sum(cx, loads)
    zero = cx.temp(nodes, 3)
    cx.issue('fill', zero, zero, 0.)
    free = cx.select(fixed, zero, total)
    reaction = cx.select(fixed, total, 0.)
    cx.issue('scale', reaction, reaction, -1.)
    cx.release(zero)
    arm = gather_static(cx, moment_origin, [0] * nodes)
    cx.issue('sub', arm, position, arm)
    torque = emit_cross(cx, arm, total)
    cx.release(arm)
    force, moment = [_sum(cx, [tile.rows(node, 1) for node in range(nodes)]) for tile in (total, torque)]
    cx.release(torque)
    return *loads, total, free, reaction, force, moment


@dataclass(kw_only=True)
class FrameKernel(Kernel):
    nodes: int
    elements: int

    def inputs(self, density, position, velocity, origin, acceleration, omega, alpha,
               valid=True, fixed=False, moment_origin=None):
        if position.ndim != 3 or position.shape[1:] != (self.nodes, 3) or velocity.shape != position.shape:
            raise ValueError('expected matching position and velocity (env, node, 3)')
        if position.dtype != np.float32 or velocity.dtype != np.float32:
            raise TypeError('expected float32 position and velocity')
        nenv = len(position)
        shape = (nenv, self.elements)
        valid = np.broadcast_to(valid, shape)
        fixed = np.asarray(fixed)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        fixed = np.broadcast_to(fixed[..., None] if fixed.ndim < 3 else fixed, position.shape)
        density = np.broadcast_to(np.asarray(density, np.float32), shape)
        active = density[valid]
        if (active < 0).any() or not np.isfinite(active).all():
            raise ValueError('expected finite nonnegative active density')

        def vector(value):
            return np.broadcast_to(np.asarray(value, np.float32), (nenv, 3))

        return SimpleNamespace(nenv=nenv, density=density, position=position, velocity=velocity,
                               origin=vector(origin), acceleration=vector(acceleration), omega=vector(omega),
                               alpha=vector(alpha), valid=valid, fixed=fixed,
                               moment_origin=vector(origin if moment_origin is None else moment_origin))

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        result = FemRotatingFrame(*(np.empty(data.position.shape if index < 7 else (data.nenv, 3), np.float32)
                                    for index in range(len(self.writes))))
        width = 128 * self.G
        for batch, inputs in enumerate(self.batches(data)):
            for dest, output in zip(result, self.simulate_batch(*inputs), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, *dest.shape[1:])[:len(chunk)]
        return result


def build(reference, tets, G=1):
    """Specialize only connectivity and reference volumes, not motion or supports."""
    volumes, _ = _reference(reference, tets)
    if not reference.shape[0]:
        raise ValueError('fem_rotating_frame: the mesh has no nodes (reference shape (0, 3)); '
                         'a device launch needs at least one node')
    cx = Context(G)
    nodes, elements = len(reference), len(tets)
    inputs = (cx.temp(elements, 1), cx.temp(nodes, 3), cx.temp(nodes, 3), *(cx.temp(1, 3) for _ in range(4)),
              cx.temp(elements, 1, nl.int32), cx.temp(nodes, 3, nl.int32), cx.temp(1, 3))
    volume = cx.temp(elements, 1)
    constants = np.broadcast_to(volumes[:, None], cx.shapes[volume.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets.tolist(), volume, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    sources = tuple(tile.slot for tile in inputs if all(tile.shape))
    geometry = volume.slot
    cx.instructions['DMA'] = len(sources) + bool(elements) + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8=None, arg9=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        if elements:
            nisa.dma_copy(dst=slots[geometry], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return FrameKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, tuple(shapes[index] for index in sources),
                       tuple(np.int32 if types[index] == nl.int32 else np.float32 for index in sources),
                       input_names=tuple(BINDING.reads[index] for index in sources), nodes=nodes, elements=elements)


def fem_rotating_frame(reference, tets, *args, G=1, **kwargs):
    return build(reference, tets, G).run(*args, **kwargs)
