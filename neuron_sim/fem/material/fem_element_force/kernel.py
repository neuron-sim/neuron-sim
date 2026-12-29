"""Local tetrahedral forces from a static reference mesh and runtime first Piola stress."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_mat_vec
from neuron_sim.fem.core.fem_deformation_gradient import _reference
from neuron_sim.types import Binding

BINDING = Binding('fem_element_force', ('first_piola', 'valid'), ('forces',))


def emit(cx, first_piola, valid, geometry, *, done=None):
    """Borrow row-major P, validity and [grad N0..3, -V0]; return four local vectors.

    done, when given, is called with first_piola once it is read for the last time, so the caller may
    copy it out and release it; it changes no operation.
    """
    rows = first_piola.shape[0]
    stress = cx.temp(rows, 9)
    cx.issue('fill', stress, stress, 0.)
    for component in range(9):
        cx.issue('copy_if', stress.cols(component), first_piola.cols(component), valid)
    if done is not None:
        done(first_piola)

    forces = cx.temp(rows, 12)
    for node in range(4):
        offset = 3 * node
        column = emit_mat_vec(cx, stress, geometry.cols(offset, 3))
        for axis in range(3):
            cx.issue('mul', forces.cols(offset + axis), column.cols(axis), geometry.cols(12))
        cx.release(column)
    cx.release(stress)
    return forces


class ForceKernel(Kernel):
    def run(self, first_piola, valid):
        """Simulate a frame, retaining the local node order and trimming batch padding."""
        rows = self.shapes[0][2]
        if first_piola.ndim != 4 or first_piola.shape[1:] != (rows, 3, 3):
            raise ValueError('expected first Piola stress (env, tet, 3, 3)')
        if first_piola.dtype != np.float32:
            raise TypeError('expected float32 stress')
        valid = np.broadcast_to(valid, first_piola.shape[:2])
        if valid.dtype != np.bool_:
            raise TypeError('expected boolean reference validity')
        forces = np.empty((*valid.shape, 4, 3), np.float32)
        if not forces.size:
            return forces
        data = SimpleNamespace(nenv=len(first_piola), first_piola=first_piola, valid=valid)
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            chunk = forces[batch * width:(batch + 1) * width]
            chunk[:] = self.simulate_batch(*args).reshape(width, rows, 4, 3)[:len(chunk)]
        return forces


def build(reference, tets, G=1):
    """Specialize to reference geometry only, with one row per tetrahedron."""
    volume, inverse = _reference(reference, tets)
    gradients = inverse[:, :9]
    first = -gradients.reshape(len(tets), 3, 3).sum(axis=1)
    values = np.concatenate((first, gradients, -volume[:, None]), axis=1)
    cx = Context(G)
    stress = cx.temp(len(tets), 9)
    mask = cx.temp(len(tets), 1, nl.int32)
    geometry = cx.temp(len(tets), 13)
    constants = np.broadcast_to(values, cx.shapes[geometry.slot]).copy()
    output = emit(cx, stress, mask, geometry).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 4

    @nki.jit
    def kernel(first_piola, valid):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=first_piola)
        nisa.dma_copy(dst=slots[1], src=valid)
        nisa.dma_copy(dst=slots[2], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return ForceKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:2], (np.float32, np.int32))


def fem_element_force(reference, tets, first_piola, valid, *, G=1):
    return build(reference, tets, G).run(first_piola, valid)
