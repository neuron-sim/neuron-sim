"""Batched tetrahedral Maxwell relaxation and lumped thermal source on NKI."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.fem.core import fem_deformation_gradient
from neuron_sim.fem.core.fem_green_strain import kernel as fem_green_strain
from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

FemRelaxationHeat = namedtuple('FemRelaxationHeat', (
    'volume active strain history equilibrium_energy equilibrium_change branch_energy branch_change '
    'branch_work external_work dissipation branch_heat nodal_heat nodal_capacity fixed_heat temperature'
))
BINDING = Binding('fem_relaxation_heat', (
    'current', 'previous_strain', 'history', 'lame_lambda', 'lame_mu', 'branch_lambda', 'branch_mu',
    'tau', 'temperature', 'heat_capacity', 'dt', 'heat_fraction', 'fixed', 'valid', 'reset',
), FemRelaxationHeat._fields[1:])


def _energy(cx, strain, lame_lambda, lame_mu, volume):
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    cx.issue('mul', trace, trace)
    cx.issue('mul', trace, trace, lame_lambda)
    cx.issue('scale', trace, trace, .5)
    squares = cx.binary('mul', strain)
    norm = cx.temp(strain.shape[0], 1)
    cx.issue('sum_cols', norm, squares)
    cx.release(squares)
    cx.issue('mul', norm, norm, lame_mu)
    cx.issue('add', trace, trace, norm)
    cx.release(norm)
    cx.issue('mul', trace, trace, volume)
    return trace


def _decay_gain(cx, exponent):
    """Return exp(x), -expm1(x); avoid subtracting nearly equal floats."""
    decay = emit_exp(cx, exponent)
    small = cx.binary('ge', exponent, -.5)
    arg = cx.select(small, exponent, 0.)
    poly = cx.binary('fill', arg, 1 / 40320)
    for coefficient in (1 / 5040, 1 / 720, 1 / 120, 1 / 24, 1 / 6, .5, 1.):
        cx.issue('mul', poly, poly, arg)
        cx.issue('offset', poly, poly, coefficient)
    cx.issue('neg', arg, arg)
    cx.issue('mul', poly, poly, arg)
    gain = cx.binary('fill', decay, 1.)
    cx.issue('sub', gain, gain, decay)
    cx.issue('copy_if', gain, poly, small)
    _release(cx, small, arg, poly)
    return decay, gain


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _state(cx, state, reset, active):
    clear = _join(cx, *([reset] * 9))
    mask = _join(cx, *([active] * 9))
    frozen = cx.binary('copy', state)
    zeros = cx.binary('fill', state, 0.)
    cx.issue('copy_if', frozen, zeros, clear)
    _release(cx, clear, zeros)
    return frozen, mask, cx.select(mask, frozen, 0.)


def _strain(cx, current, tets, geometry, valid):
    magnitude = cx.binary('abs', current)
    finite = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    clean = cx.select(finite, current, 0.)
    node_ok = cx.temp(current.shape[0], 1)
    cx.issue('min_cols', node_ok, finite)
    cx.release(finite)
    gradient, determinant = fem_deformation_gradient.emit(cx, clean, tets, geometry)
    cx.release(clean)
    zero = cx.binary('fill', determinant, 0.)
    active = cx.binary('greater', determinant, zero)
    bounded = cx.binary('lt', determinant, float('inf'))
    cx.issue('mul', active, active, bounded)
    cx.issue('mul', active, active, valid)
    _release(cx, zero, bounded, determinant)
    for corner in tets.T:
        ok = gather_static(cx, node_ok, corner)
        cx.issue('mul', active, active, ok)
        cx.release(ok)
    cx.release(node_ok)
    strain = fem_green_strain.emit(cx, gradient, active)
    cx.release(gradient)
    return strain, active


def _branch_sum(cx, field, count, branches):
    packed = cx.temp(count, branches)
    for element in range(count):
        for branch in range(branches):
            cx.issue('copy', packed.rows(element, 1).cols(branch), field.rows(element * branches + branch, 1))
    total = cx.temp(count, 1)
    cx.issue('sum_cols', total, packed)
    cx.release(packed)
    return total


def _commit(cx, tets, heat, capacity, temperature, fixed):
    nodes = []
    for source in (heat, capacity):
        cx.issue('scale', source, source, .25)
        target = cx.binary('fill', temperature, 0.)
        for corner in tets.T:
            scatter_add_static(cx, target, corner, source)
        cx.release(source)
        nodes.append(target)
    nodal_heat, nodal_capacity = nodes
    loss = cx.binary('neg', nodal_heat)
    fixed_heat = cx.select(fixed, loss, 0.)
    cx.release(loss)
    zero = cx.binary('fill', temperature, 0.)
    free = cx.binary('greater', nodal_heat, zero)
    positive = cx.binary('greater', nodal_capacity, zero)
    cx.issue('mul', free, free, positive)
    cx.issue('copy_if', free, zero, fixed)
    safe = cx.select(free, nodal_capacity, 1.)
    rise = _divide(cx, nodal_heat, safe)
    cx.issue('add', rise, temperature, rise)
    updated = cx.select(free, rise, temperature)
    _release(cx, zero, free, positive, safe, rise)
    return nodal_heat, nodal_capacity, fixed_heat, updated


def emit(cx, tets, geometry, current, previous_strain, history, lame_lambda, lame_mu, branch_lambda,
         branch_mu, tau, temperature, heat_capacity, dt, heat_fraction, fixed, valid, reset):
    """Borrow all inputs. Rows of branch fields are tet-major, then branch."""
    count = len(tets)
    branches = tau.shape[0] // count
    indices = [element for element in range(count) for _ in range(branches)]
    volume = geometry.cols(10)
    strain, active = _strain(cx, current, tets, geometry, valid)
    committed, mask, old = _state(cx, previous_strain, reset, active)
    cx.issue('copy_if', committed, strain, mask)
    cx.release(mask)
    equilibrium = _energy(cx, strain, lame_lambda, lame_mu, volume)
    change = _energy(cx, old, lame_lambda, lame_mu, volume)
    cx.issue('sub', change, equilibrium, change)

    clear = gather_static(cx, reset, indices)
    enabled = gather_static(cx, active, indices)
    updated, mask, memory = _state(cx, history, clear, enabled)
    _release(cx, clear, enabled)
    previous = gather_static(cx, old, indices)
    applied = gather_static(cx, strain, indices)
    _release(cx, old, strain)
    volumes = gather_static(cx, volume, indices)
    cx.issue('sub', previous, previous, memory)
    before = _energy(cx, previous, branch_lambda, branch_mu, volumes)
    cx.release(previous)
    elastic = cx.binary('sub', applied, memory)
    loaded = _energy(cx, elastic, branch_lambda, branch_mu, volumes)
    cx.release(volumes)
    work = cx.binary('sub', loaded, before)
    external = _branch_sum(cx, work, count, branches)
    cx.issue('add', external, change, external)

    exponent = _divide(cx, dt, tau)
    cx.issue('neg', exponent, exponent)
    decay, gain = _decay_gain(cx, exponent)
    cx.release(decay)
    increment = _scale(cx, gain, elastic)
    cx.issue('add', increment, memory, increment)
    cx.issue('copy_if', updated, increment, mask)
    _release(cx, mask, memory, applied, elastic, gain, increment)
    cx.issue('scale', exponent, exponent, 2.)
    stored, dissipated = _decay_gain(cx, exponent)
    cx.release(exponent)
    cx.issue('mul', stored, loaded, stored)
    cx.issue('mul', dissipated, loaded, dissipated)
    delta = cx.binary('sub', stored, before)
    _release(cx, before, loaded)
    heat = cx.binary('mul', dissipated, heat_fraction)
    source = _branch_sum(cx, heat, count, branches)
    capacity = cx.binary('mul', active, heat_capacity)
    cx.issue('mul', capacity, capacity, volume)
    nodes = _commit(cx, tets, source, capacity, temperature, fixed)
    return active, committed, updated, equilibrium, change, stored, delta, work, external, dissipated, heat, *nodes


@dataclass(kw_only=True)
class RelaxationKernel(Kernel):
    volume: np.ndarray
    branches: int

    def run(self, current, previous_strain, history, lame_lambda, lame_mu, branch_lambda, branch_mu,
            tau, temperature, heat_capacity, dt, *, heat_fraction=1, fixed=False, valid=True, reset=False):
        nenv, nodes, count = len(current), self.shapes[0][2], len(self.volume)
        shape = (count, self.branches)
        for field, expected in ((current, (nenv, nodes, 3)), (previous_strain, (nenv, count, 3, 3)),
                                (history, (nenv, *shape, 3, 3)), (temperature, (nenv, nodes)),
                                (lame_lambda, (count,)), (lame_mu, (count,)), (branch_lambda, shape),
                                (branch_mu, shape), (tau, shape)):
            if field.shape != expected:
                raise ValueError(f'expected shape {expected}, got {field.shape}')
            if field.dtype != np.float32:
                raise TypeError('expected float32 coordinates, state and material')
        dt = np.asarray(dt, np.float32)
        capacity = np.broadcast_to(np.asarray(heat_capacity, np.float32), (nenv, count))
        fraction = np.broadcast_to(np.asarray(heat_fraction, np.float32), shape)
        if dt.ndim or not np.isfinite(dt) or dt < 0:
            raise ValueError('expected nonnegative finite scalar dt')
        if any(not (np.isfinite(field) & (field >= 0)).all() for field in
               (lame_lambda, lame_mu, branch_lambda, branch_mu, tau)) or (tau == 0).any():
            raise ValueError('expected nonnegative finite moduli and positive finite tau')
        if not ((fraction >= 0) & (fraction <= 1)).all():
            raise ValueError('expected heat_fraction in [0,1]')
        if not np.isfinite(temperature).all() or not (np.isfinite(capacity) & (capacity > 0)).all():
            raise ValueError('expected finite temperatures and positive finite heat capacity')
        fixed = np.broadcast_to(fixed, temperature.shape)
        valid = np.broadcast_to(valid, capacity.shape)
        reset = np.broadcast_to(reset, (nenv,))
        if any(mask.dtype != np.bool_ for mask in (fixed, valid, reset)):
            raise TypeError('expected boolean masks')
        if not self.branches:
            shape = (count, 1)
            branch_lambda = branch_mu = fraction = np.zeros(shape, np.float32)
            tau = np.ones(shape, np.float32)
            history = np.zeros((nenv, *shape, 3, 3), np.float32)
        data = SimpleNamespace(nenv=nenv, current=current, previous_strain=previous_strain, history=history,
                               temperature=temperature, heat_capacity=capacity, fixed=fixed, valid=valid,
                               reset=np.broadcast_to(reset[:, None], capacity.shape))
        for name, value in zip(self.reads[3:8], (lame_lambda, lame_mu, branch_lambda, branch_mu, tau), strict=True):
            setattr(data, name, np.broadcast_to(value, (nenv, *value.shape)))
        data.dt = np.broadcast_to(dt, (nenv, *shape))
        data.heat_fraction = np.broadcast_to(fraction, (nenv, *shape))
        element = (nenv, count)
        branch = (nenv, *shape)
        sizes = (element, previous_strain.shape, history.shape, element, element, branch, branch, branch,
                 element, branch, branch, *(temperature.shape,) * 4)
        outputs = [np.empty(size, np.float32) for size in sizes]
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
        outputs[0] = outputs[0].astype(bool)
        if not self.branches:
            for index in (2, 5, 6, 7, 9, 10):
                outputs[index] = outputs[index][:, :, :0]
        used = outputs[0] & ~reset[:, None]
        if not np.isfinite(previous_strain[used]).all() or not np.isfinite(history[used]).all():
            raise ValueError('nonfinite active mechanical state')
        return FemRelaxationHeat(self.volume.copy(), *outputs)


def build(reference, tets, branches=1, G=1):
    """Specialize only the reference mesh, branch count and physical batch width."""
    volume, geometry = fem_deformation_gradient._reference(reference, tets)
    if not len(tets) or branches < 0:
        raise ValueError('expected a nonempty mesh and nonnegative branch count')
    cx = Context(G)
    nodes, count, rows = len(reference), len(tets), len(tets) * max(1, branches)
    sizes = ((nodes, 3), (count, 9), (rows, 9), (count, 1), (count, 1), (rows, 1), (rows, 1), (rows, 1),
             (nodes, 1), (count, 1), (rows, 1), (rows, 1), (nodes, 1), (count, 1), (count, 1))
    inputs = [cx.temp(*size) for size in sizes]
    rest = cx.temp(count, 11)
    values = np.concatenate((geometry, volume[:, None]), axis=1)
    constants = np.broadcast_to(values, cx.shapes[rest.slot]).copy()
    outputs = tuple(tile.slot for tile in emit(cx, tets, rest, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    num_inputs = len(inputs)
    cx.instructions['DMA'] = num_inputs + 1 + len(outputs)

    @nki.jit
    def kernel(current, previous_strain, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau,
               temperature, heat_capacity, dt, heat_fraction, fixed, valid, reset):
        sources = (current, previous_strain, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau,
                   temperature, heat_capacity, dt, heat_fraction, fixed, valid, reset)
        slots = [nl.ndarray(size, dtype=nl.float32, buffer=nl.sbuf) for size in shapes]
        for index in range(num_inputs):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        nisa.dma_copy(dst=slots[num_inputs], src=_conv.shared_constant(constants))
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return RelaxationKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:num_inputs], volume=volume, branches=branches)


def fem_relaxation_heat(reference, tets, current, previous_strain, history, lame_lambda, lame_mu,
                        branch_lambda, branch_mu, tau, temperature, heat_capacity, dt, *, G=1, **options):
    if tau.ndim != 2:
        raise ValueError('expected tau (tet, branch)')
    return build(reference, tets, tau.shape[1], G).run(
        current, previous_strain, history, lame_lambda, lame_mu, branch_lambda, branch_mu, tau,
        temperature, heat_capacity, dt, **options)
