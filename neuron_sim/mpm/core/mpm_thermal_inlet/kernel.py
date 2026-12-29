"""Fused metering, allocation and calorimetry for fixed-capacity MPM inlets."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curve
from neuron_sim.mpm.core.mpm_inlet_spawn import kernel as spawn
from neuron_sim.mpm.core.mpm_thermal_inlet.static import BINDING

_THERMAL = ('particle_temperature', 'specific_enthalpy', 'particle_energy')
_IDS = ('generation', 'source_generation')


class ThermalKernel(_conv.Kernel):
    def batches(self, data):
        ports = SimpleNamespace(nenv=data.nenv, **{name: getattr(data, name) for name in self.input_names})
        if 'generation' in self.input_names:
            for name in _IDS:
                value = np.ascontiguousarray(getattr(data, name))
                if value.dtype != np.int64:
                    raise TypeError('expected int64 generation')
                setattr(ports, name, value.view(np.int32))
        yield from super().batches(ports)

    def unpack(self, outputs):
        return tuple(value.view(np.int64) if name == 'generation' else value
                     for name, value in zip(self.output_names, outputs, strict=True))

    def simulate_batch(self, *args):
        return self.unpack(super().simulate_batch(*args))


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'xor':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif op == 'material_copy':
            spawn._execute(slots, (('put', dest, left, right),))
        elif op == 'same_segment':
            curve._execute(slots, (('equal', dest, left, right),))
        elif op in ('prefix', 'put', 'sum_slots', 'affordable', 'shift', 'advance', 'equal'):
            spawn._execute(slots, (instruction,))
        else:
            curve._execute(slots, (instruction,))


def _matches(cx, left, right):
    bits = cx.temp(*left.shape, nl.int32)
    spawn._op(cx, 'xor', bits, left, right)
    match = curve._op(cx, 'equal_scalar', bits, 0)
    cx.release(bits)
    return match if left.shape[1] == 1 else cx.binary('mul', match.cols(0), match.cols(1))


def _calorimetry(cx, tables, material, temperature, supplied, available, old_heat, out):
    knots, capacity, ref_temp, ref_heat = tables
    anchors, enthalpy = curve._tables(cx, knots, capacity, ref_temp, ref_heat)
    columns = [field for anchor in anchors for field in anchor]
    columns.extend(enthalpy.cols(index) for index in range(len(anchors)))
    selected = curve._gather(cx, material, [*columns, ref_temp, ref_heat])
    source = [curve._Anchor(*selected[index:index + 4]) for index in range(0, 4 * len(anchors), 4)]
    levels = selected[4 * len(anchors):-2]
    reference, base = selected[-2:]
    zero = cx.binary('fill', supplied, 0.)
    arriving = cx.binary('greater', supplied, zero)
    incoming = cx.select(arriving, temperature, 0.)
    segment, first = curve._locate(cx, source, incoming)
    partial, _ = curve._integrate(cx, first, incoming)
    start = cx.binary('copy', levels[0])
    for index, level in enumerate(levels[1:], 1):
        cx.issue('copy_if', start, level, curve._op(cx, 'equal_scalar', segment, index))
    initial = cx.select(arriving, cx.binary('add', start, partial), 0.)
    heat = out['supplied_enthalpy'] = cx.binary('mul', supplied, initial)
    total = cx.binary('add', old_heat, heat)
    active = cx.binary('mul', cx.fields['initial_particle_valid'], cx.binary('greater', available, zero))
    specific = curve._divide(cx, cx.select(active, total, 0.), cx.select(active, available, 1.))
    debit = cx.binary('mul', out['released_mass'], specific)
    has_stock = cx.binary('greater', out['remaining_mass'], zero)
    used = out['released_enthalpy'] = cx.select(has_stock, debit, total)
    out['remaining_enthalpy'] = cx.binary('sub', total, used)

    increment = cx.binary('sub', specific, base)
    origin, anchor = curve._locate(cx, source, reference)
    area, local = curve._integrate(cx, anchor, reference)
    relative = cx.binary('add', area, increment)
    index, target = curve._locate(cx, source, relative, anchor.cumulative)
    offset = cx.binary('sub', relative, cx.binary('sub', target.cumulative, anchor.cumulative))
    same = curve._op(cx, 'same_segment', origin, index)
    mixed = curve._invert(cx, target, same, reference, local, increment, offset)
    cx.issue('copy_if', mixed, reference, curve._op(cx, 'equal_scalar', increment, 0.))
    return specific, mixed


def emit(cx, period, tables):
    fields = cx.fields
    out = {name: cx.binary('copy', fields[name]) for name in _THERMAL if name in fields}
    if 'mass_rate' not in fields:
        return out | spawn.emit(cx, period)
    enabled, material = fields['initial_particle_valid'], fields['initial_material']
    mass, heat = fields['remaining_mass'], fields['remaining_enthalpy']
    same = _matches(cx, fields['generation'], fields['source_generation'])
    compatible = cx.select(enabled, _matches(cx, material, fields['stock_material']), 1.)
    keep = cx.binary('mul', same, compatible)
    cx.issue('mul_rows', keep, keep, cx.binary('lt', fields['reset'], 1.))
    retire = cx.binary('lt', keep, 1.)
    out['discarded_mass'] = cx.select(retire, mass, 0.)
    out['discarded_enthalpy'] = cx.select(retire, heat, 0.)
    out['generation'] = fields['source_generation']
    stock = out['stock_material'] = cx.temp(*material.shape, nl.int32)
    cx.issue('copy', stock, fields['stock_material'])
    cx.issue('copy_if', stock, material, retire)
    cx.issue('copy_if', stock, material, enabled)
    previous = cx.select(keep, mass, 0.)
    old_heat = cx.select(keep, heat, 0.)
    ones = cx.binary('fill', mass, 1.)
    stop = fields['arrival_stop']
    end = cx.binary('mul_rows', ones, fields['dt'])
    cx.issue('copy_if', end, stop, cx.binary('greater', end, stop))
    start = fields['arrival_start']
    duration = cx.binary('sub', end, cx.select(cx.binary('ge', start, 0.), start, 0.))
    duration = cx.select(cx.binary('ge', duration, 0.), duration, 0.)
    cx.fields = dict(fields, remaining=previous, cursor=cx.binary('mul', keep, fields['cursor']),
                     mass_rate=cx.binary('mul', fields['mass_rate'], duration), dt=ones.rows(0, 1))
    out.update(spawn.emit(cx, period))
    cx.fields = fields
    out['remaining_mass'] = out.pop('remaining')
    supplied = out['supplied_mass']
    available = cx.binary('add', previous, supplied)
    temp = fields['inlet_temperature']
    specific, mixed = _calorimetry(cx, tables, material, temp, supplied, available, old_heat, out)
    if 'entry_inlet' in out:
        committed = cx.select(cx.binary('greater', previous, cx.binary('fill', previous, 0.)), mixed, temp)
        energy = cx.binary('mul', fields['initial_particle_mass'], specific)
        for inlet in range(mass.shape[0]):
            claimed = curve._op(cx, 'equal_scalar', out['entry_inlet'], inlet)
            for name, value in zip(_THERMAL, (committed, specific, energy), strict=True):
                spawn._op(cx, 'put', out[name], value.rows(inlet, 1), claimed)
            cx.release(claimed)
    return out


def build(m=None, G=1, *, nparticle, ninlet, period, history_width, curves):
    sizes = nparticle, ninlet, period, history_width
    if any(type(size) is not int or size < 0 for size in sizes) or not period:
        raise ValueError('expected nonnegative capacities and positive sample period')
    knots, capacity, reference, base = curves
    if any(value.dtype != np.float32 for value in curves):
        raise TypeError('expected float32 curves')
    if (knots.ndim != 2 or not len(knots) or knots.shape[1] < 2 or capacity.shape != knots.shape
            or reference.shape != (len(knots),) or base.shape != reference.shape
            or not all(np.isfinite(value).all() for value in curves)
            or (np.diff(knots) <= 0).any() or (capacity <= 0).any()):
        raise ValueError('invalid material curves')
    if m is not None:
        key = (__name__, G, sizes, knots.shape, *(value.tobytes() for value in curves))
        return m.cache(key, lambda: build(G=G, nparticle=nparticle, ninlet=ninlet, period=period,
                                          history_width=history_width, curves=curves))
    cx = _conv.Context(G)
    widths = dict(zip(spawn._FIELDS, (3, 3, 1, 1, 1, 1, 9, 9, history_width), strict=True))
    widths.update(samples=3, generation=2, source_generation=2)
    for name in BINDING.reads:
        field = name.removeprefix('initial_')
        rows = nparticle if name in spawn._FIELDS + _THERMAL else ninlet
        if name in ('dt', 'reset'):
            rows = 1
        elif name == 'samples':
            rows *= period
        width = widths.get(field, 1)
        integer = field in (*_IDS, 'cursor', 'material', 'stock_material', 'particle_valid', 'reset')
        if rows and width:
            cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    reads = tuple(cx.fields)
    inputs = tuple(cx.shapes)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in cx.dtypes)
    tables, constants = [], []
    for value in curves if ninlet else ():
        matrix = value.reshape(len(knots), -1)
        tables.append(cx.temp(*matrix.shape))
        constants.append(np.broadcast_to(matrix, (128, G, *matrix.shape)).copy())
    out = emit(cx, period, tables)
    writes = tuple(name for name in BINDING.writes if name in out)
    targets = tuple(out[name].slot for name in writes) or (cx.fields['dt'].slot,)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(arg0, arg1, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None,
               arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None,
               arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None, arg32=None,
               arg33=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14,
                arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26, arg27, arg28,
                arg29, arg30, arg31, arg32, arg33)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num in range(len(reads)):
            nisa.dma_copy(dst=slots[num], src=args[num])
        for num, value in enumerate(constants):
            nisa.dma_copy(dst=slots[len(reads) + num], src=_conv.shared_constant(value))
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for num, target in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=slots[target])
        return results

    cx.instructions['DMA'] = len(inputs) + len(constants) + len(targets)
    return ThermalKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                         kernel, inputs, types, input_names=reads, output_names=writes or ('dt',))
