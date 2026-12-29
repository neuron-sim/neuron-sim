"""Runtime light projections and four-tap percentage-closer filtering."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('shadow_filter', ('pnt', 'light_matrix', 'depth', 'bias', 'valid', 'light_valid'),
                  ('visibility', 'projected', 'texel_rc', 'passed'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class FilterSpec(NamedTuple):
    samples: int
    lights: int
    height: int
    width: int


class ShadowFilter(NamedTuple):
    visibility: np.ndarray
    projected: np.ndarray
    texel_rc: np.ndarray
    passed: np.ndarray


def bind(pnt, light_matrix, depth, bias, valid, *, light_valid=True):
    light_valid = np.asarray(light_valid)
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3):
        raise ValueError('expected one world point per sample')
    if pnt.dtype != np.float32 or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 points and boolean masks')
    if depth.ndim not in (3, 4) or not min(depth.shape[-2:]):
        raise ValueError('expected nonempty depth maps')
    spec = FilterSpec(prod(valid.shape[1:]), *depth.shape[-3:])
    if light_matrix.ndim not in (3, 4) or light_matrix.shape[-3:] != (spec.lights, 4, 4):
        raise ValueError('expected one 4x4 matrix per light')
    lights = (valid.shape[0], spec.lights)
    shape = (*valid.shape, spec.lights)
    matrix = np.broadcast_to(np.asarray(light_matrix, np.float32), (*lights, 4, 4))
    maps = np.broadcast_to(np.asarray(depth, np.float32), (*lights, spec.height, spec.width))
    data = _Data(valid.shape[0], np.float32, pnt, matrix, maps, np.broadcast_to(np.asarray(bias, np.float32), lights),
                 valid, np.broadcast_to(light_valid, lights), np.empty(shape, np.float32), np.empty(shape, bool),
                 np.empty((*shape, 4, 2), np.int32), np.empty((*shape, 4), bool))
    return spec, data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif kind == 'lte':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.less_equal,
                               engine=nisa.vector_engine)
        elif kind == 'clamp':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.maximum, operand0=0., op1=nl.minimum, operand1=right,
                               engine=nisa.vector_engine)
        elif kind == 'gather':
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :], indices=indices[:, group, :, :])
        else:
            _conv.execute_ops(slots, (instruction,))


def _axis(cx, coord, size):
    cx.issue('offset', coord, coord, 1.)
    cx.issue('scale', coord, coord, size * .5)
    cx.issue('offset', coord, coord, -.5)
    rounded = cx.temp(*coord.shape, nl.int32)
    cx.issue('copy', rounded, coord)
    base = cx.binary('greater', rounded, coord)
    cx.issue('sub', base, rounded, base)
    cx.release(rounded)
    cx.issue('sub', coord, coord, base)
    return base


def _mix(cx, first, second, weight):
    result = cx.binary('sub', second, first)
    cx.issue('mul', result, result, weight)
    cx.issue('add', result, result, first)
    return result


def emit(cx, model):
    fields = cx.fields
    samples, lights, height, width = model

    def custom(kind, dst, src, arg=None):
        cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'gather' else 1

    def expand(src):
        result = cx.temp(samples, 1)
        custom('expand', result, src)
        return result

    for light in range(lights):
        matrix = fields['light_matrix'].rows(light, 1)
        bias = expand(fields['bias'].rows(light, 1))
        mask = cx.binary('mul_rows', fields['valid'], fields['light_valid'].rows(light, 1))
        check = cx.temp(samples, 1)
        custom('finite', check, bias)
        cx.issue('mul', mask, mask, check)
        clip = []
        for axis in range(4):
            row = matrix.cols(4 * axis, 4)
            terms = [cx.binary('mul_rows', fields['pnt'].cols(component), row.cols(component))
                     for component in range(3)]
            terms.append(expand(row.cols(3)))
            cx.issue('add', terms[0], terms[0], terms[1])
            cx.issue('add', terms[2], terms[2], terms[3])
            cx.issue('add', terms[0], terms[0], terms[2])
            for term in terms[1:]:
                cx.release(term)
            clip.append(terms[0])
            custom('finite', check, terms[0])
            cx.issue('mul', mask, mask, check)
        divisor = clip.pop()
        cx.issue('fill', check, check, 0.)
        cx.issue('greater', check, divisor, check)
        cx.issue('mul', mask, mask, check)
        for coord in clip:
            cx.issue('abs', check, coord)
            custom('lte', check, check, divisor.ref())
            cx.issue('mul', mask, mask, check)
        cx.issue('copy', fields['projected'].cols(light), mask)
        cx.issue('lt', check, divisor, 2.**-126)
        factor = cx.binary('fill', divisor, 2.**24)
        scale = cx.select(check, factor, 1.)
        cx.release(factor)
        cx.issue('mul', divisor, divisor, scale)
        inverse = prim_recip.emit_recip_or(cx, divisor, mask, 0., seed=_ray_prim._exact_seed, steps=0)
        cx.release(divisor)
        for coord in clip:
            cx.issue('fill', check, check, 0.)
            cx.issue('copy_if', check, coord, mask)
            cx.issue('mul', check, check, scale)
            cx.issue('mul', coord, check, inverse)
        cx.release(scale)
        cx.release(inverse)
        dx, dy, receiver = clip
        cx.issue('offset', receiver, receiver, 1.)
        cx.issue('scale', receiver, receiver, .5)
        cx.issue('sub', receiver, receiver, bias)
        cx.release(bias)
        cx.issue('neg', dy, dy)
        top, left = _axis(cx, dy, height), _axis(cx, dx, width)
        indices = cx.temp(samples, 4, nl.uint32)
        address = cx.temp(samples, 1)
        for tap in range(4):
            for axis, (base, delta, size) in enumerate(((top, tap // 2, height), (left, tap % 2, width))):
                cx.issue('offset', check, base, float(delta))
                custom('clamp', check, check, float(size - 1))
                output = fields['texel_rc'].cols(8 * light + 2 * tap + axis)
                selected = cx.select(mask, check, -1.)
                cx.issue('copy', output, selected)
                cx.release(selected)
                if axis == 0:
                    cx.issue('scale', address, check, float(width))
                else:
                    cx.issue('add', indices.cols(tap), address, check)
        for tile in (address, top, left, check):
            cx.release(tile)
        depths = cx.temp(samples, 4)
        custom('gather', depths, fields['depth'].rows(light, 1), indices.ref())
        cx.release(indices)
        bits = cx.binary('ge', depths, 0.)
        bounds = cx.binary('le', depths, 1.)
        cx.issue('mul', bits, bits, bounds)
        cx.release(bounds)
        for tap in range(4):
            value = depths.cols(tap)
            custom('lte', value, receiver, value.ref())
            cx.issue('mul', value, value, mask)
        cx.issue('mul', bits, bits, depths)
        cx.issue('copy', fields['passed'].cols(4 * light, 4), bits)
        upper = _mix(cx, bits.cols(0), bits.cols(1), dx)
        lower = _mix(cx, bits.cols(2), bits.cols(3), dx)
        visibility = _mix(cx, upper, lower, dy)
        cx.issue('copy', fields['visibility'].cols(light), visibility)
        for tile in (mask, dx, dy, receiver, depths, bits, upper, lower, visibility):
            cx.release(tile)


def build(m: FilterSpec, G=1, *, taps=False) -> _conv.Kernel:
    """The kernel for ``m``; with ``taps`` the taps form (:class:`_Taps`): no map in on-chip memory, the four texels
    of every sample read from the input ``taps``, their addresses written to ``tap_index``."""
    if min(m) < 1:
        raise ValueError('physical tiles require nonempty dimensions')
    cx = _conv.Context(G)
    samples, lights, height, width = m
    sizes = ((samples, 3), (lights, 16), (lights, 1 if taps else height * width), (lights, 1), (samples, 1),
             (lights, 1), (samples, lights), (samples, lights), (samples, lights * 8), (samples, lights * 4))
    for index, (name, size) in enumerate(zip(BINDING.reads + BINDING.writes, sizes, strict=True)):
        cx.fields[name] = cx.temp(*size, nl.float32 if index < 7 else nl.int32)
    cx.instructions['DMA'] = len(sizes)
    fetch = _Taps(cx, {'depth': height * width}) if taps else None
    emit(cx, m)
    ports = _Ports(BINDING, cx, fetch)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets, results = ports.targets, ports.results

    @nki.jit
    def kernel(pnt, light_matrix, depth, bias, valid, light_valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pnt, light_matrix, depth, bias, valid, light_valid)
        for index, source in zip(targets, inputs, strict=True):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in results]
        for target, index in zip(outputs, results, strict=True):
            nisa.dma_copy(dst=target, src=slots[index])
        return tuple(outputs)

    return ports.kernel(_conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                                     kernel, shapes[:6]))


def shadow_filter(pnt, light_matrix, depth, bias, valid, *, light_valid=True):
    spec, data = bind(pnt, light_matrix, depth, bias, valid, light_valid=light_valid)
    if data.visibility.size:
        data = build(spec).simulate(data)
    return ShadowFilter(*(getattr(data, name) for name in BINDING.writes))


# ---- taps form of the map lookups -------------------------------------------------------------------------------
# A map lookup kernel (shadow_filter, shadow_receiver, soft_shadow, cascade_shadow, point_shadow, spotlight_shading,
# projector_light) keeps its maps in every partition and gathers texels from them by address. A map of the default
# shadow_size (256 x 256 float32 texels, 262,144 bytes) does not fit one partition (212,984 bytes), so the kernels
# also build in a taps form: the map fields hold no texels, and each gather from a map field instead writes its
# addresses into the output ``tap_index`` and reads the texels from the input ``taps``, column after column in the
# order of the gathers. The host fetches ``taps`` at those addresses from the full maps between launches (a gather by
# index, data movement only) and launches again until the addresses repeat (``render.wiring.shadow_taps``): one
# fetch for a lookup whose addresses do not depend on texels, two for soft_shadow, whose filter width depends on the
# blockers it found. Every value the kernel computes is the one the map form computes from the same texels.

_GATHERS = ('gather', 'lookup')


class _Ops(list):
    """The operation list of a taps-form build: a gather from a map field is recorded for :meth:`_Taps.close`."""

    def __init__(self, items, taps):
        super().__init__(items)
        self.taps = taps

    def append(self, item):
        kind, dest, source, index = item
        if kind in _GATHERS and source[0] in self.taps.sources:
            super().append(self.taps.site(dest, source, index))
        else:
            super().append(item)


class _Taps:
    """The gathers from the map fields ``sources`` (field name -> texels per field row) of a kernel being emitted.

    Installed on the context before ``emit``; the map fields may be one texel wide (they are never read).
    :meth:`close` after ``emit`` adds the ``taps`` input and the ``tap_index`` output (rows of the gathered
    addresses, one column per gathered texel) and replaces each gather by two copies; ``columns`` holds per column the
    field and the flat offset of the gathered row in the field, so that texel ``tap_index + offset`` of the field's
    flat per-partition array is the one the map form gathers.
    """

    def __init__(self, cx, sources):
        self.cx = cx
        self.sources = {cx.fields[name].slot: (name, texels) for name, texels in sources.items()}
        self.sites, self.columns = [], []
        self.rows = None
        cx.ops = _Ops(cx.ops, self)

    def site(self, dest, source, index):
        rows, width = index[2] - index[1], index[4] - index[3]
        if self.rows not in (None, rows) or dest[2] - dest[1] != rows or dest[4] - dest[3] != width:
            raise ValueError('taps: every gather of a map field has the same rows, as many columns as addresses')
        self.rows = rows
        name, texels = self.sources[source[0]]
        self.sites.append((dest, index, len(self.columns)))
        self.columns.extend([(name, source[1] * texels + source[3])] * width)
        return ('taps', len(self.sites) - 1)

    def close(self):
        """Allocate ``taps`` and ``tap_index`` for the whole kernel and lower the recorded gathers; returns their
        slots."""
        cx = self.cx
        if not self.sites:
            raise ValueError('taps: the kernel gathers nothing from its map fields')
        slots = []
        for dtype in (nl.float32, nl.int32):
            # fresh slots, live from the first to the last instruction: never a reused temporary
            shape = (128, cx.G, self.rows, len(self.columns))
            slots.append(len(cx.shapes))
            cx.shapes.append(shape)
            cx.dtypes.append(dtype)
            cx.live += 4 * prod(shape[1:])
        cx.peak = max(cx.peak, cx.live)
        values, addresses = slots
        lowered = []
        for item in cx.ops:
            if item[0] != 'taps':
                lowered.append(item)
                continue
            dest, index, first = self.sites[item[1]]
            last = first + index[4] - index[3]
            lowered.append(('copy', (addresses, 0, self.rows, first, last), index, None))
            lowered.append(('copy', dest, (values, 0, self.rows, first, last), None))
        cx.ops = lowered
        count = len(self.sites)
        cx.instructions['GpSimd'] -= cx.G * count
        cx.instructions['Vector'] += 2 * count
        cx.instructions['DMA'] += 1
        return values, addresses


class _Ports:
    """Inputs and outputs of a lookup kernel's build, in the map form or (``taps`` a :class:`_Taps`) the taps form.

    ``targets`` are the slots the kernel function copies its inputs to (the map form: slots 0.. in port order),
    ``results`` the slots it returns (the map form: the slots after the inputs). In the taps form every map field's
    input lands in ``taps`` (the last map field's port carries it; the others are not read) and ``tap_index`` is
    returned last.
    """

    def __init__(self, binding, cx, taps, reads=None, writes=None):
        self.reads = binding.reads if reads is None else reads
        self.writes = binding.writes if writes is None else writes
        self.taps = taps
        count = len(self.reads)
        self.targets = tuple(range(count))
        self.results = tuple(range(count, count + len(self.writes)))
        if taps is None:
            return
        self.values, self.addresses = taps.close()
        names = {name for name, _ in taps.sources.values()}
        carrier = max(index for index, name in enumerate(self.reads) if name in names)
        self.targets = tuple(self.values if index == carrier else slot for index, slot in enumerate(self.targets))
        self.inputs = tuple('taps' if index == carrier else name for index, name in enumerate(self.reads))
        self.results += (self.addresses,)

    def kernel(self, kernel):
        """``kernel`` (built with the map form's ports) with the taps form's ports and its tap columns."""
        if self.taps is None:
            return kernel
        kernel.reads, kernel.writes = self.inputs, (*kernel.writes, 'tap_index')
        if kernel.input_names is not None:
            kernel.input_names = self.inputs
        if kernel.output_names is not None:
            kernel.output_names = (*kernel.output_names, 'tap_index')
        shapes = list(kernel.shapes)
        position = self.inputs.index('taps')
        shapes[position] = self.taps.cx.shapes[self.values]
        kernel.shapes = tuple(shapes)
        if kernel.input_dtypes:
            dtypes = list(kernel.input_dtypes)
            dtypes[position] = np.float32
            kernel.input_dtypes = tuple(dtypes)
        kernel.tap_columns = tuple(self.taps.columns)
        return kernel
