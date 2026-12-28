"""Four midpoint deposits and one enthalpy inversion on resident MPM tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

_TABLES = ("specific_heat", "solidus", "liquidus", "latent_heat")
_INTS = ("material", "valid", "material_mask", "enabled")
BINDING = Binding("mpm_moving_heat",
                  ("position", "mass", "volume", "material", "valid", "enthalpy", *_TABLES,
                   "start", "end", "radius", "power", "material_mask", "dt", "enabled"),
                  ("supplied_heat", "absorbed_heat", "unabsorbed_heat", "source_particle_heat",
                   "particle_heat", "particle_enthalpy", "particle_temperature", "liquid_fraction"))


def _expand(cx, tile, shape):
    result = cx.temp(*shape)
    cx.ops.append(("expand", result.ref(), tile.ref(), None))
    cx.instructions["Vector"] += 1
    return result


def _gather(cx, table, index, result):
    cx.ops.append(("lookup", result.ref(), table.ref(), index.ref()))
    cx.instructions["GpSimd"] += cx.G


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary("recip_exact", arg), steps=0)


def _supply(cx):
    fields = cx.fields
    supplied = fields["supplied_heat"]
    power = cx.select(fields["enabled"], fields["power"], 0.)
    cx.issue("mul_rows", supplied, power, fields["dt"])
    cx.release(power)
    return cx.binary("scale", supplied, .25)


def _deposit(cx, active, index):
    fields = cx.fields
    absorbed, missed, deposited = (fields[name] for name in BINDING.writes[1:4])
    enabled = fields["enabled"]
    portion = _supply(cx)
    radius = cx.select(enabled, fields["radius"], 0.)
    cx.issue("mul", radius, radius)
    squared = _expand(cx, radius, deposited.shape)
    cx.release(radius)
    volume = cx.select(active, fields["volume"], 0.)
    sizes = cx.temp(*deposited.shape)
    cx.issue("fill", sizes, sizes, 0.)
    allowed = cx.temp(*active.shape, nl.int32)
    for source in range(sizes.shape[0]):
        mask = fields["material_mask"].rows(source, 1)
        _gather(cx, mask, index, allowed)
        cx.issue("copy_if", sizes.rows(source, 1), volume, allowed)
    cx.release(allowed)
    cx.release(volume)
    axes = []
    for axis in range(3):
        origin = cx.select(enabled, fields["start"].cols(axis), 0.)
        travel = cx.select(enabled, fields["end"].cols(axis), 0.)
        cx.issue("sub", travel, travel, origin)
        component = cx.temp(*active.shape)
        cx.ops.append(("component", component.ref(), fields["position"].ref(), axis))
        cx.instructions["Vector"] += 1
        point = cx.select(active, component, 0.)
        cx.release(component)
        axes.append((origin, travel, _expand(cx, point, deposited.shape)))
        cx.release(point)
    cx.issue("fill", missed, missed, 0.)
    cx.issue("fill", deposited, deposited, 0.)
    for time in (.125, .375, .625, .875):
        distance = cx.binary("fill", deposited, 0.)
        for origin, travel, point in axes:
            center = cx.binary("scale", travel, time)
            cx.issue("add", center, origin, center)
            delta = _expand(cx, center, deposited.shape)
            cx.release(center)
            cx.issue("sub", delta, point, delta)
            cx.issue("mul", delta, delta)
            cx.issue("add", distance, distance, delta)
            cx.release(delta)
        cx.issue("sub", distance, squared, distance)
        inside = cx.binary("ge", distance, 0.)
        weight = cx.select(inside, distance, 0.)
        cx.release(inside)
        cx.release(distance)
        cx.issue("mul", weight, weight, sizes)
        total = cx.temp(*portion.shape)
        cx.issue("sum_cols", total, weight)
        empty = cx.binary("le", total, 0.)
        loss = cx.select(empty, portion, 0.)
        cx.issue("add", missed, missed, loss)
        cx.release(loss)
        cx.issue("add", total, total, empty)
        cx.release(empty)
        inverse = _inverse(cx, total)
        cx.release(total)
        for factor in (inverse, portion):
            scale = _expand(cx, factor, weight.shape)
            cx.issue("mul", weight, weight, scale)
            cx.release(scale)
        cx.release(inverse)
        cx.issue("add", deposited, deposited, weight)
        cx.release(weight)
    cx.issue("sum_cols", absorbed, deposited)
    for axis_tiles in axes:
        for tile in axis_tiles:
            cx.release(tile)
    for tile in (portion, squared, sizes):
        cx.release(tile)


def _phase(cx, active, index):
    fields = cx.fields
    updated, temperature, fraction = (fields[name] for name in BINDING.writes[-3:])
    params = []
    for name in _TABLES:
        raw = cx.temp(*active.shape)
        _gather(cx, fields[name], index, raw)
        params.append(cx.select(active, raw, float(name == "specific_heat")))
        cx.release(raw)
    capacity, lower, width, latent = params
    mass = cx.select(active, fields["mass"], 1.)
    cx.issue("mul", capacity, mass, capacity)
    cx.issue("mul", latent, mass, latent)
    cx.release(mass)
    cx.issue("sub", width, width, lower)
    span = cx.binary("mul", capacity, width)
    cx.issue("add", span, span, latent)
    energy = cx.select(active, updated, 0.)
    excess = cx.binary("mul", capacity, lower)
    cx.issue("sub", excess, energy, excess)
    zero = cx.binary("fill", span, 0.)
    # a span or a capacity at or below the smallest normal float32 is none (mpm_grid_update.static.held, the
    # reference's mpm_phase_enthalpy._phase): its reciprocal is inf; such a span is 0, such a capacity has reciprocal 0
    positive = cx.binary("gt", span, NODE_TINY)
    cx.issue("mul", span, span, positive)
    safe = cx.select(positive, span, 1.)
    inverse = _inverse(cx, safe)
    cx.release(safe)
    ratio = cx.binary("mul", excess, inverse)
    cx.release(inverse)
    step = cx.binary("greater", excess, zero)
    cx.issue("copy_if", step, ratio, positive)
    cx.release(positive)
    cx.release(ratio)
    above = cx.binary("ge", step, 1.)
    cx.issue("fill", fraction, fraction, 1.)
    cx.issue("copy_if", step, fraction, above)
    cx.release(above)
    nonnegative = cx.binary("ge", excess, 0.)
    cx.issue("fill", fraction, fraction, 0.)
    cx.issue("copy_if", fraction, step, nonnegative)
    cx.release(step)
    outside = cx.binary("greater", excess, span)
    cx.release(span)
    cx.release(excess)
    cx.issue("copy_if", nonnegative, zero, outside)
    cx.release(zero)
    cx.release(outside)
    cx.issue("mul", latent, latent, fraction)
    cx.issue("sub", energy, energy, latent)
    capable = cx.binary("gt", capacity, NODE_TINY)
    safe = cx.select(capable, capacity, 1.)
    inverse = _inverse(cx, safe)
    cx.release(safe)
    cx.issue("mul", inverse, inverse, capable)
    cx.issue("mul", temperature, energy, inverse)
    cx.issue("mul", width, width, fraction)
    cx.issue("add", lower, lower, width)
    cx.issue("copy_if", temperature, lower, nonnegative)
    for tile in (*params, energy, inverse, nonnegative, capable):
        cx.release(tile)


def emit(cx):
    fields = cx.fields
    if "mass" not in fields:
        portion = _supply(cx)
        absorbed, missed = fields["absorbed_heat"], fields["unabsorbed_heat"]
        cx.issue("fill", absorbed, absorbed, 0.)
        cx.issue("fill", missed, missed, 0.)
        for _ in range(4):
            cx.issue("add", missed, missed, portion)
        cx.release(portion)
        return
    mass = fields["mass"]
    zero = cx.binary("fill", mass, 0.)
    heavy = cx.binary("greater", mass, zero)
    positive = cx.binary("greater", fields["volume"], zero)
    cx.release(zero)
    cx.issue("mul", heavy, heavy, positive)
    cx.release(positive)
    active = cx.select(fields["valid"], heavy, 0.)
    cx.release(heavy)
    index = cx.temp(*mass.shape, nl.int32)
    cx.issue("fill", index, index, 0)
    cx.issue("copy_if", index, fields["material"], active)
    received, updated = fields["particle_heat"], fields["particle_enthalpy"]
    cx.issue("fill", received, received, 0.)
    cx.issue("copy", updated, fields["enthalpy"])
    if "source_particle_heat" in fields:
        _deposit(cx, active, index)
        deposits = fields["source_particle_heat"]
        for source in range(deposits.shape[0]):
            cx.issue("add", received, received, deposits.rows(source, 1))
        changed = cx.binary("mask_bits", received, 0x7fffffff)
        base = cx.select(changed, fields["enthalpy"], 0.)
        cx.issue("add", base, base, received)
        cx.issue("copy_if", updated, base, changed)
        cx.release(base)
        cx.release(changed)
    _phase(cx, active, index)
    cx.release(index)
    cx.release(active)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind == "lookup":
            target, table, index = (_conv._view(slots, ref) for ref in (dest, source, arg))
            for group in range(target.shape[1]):
                nisa.nc_n_gather(dst=target[:, group, :, :], data=table[:, group, 0, :],
                                 indices=index[:, group, :, :].view(nl.uint32))
        elif kind == "expand":
            target = _conv._view(slots, dest)
            tile = _conv._view(slots, source)
            if tile.shape[2] != target.shape[2]:
                tile = tile.broadcast(2, target.shape[2])
            if tile.shape[3] != target.shape[3]:
                tile = tile.broadcast(3, target.shape[3])
            nisa.tensor_copy(dst=target, src=tile, engine=nisa.vector_engine)
        elif kind == "component":
            tile = slots[source[0]]
            flat = tile.reshape((128, tile.shape[1], 1, tile.shape[2] * 3))
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=flat[:, :, :, arg::3], engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nsource, nmaterial):
    """Fixed capacities; broadcast the four material tables and dt over environments."""
    sizes = (nparticle, nsource, nmaterial)
    if any(type(size) is not int or size < 0 for size in sizes) or not nmaterial or not (nparticle or nsource):
        raise ValueError("expected a material table and at least one particle or source slot")
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nsource=nsource,
                                                          nmaterial=nmaterial))
    cx = _conv.Context(G)
    particle, source = (1, nparticle), (nsource, 1)
    tails = ((nparticle, 3), *(particle,) * 5, *((1, nmaterial),) * 4, (nsource, 3), (nsource, 3),
             source, source, (nsource, nmaterial), (1, 1), source)
    reads = BINDING.reads
    if not nparticle:
        reads = ("power", "dt", "enabled")
    elif not nsource:
        reads = ("mass", "volume", "material", "valid", "enthalpy", *_TABLES)
    for name, tail in zip(BINDING.reads, tails, strict=True):
        if name in reads:
            cx.fields[name] = cx.temp(*tail, nl.int32 if name in _INTS else nl.float32)
    results = (source, source, source, (nsource, nparticle), *(particle,) * 4)
    for name, tail in zip(BINDING.writes, results, strict=True):
        if all(tail):
            cx.fields[name] = cx.temp(*tail)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    indices = tuple(cx.fields[name].slot for name in writes)
    cx.instructions["DMA"] += len(reads) + len(indices)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None,
               arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None):
        inputs = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                  arg14, arg15, arg16)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num in range(len(reads)):
            nisa.dma_copy(dst=slots[num], src=inputs[num])
        execute_ops(slots, ops)
        outputs = []
        for num in indices:
            output = nl.ndarray(shapes[num], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[num])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTS else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(reads)], dtypes, input_names=reads, output_names=writes)
