"""Build-time tile context and the host half of a single-segment kernel."""

import json
import os
import re
import shlex
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from math import prod
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
from nki import _config

from neuron_sim import ops
from neuron_sim.runtime import executor
from neuron_sim.runtime import layout
from neuron_sim.runtime.launcher import MissingSegment
from neuron_sim.runtime.tree import body_levels

CAPACITY = 212984
_ACTIVATIONS = ("abs", "recip_lut", "rsqrt_lut", "sin", "arctan", "exp")


class CapacityError(ValueError):
    pass


class PackingError(CapacityError):
    """The live working set fits, but packing the slots into SBUF exceeds it by ``excess`` bytes/partition."""

    def __init__(self, message, excess):
        super().__init__(message)
        self.excess = int(excess)


@dataclass(frozen=True)
class Tile:
    slot: int
    first: int
    end: int
    col: int
    stop: int

    @property
    def shape(self):
        return self.end - self.first, self.stop - self.col

    def rows(self, start, length):
        if start < 0 or start + length > self.shape[0]:
            raise IndexError((start, length))
        return replace(self, first=self.first + start, end=self.first + start + length)

    def cols(self, start, width=1):
        if start < 0 or start + width > self.shape[1]:
            raise IndexError((start, width))
        return replace(self, col=self.col + start, stop=self.col + start + width)

    def ref(self):
        return self.slot, self.first, self.end, self.col, self.stop


class _Emission(dict):
    def __init__(self, context):
        super().__init__(dict.fromkeys(("Tensor", "Vector", "Scalar", "GpSimd", "DMA"), 0))
        self.context = context


class Context:
    """Static emission: slots are SBUF tiles, slices are zero-cost aliases.

    ``partitions`` (P) is the number of SBUF partitions one environment spans. With P = 1 (the default) a tile
    row is one environment's particle, pair, node or element; with P > 1 a wide tile of ``wide_rows(n)`` rows
    holds the environment's ``n`` elements spread over its P partitions (``layout.Placement``). The tile model
    is the same: an emitter that works per element runs unchanged on wide tiles.
    """

    def __init__(self, G, partitions=1):
        if type(G) is not int or G < 1:
            raise ValueError("G must be a positive integer")
        layout.envs_per_batch(G, partitions)  # P divides 128, and G and P do not both exceed 1
        self.G = G
        self.partitions = int(partitions)
        self.fields, self.shapes, self.ops = {}, [], []
        self.dtypes = []
        self.free = set()
        self.live = self.peak = 0
        self.instructions = _Emission(self)

    def wide_rows(self, count):
        """Rows of a wide tile that holds ``count`` elements of one environment: ``ceil(count / P)``."""
        return layout.wide_rows(count, self.partitions)

    @property
    def slot_bytes(self):
        """Estimate including retired slots, before compiler allocation."""
        return 4 * sum(prod(shape[1:]) for shape in self.shapes)

    def temp(self, rows, width, dtype=nl.float32):
        shape = (128, self.G, rows, width)
        size = 4 * prod(shape[1:])
        if self.live + size > CAPACITY:
            raise CapacityError(f"{self.live + size} bytes/partition exceeds {CAPACITY}")
        slot = next((index for index in sorted(self.free)
                     if self.shapes[index] == shape and self.dtypes[index] == dtype), None)
        if slot is None:
            slot = len(self.shapes)
            self.shapes.append(shape)
            self.dtypes.append(dtype)
        else:
            self.free.remove(slot)
        self.live += size
        self.peak = max(self.peak, self.live)
        return Tile(slot, 0, rows, 0, width)

    def release(self, tile):
        if tile.slot in self.free or tile.ref()[1:] != (0, self.shapes[tile.slot][2], 0, self.shapes[tile.slot][3]):
            raise ValueError("release requires a live whole tile")
        self.free.add(tile.slot)
        self.live -= 4 * prod(self.shapes[tile.slot][1:])

    def issue(self, op, dst, left, right=None):
        if op in ("mul", "sub", "add") and right is None:
            right = left
        unary = ("copy", *_ACTIVATIONS, "recip_exact", "rsqrt_exact", "min_cols", "sum_cols", "signbit", "neg")
        immediate = ("fill", "lt", "ge", "gt", "le", "or_mask", "recip_step", "rsqrt_step", "scale", "offset",
                     "mask_bits")
        if op not in (*unary, *immediate, "mul", "mul_rows", "add", "sub", "copy_if", "greater"):
            raise ValueError(f"unknown tile operation: {op}")
        if op in unary and right is not None:
            raise ValueError(f"unexpected right operand: {op}")
        if op in immediate and not isinstance(right, (int, float)):
            raise ValueError(f"expected immediate: {op}")
        if op not in (*unary, *immediate) and not isinstance(right, Tile):
            raise ValueError(f"expected tile: {op}")
        expected = (left.shape[0], 1) if op in ("min_cols", "sum_cols") else left.shape
        rhs_shape = (1, left.shape[1]) if op == "mul_rows" else dst.shape
        if dst.shape != expected or (isinstance(right, Tile) and rhs_shape != right.shape):
            raise ValueError("tile shape mismatch")
        self.ops.append((op, dst.ref(), left.ref(), right.ref() if isinstance(right, Tile) else right))
        engine = "Vector"
        if op in (*_ACTIVATIONS, "recip_step", "rsqrt_step"):
            engine = "Scalar"
        elif op == "rsqrt_exact":
            engine = "GpSimd"
        self.instructions[engine] += 1

    def binary(self, op, left, right=None):
        dst = self.temp(*left.shape)
        self.issue(op, dst, left, right)
        return dst

    def select(self, mask, on_true, on_false):
        dst = self.temp(*on_true.shape)
        if isinstance(on_false, Tile):
            self.issue("copy", dst, on_false)
        else:
            self.issue("fill", dst, dst, float(on_false))
        self.issue("copy_if", dst, on_true, mask)
        return dst


def _runs(indices):
    start = 0
    for end in range(1, len(indices) + 1):
        if end == len(indices) or indices[end] != indices[end - 1] + 1:
            yield start, int(indices[start]), end - start
            start = end


def gather_static(cx, src, idx):
    dst = cx.temp(len(idx), src.shape[1])
    for packed, body, length in _runs(idx):
        cx.issue("copy", dst.rows(packed, length), src.rows(body, length))
    return dst


def scatter_static(cx, dst, idx, src):
    for packed, body, length in _runs(idx):
        cx.issue("copy", dst.rows(body, length), src.rows(packed, length))


def scatter_add_static(cx, dst, idx, src):
    for packed, body, length in _runs(idx):
        part = dst.rows(body, length)
        cx.issue("add", part, part, src.rows(packed, length))


def for_levels_down(model):
    return iter(body_levels(model))


def for_levels_up(model):
    return reversed(body_levels(model))


def constant_array(values):
    """``values`` as a new C-contiguous array that owns its writable bytes (same dtype, shape and bits).

    The trn2 tracer of NKI 0.8.1 hands a kernel constant to its IR builder as a writable buffer and refuses a
    read-only one with a ``TypeError`` (``shared_constant(): incompatible function arguments``) that names the
    MLIR types instead; the NKI simulator copies any array. A broadcast view (``np.broadcast_to``), a frozen
    model table or a contiguous view of one is read-only, and ``np.ascontiguousarray`` returns such an array
    unchanged."""
    return np.array(values, copy=True, order="C")


def shared_constant(values):
    """``nl.shared_constant`` of a copy of ``values`` (``constant_array``): the one way kernels embed a constant
    table, on the simulator and on the chip alike."""
    return nl.shared_constant(constant_array(values))


def _view(slots, ref):
    index, first, end, col, stop = ref
    return slots[index][:, :, first:end, col:stop]


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        dst = _view(slots, dest)
        lhs = _view(slots, left)
        if op == "copy":
            nisa.tensor_copy(dst=dst, src=lhs, engine=nisa.vector_engine)
        elif op == "fill":
            nisa.memset(dst=dst, value=right, engine=nisa.vector_engine)
        elif op == "copy_if":
            nisa.tensor_copy_predicated(dst=dst, src=lhs, predicate=_view(slots, right).view(nl.uint32))
        elif op in ("sin", "arctan", "exp"):
            func = nl.sin if op == "sin" else (nl.arctan if op == "arctan" else nl.exp)
            nisa.activation(dst=dst, data=lhs, op=func)
        elif op == "signbit":
            nisa.tensor_scalar(dst=dst, data=lhs.view(nl.int32), op0=nl.less, operand0=0, engine=nisa.vector_engine)
        elif op == "mask_bits":
            nisa.tensor_scalar(dst=dst.view(nl.uint32), data=lhs.view(nl.uint32), op0=nl.bitwise_and,
                               operand0=right, engine=nisa.vector_engine)
        elif op == "neg":
            nisa.tensor_scalar(dst=dst.view(nl.int32), data=lhs.view(nl.int32), op0=nl.bitwise_xor,
                               operand0=-2147483648, engine=nisa.vector_engine)
        elif op in ("scale", "offset"):
            func = nl.multiply if op == "scale" else nl.add
            nisa.tensor_scalar(dst=dst, data=lhs, op0=func, operand0=right, engine=nisa.vector_engine)
        elif op == "greater":
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=_view(slots, right), op=nl.greater, engine=nisa.vector_engine)
        elif op in ("abs", "recip_lut", "rsqrt_lut"):
            func = nl.abs if op == "abs" else (nl.reciprocal if op == "recip_lut" else nl.rsqrt)
            nisa.activation(dst=dst, data=lhs, op=func)
        elif op == "recip_exact":
            nisa.reciprocal(dst=dst, data=lhs)
        elif op == "rsqrt_exact":
            nisa.tensor_scalar(dst=dst, data=lhs, op0=nl.rsqrt, operand0=0., engine=nisa.engine.gpsimd)
        elif op == "min_cols":
            nisa.tensor_reduce(dst=dst, data=lhs, op=nl.min, axis=(3,))
        elif op == "sum_cols":
            nisa.tensor_reduce(dst=dst, data=lhs, op=nl.add, axis=(3,), engine=nisa.vector_engine)
        elif op == "mul_rows":
            rhs = _view(slots, right).broadcast(2, lhs.shape[2])
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=nl.multiply, engine=nisa.vector_engine)
        elif op == "le":
            nisa.tensor_scalar(dst=dst, data=lhs, op0=nl.less_equal, operand0=right, engine=nisa.vector_engine)
        elif op == "or_mask":
            nisa.tensor_scalar(dst=dst, data=lhs, op0=nl.bitwise_or, operand0=right, engine=nisa.vector_engine)
        elif op in ("lt", "ge", "gt"):
            func = {"lt": nl.less, "ge": nl.greater_equal, "gt": nl.greater}[op]
            nisa.tensor_scalar(dst=dst, data=lhs, op0=func, operand0=right, engine=nisa.vector_engine)
        elif op in ("recip_step", "rsqrt_step"):
            scale = -1.0 if op == "recip_step" else -0.5
            nisa.tensor_scalar(dst=dst, data=lhs, op0=nl.multiply, operand0=scale, op1=nl.add, operand1=right,
                               engine=nisa.scalar_engine)
        elif op in ("mul", "add", "sub"):
            rhs = _view(slots, right)
            if op == "mul":
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=nl.multiply, engine=nisa.vector_engine)
            elif op == "add":
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=nl.add, engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=nl.subtract, engine=nisa.vector_engine)
        else:
            raise ValueError(f"unknown tile operation: {op}")


# Comparison and masked-write operations shared by the snapshot exchange kernels (render and coupling).

def vector_op(cx, name, dst, left, right=None):
    """Record a comparison or masked-write operation that ``execute_compare_ops`` runs."""
    cx.ops.append((name, dst.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector'] += 1


def execute_compare_ops(tiles, ops):
    """Run ``zero_test``, ``row_sum``, ``put``, ``xor`` and ``equal``; hand every other operation to ``execute_ops``."""
    for instruction in ops:
        name, dest, left, right = instruction
        dst = _view(tiles, dest)
        src = _view(tiles, left)
        if name == 'zero_test':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif name == 'row_sum':
            nisa.tensor_reduce(dst=dst, data=src.permute((0, 1, 3, 2)), axis=(3,), op=nl.add)
        elif name == 'put':
            mask = _view(tiles, right).view(nl.uint32)
            row = src.broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=row.broadcast(3, dst.shape[3]) if src.shape[3] == 1 else row,
                                        predicate=mask.broadcast(3, dst.shape[3]) if mask.shape[3] == 1 else mask)
        elif name in ('xor', 'equal'):
            rhs = _view(tiles, right)
            func = nl.bitwise_xor if name == 'xor' else nl.equal
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, dst.shape[3]) if src.shape[3] == 1 else src,
                               data2=rhs.broadcast(2, dst.shape[2]) if rhs.shape[2] == 1 else rhs,
                               op=func, engine=nisa.vector_engine)
        else:
            execute_ops(tiles, (instruction,))


def zeros(cx, rows, width, dtype=nl.float32):
    """A new tile filled with zeros."""
    tile = cx.temp(rows, width, dtype)
    cx.issue('fill', tile, tile, 0)
    return tile


def same_bits(cx, current, prior):
    """1 where two tiles hold the same bits, else 0."""
    bits = cx.temp(*current.shape, nl.int32)
    vector_op(cx, 'xor', bits, current, prior)
    equal = cx.temp(*current.shape)
    vector_op(cx, 'zero_test', equal, bits)
    cx.release(bits)
    return equal


def _allocated_bytes(folder):
    path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(path.read_text())['functions']
    intervals = []
    for allocation in function['allocations']:
        if allocation.get('Skind') == 'register' and 'memorylocations' not in allocation:
            continue
        for location in allocation['memorylocations']:
            reserved = location.get('runtime_reserved', False)
            if type(reserved) is not bool:
                raise ValueError(f'Unexpected SB reservation: {location}')
            if location['type'] != 'SB' or reserved:
                continue
            partitions, width = location['dims']
            start = location['addr']
            # A tile on fewer than 128 partitions (channels on the partition axis, as observation_stats lays them
            # out) holds the same address range on the partitions it uses: counted as a full-height interval.
            if (location['allocated'] is not True or type(partitions) is not int or not 0 < partitions <= 128
                    or type(width) is not int or width <= 0
                    or type(start) is not int or start < 0):
                raise ValueError(f'Unexpected SB allocation: {location}')
            intervals.append((start, start + width))
    used = end = 0
    for start, stop in sorted(intervals):
        used += max(0, stop - max(start, end))
        end = max(end, stop)
    return used


def _compiler_flags():
    flags = []
    passes = {'coloring_allocator_sb': None}
    arguments = iter(shlex.split(_config.neuron_cc_flags.value or ''))
    for flag in arguments:
        option, separator, value = flag.partition('=')
        if option != '--internal-print-after':
            flags.append(flag)
            continue
        if not separator:
            value = next(arguments, '')
        if not value or value.startswith('-'):
            raise ValueError('Missing compiler pass for --internal-print-after')
        for name in value.split(','):
            if not re.fullmatch(r'[A-Za-z_][\w.-]*', name):
                raise ValueError(f'Invalid compiler pass for --internal-print-after: {name!r}')
            passes[name] = None
    return tuple(flags), '--internal-print-after=' + ','.join(passes)


class _SbufPeak:
    """Keep the positional build ABI, including subclasses with their own post-init."""

    def __get__(self, kernel, owner=None):
        if kernel is None:
            raise AttributeError('sbuf_peak requires a build')
        return vars(kernel)['sbuf_peak']

    def __set__(self, kernel, value):
        if isinstance(kernel.instructions, _Emission):
            context = kernel.instructions.context
            kernel.sbuf_estimate = context.slot_bytes
            kernel.live_peak = context.peak
        elif kernel.sbuf_estimate is None:
            kernel.sbuf_estimate = value
        kernel.instructions = dict(kernel.instructions)
        vars(kernel)['sbuf_peak'] = value


@dataclass
class Kernel:
    segment: str
    reads: tuple
    writes: tuple
    G: int
    instructions: dict
    sbuf_estimate: int | None = field(default=None, kw_only=True)
    live_peak: int | None = field(default=None, kw_only=True)
    sbuf_peak: int = _SbufPeak()
    function: object
    shapes: tuple
    input_dtypes: tuple = ()
    input_names: tuple | None = None
    output_names: tuple | None = None
    partitions: int = field(default=1, kw_only=True)
    port_tiles: dict = field(default_factory=dict, kw_only=True)
    port_fills: dict = field(default_factory=dict, kw_only=True)
    _allocations: dict = field(default_factory=dict, kw_only=True, repr=False, compare=False)

    # ``partitions`` (P) is the number of SBUF partitions one environment spans. P = 1 is the default layout.
    # With P > 1 a launch covers 128 / P environments; ``port_tiles`` maps a port to "wide", "replicated" or
    # "compact" (``layout.TILES``; a port it omits is "replicated") and ``port_fills`` maps a wide port to the value
    # of its padding elements (default: copies of the environment's first element). ``G`` must then be 1.
    # A port's fill must equal the stored field's (``FieldSpec.tile_fill``): launches compare the placements.
    # The fill holds only until a kernel writes the field; a kernel never relies on the padding of a field a
    # kernel writes and clears it with ``layout.wide_valid`` (see ``layout.TILES``).

    def __post_init__(self):
        """Check the layout options when they are set; a default-layout kernel skips every check."""
        if self.partitions == 1 and not self.port_tiles and not self.port_fills:
            return
        try:
            layout.envs_per_batch(self.G, self.partitions)
        except (TypeError, ValueError) as error:
            raise ValueError(f'{self.segment}: G {self.G}, partitions {self.partitions}: {error}') from None
        for port, tile in self.port_tiles.items():
            if tile not in layout.TILES[1:]:
                raise ValueError(f'{self.segment}: port {port} has tile {tile!r}; a kernel port is one of '
                                 f'{layout.TILES[1:]}')
        for port, fill in self.port_fills.items():
            if self.port_tiles.get(port) != 'wide':
                raise ValueError(f'{self.segment}: port {port} has a fill but is not a "wide" port')
            try:
                layout._fill(fill)
            except (TypeError, ValueError) as error:
                raise ValueError(f'{self.segment}: port {port}: {error}') from None

    def placement(self, port):
        """The :class:`~neuron_sim.runtime.layout.Placement` of input or output ``port``."""
        if self.partitions == 1:
            return layout.DEFAULT_PLACEMENT
        return layout.Placement(self.partitions, self.port_tiles.get(port, "replicated"), self.port_fills.get(port))

    @property
    def batch_envs(self):
        """Environments one launch covers: ``128 * G``, or ``128 / P`` with P > 1."""
        return layout.envs_per_batch(self.G, self.partitions)

    @property
    def sbuf_allocated(self):
        return self._allocations.get(self.build_key) if self._allocations else None

    @property
    def build_key(self):
        """The key of the compiled program: the kernel function by what its trace reads
        (``executor.program_key``: a rebuilt function of the same code, closure values and options has the key of
        the first), the shapes, dtypes, ports, compiler options and placements."""
        program = vars(self).get('_program')
        if program is None or program[0] is not self.function:
            program = self.function, executor.program_key(self.function)
            vars(self)['_program'] = program
        return (program[1], self.G, tuple(map(tuple, self.shapes)), tuple(map(np.dtype, self.dtypes)),
                self.reads if self.input_names is None else self.input_names,
                self.writes if self.output_names is None else self.output_names,
                _compiler_flags()[0], os.getenv('NKI_COMPILE_MODE'), _config.platform_target_override.value,
                _config.logical_nc_config.value) + self._placement_key()

    def _placement_key(self):
        """Empty with P = 1, so the key of every default-layout build is unchanged."""
        if self.partitions == 1:
            return ()
        return (('partitions', self.partitions, tuple(sorted(self.port_tiles.items())),
                 tuple(sorted(self.port_fills.items()))),)

    @contextmanager
    def compilation(self, folder):
        """Scope a fresh trn2 compile and publish only its successful allocation."""
        key = self.build_key
        flags, printing = _compiler_flags()
        with _config.neuron_cc_flags(shlex.join((*flags, printing))):
            yield
        used = _allocated_bytes(folder)
        if used > CAPACITY:
            raise CapacityError(f'{used} bytes/partition exceeds {CAPACITY}')
        self._allocations[key] = used

    def batches(self, d):
        """Yield the physical inputs of each launch; the last batch is padded with copies of environment 0.

        With P > 1 each input is laid out by :meth:`placement` (``layout.Placement.spread``) before it takes
        the kernel's shape, so a launch covers ``128 / P`` environments and ``ceil(nenv * P / 128)`` launches
        cover the batch.
        """
        if self.partitions != 1:
            yield from self._wide_batches(d)
            return
        batch = 128 * layout._width(self.G)
        for start in range(0, d.nenv, batch):
            indices = np.arange(start, start + batch)
            indices[indices >= d.nenv] = 0
            inputs = zip(self.reads if self.input_names is None else self.input_names, self.shapes, self.dtypes,
                         strict=True)
            yield tuple(np.ascontiguousarray(getattr(d, name)[indices], dtype=dtype).reshape(shape)
                        for name, shape, dtype in inputs)

    def _wide_batches(self, d):
        batch = self.batch_envs
        names = self.reads if self.input_names is None else self.input_names
        for start in range(0, d.nenv, batch):
            indices = np.arange(start, start + batch)
            indices[indices >= d.nenv] = 0
            inputs = zip(names, self.shapes, self.dtypes, strict=True)
            yield tuple(np.ascontiguousarray(self.placement(name).spread(getattr(d, name)[indices]),
                                             dtype=dtype).reshape(shape)
                        for name, shape, dtype in inputs)

    @property
    def dtypes(self):
        return self.input_dtypes or (np.float32,) * len(self.shapes)

    def simulate_batch(self, *args):
        """Launch this leaf once and return its physical outputs unchanged."""
        return executor.launch(self, *args)

    def idle(self, d):
        """True when every field the kernel writes is empty, as factor_m's of a model with nv = 0 (a soft-body
        scene): there is nothing to compute, so nothing is launched (the simulator refuses a zero-sized tile)."""
        fields = [getattr(d, name, None) for name in self.writes]
        return bool(fields) and all(isinstance(field, np.ndarray) and field.ndim > 1 and not np.prod(field.shape[1:])
                                    for field in fields)

    def simulate(self, d):
        if d.dtype != np.float32:
            raise TypeError("kernel simulation requires float32 Data")
        if self.idle(d):
            return d.replace(**{name: getattr(d, name).copy() for name in self.writes})
        chunks = {name: [] for name in self.writes}
        for args in self.batches(d):
            outputs = self.simulate_batch(*args)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            names = self.writes if self.output_names is None else self.output_names
            physical = dict(zip(names, outputs, strict=True))
            for name in self.writes:
                if name not in physical:
                    # ``output_names`` leaves this declared write out: the kernel does not write it this build
                    # (a zero-size field, or one another step segment owns), so the stored value stays.
                    continue
                host = getattr(d, name)
                array = physical[name]
                if self.partitions != 1:
                    array = self.placement(name).join(np.asarray(array), self.batch_envs, host.shape[1:])
                    chunks[name].append(array.astype(host.dtype, copy=False))
                    continue
                shape = (128 * self.G, *host.shape[1:])
                chunks[name].append(array.reshape(shape).astype(host.dtype, copy=False))
        return d.replace(**{name: np.concatenate(parts)[:d.nenv] if parts else getattr(d, name).copy()
                            for name, parts in chunks.items()})

    def compile(self):
        folder = Path(tempfile.mkdtemp(prefix="neuron_segment_"))
        started = perf_counter()
        with patch.dict(os.environ, NKI_ARTIFACTS_DIR=str(folder), NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
                        NEURON_LOGICAL_NC_CONFIG="1"):
            if Path("/dev/neuron0").exists():
                from neuron_sim.runtime.device import _compile_neff

                _compile_neff(self, str(folder))
            else:
                with self.compilation(folder):
                    try:
                        inputs = zip(self.shapes, self.dtypes, strict=True)
                        args = tuple(np.zeros(shape, dtype) for shape, dtype in inputs)
                        nki.execute(self.function, *args)
                    except ImportError as error:
                        if "nki.runtime" not in str(error):
                            raise
        neff = next((path for path in folder.rglob("*.neff") if path.stat().st_size), None)
        if neff is None:
            raise RuntimeError(f"no NEFF in {folder}")
        opcodes = {}
        for stats in folder.rglob("instruction_stats.txt"):
            for line in stats.read_text().splitlines():
                cells = line.split("│")
                if len(cells) >= 3 and cells[2].strip().isdigit():
                    key = cells[1].strip()
                    opcodes[key] = opcodes.get(key, 0) + int(cells[2])
        return {"neff": str(neff), "artifacts": str(folder), "seconds": perf_counter() - started,
                "compiled_opcodes": opcodes}


def unary_kernel(model, binding, jit, emit, group, rows, width, seed, steps):
    if model is not None:
        return model.cache((__name__, binding.segment, group, rows, width, seed, steps),
                           lambda: unary_kernel(None, binding, jit, emit, group, rows, width, seed, steps))
    cx = Context(group)
    source = cx.temp(rows, width)
    index = emit(cx, source, seed=seed, steps=steps).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += 2

    @jit
    def kernel(data):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=data)
        execute_ops(slots, ops)
        out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[index])
        return out

    return Kernel(binding.segment, binding.reads, binding.writes, group, cx.instructions,
                  cx.peak, kernel, (shapes[0],))


@dataclass(frozen=True)
class Schedule:
    """A composite's static expansion into device segments, never host callbacks."""

    steps: tuple[str, ...]


@dataclass(frozen=True)
class LocalPlan:
    """run(data, launch) returns Data; launch(leaf_kernel, *batch_args) returns NKI outputs."""

    run: Callable


def run_local_plan(kernel, d, name):
    """Simulate ``kernel``, a :class:`LocalPlan`, on ``d``: every leaf it launches runs on the NKI simulator.

    Returns the plan's Data and the record of its launches (instructions and SBUF peak per leaf) under ``name``.
    """
    if d.dtype != np.float32:
        raise TypeError("kernel simulation requires float32 Data")
    steps = []

    def launch(leaf, *args):
        outputs = leaf.simulate_batch(*args)
        steps.append({"executed": "simulator", "kernel_module": name, "kernel": leaf.segment,
                      "instructions": dict(leaf.instructions), "sbuf_peak": leaf.sbuf_peak,
                      # the full version of a leaf whose block schedule left out rows (resident_plan.repair_of)
                      **({"repair": True} if hasattr(leaf, "repairs") else {})})
        return outputs

    result = kernel.run(d, launch)
    return result, _schedule_info(name, steps)


def _schedule_info(name, steps):
    counts = Counter()
    for step in steps:
        counts.update(step["instructions"])
    return {"executed": "simulator", "kernel_module": name, "kernel": name,
            "steps": steps, "instructions": dict(counts),
            "sbuf_peak": max((step["sbuf_peak"] for step in steps), default=0)}


def run_segment(m, d, segment):
    return _dispatch(m, d, segment, ())


def _dispatch(m, d, segment, parents):
    if segment in parents:
        raise ValueError(f"recursive kernel schedule: {(*parents, segment)}")
    name = ops.label(segment, "kernel")
    try:
        module = ops.locate(segment, "kernel")
    except ops.MissingOperator as error:
        if not error.concerns(segment, "kernel"):
            raise
        raise MissingSegment(f"{segment}: the simulator step requires {ops.label(segment, 'kernel')}") from error
    kernel = m.cache((__name__, segment, 1), lambda: module.build(m, G=1))
    if isinstance(kernel, Schedule):
        steps = []
        for child in kernel.steps:
            d, info = _dispatch(m, d, child, (*parents, segment))
            steps.append(info)
        return d, _schedule_info(name, steps)
    if isinstance(kernel, LocalPlan):
        return run_local_plan(kernel, d, name)
    batches = 0 if kernel.idle(d) else layout.batch_count(d.nenv, kernel.G, getattr(kernel, 'partitions', 1))
    return kernel.simulate(d), {"executed": "simulator", "kernel_module": name, "kernel": name,
                                "instructions": {key: count * batches for key, count in kernel.instructions.items()},
                                "sbuf_peak": kernel.sbuf_peak}
