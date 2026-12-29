"""Inline reciprocal square root and three-component normalization."""

import nki

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import unary_kernel
from neuron_sim.primitives.prim_recip import _refined, _table_domain
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="prim_rsqrt",
    summary="Inline reciprocal square root and three-component normalization on resident float32 tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit_rsqrt", "emit_normalize3"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding("prim_rsqrt", ("x",), ("rsqrt",))
_MIN_NONTINY_SUM = float.fromhex("0x1.4484bep-100")


def emit_rsqrt(cx, x, *, seed=None, steps=2, exact=False):
    """1 / sqrt(x). By default the Scalar-engine table seeds ``steps`` Newton steps, with the GpSimd-engine rsqrt
    outside [2**-64, 2**64]. ``exact=True`` takes the GpSimd-engine rsqrt everywhere. It is faithful, not
    correctly rounded: on Trainium2 (chip day r2, tests/chip/primitives/test_prim_recip.py) every input in [1, 4)
    is within 1 ulp of the correctly rounded 1 / sqrt(x) and 2,178,435 of those 16,777,216 (13.0%) are 1 ulp off,
    as are 13% of random normal inputs; perfect squares such as 25 and 100 are exact. The NKI simulator computes
    float32 ``1 / sqrt(x)`` (two roundings), 1 ulp off for about a quarter of inputs, so the two devices differ by
    an ulp on some inputs. The table plus two Newton steps is 1 ulp off for 26% (perfect squares included)."""
    if exact:
        if seed is not None:
            raise ValueError("exact=True takes no seed")
        return cx.binary("rsqrt_exact", x)
    mask = _table_domain(cx, x, 2.**-64, 2.**64)
    return _refined(cx, x, mask, "rsqrt", seed, steps)


def build(m=None, G=1, *, rows=1, width=1, seed=None, steps=2):
    return unary_kernel(m, BINDING, nki.jit, emit_rsqrt, G, rows, width, seed, steps)


def emit_normalize3(cx, v):
    if v.shape[1] != 3:
        raise ValueError("normalize3 needs three columns")
    squares = cx.binary("mul", v, v)
    total = cx.binary("add", squares.cols(0), squares.cols(1))
    cx.issue("add", total, total, squares.cols(2))
    cx.release(squares)
    zero = cx.binary("lt", total, 2.**-149)
    one = cx.binary("fill", total, 1.)
    safe = cx.select(zero, one, total)
    cx.release(zero)
    cx.release(one)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    finite = cx.binary("lt", total, float("inf"))
    factor = cx.select(finite, inverse, 1.)
    length = cx.binary("mul", total, factor)
    cx.release(factor)
    cx.release(finite)
    tiny = cx.binary("lt", total, _MIN_NONTINY_SUM)
    cx.release(total)
    unit = cx.temp(*v.shape)
    fallback = cx.temp(*length.shape)
    for col in range(3):
        output = unit.cols(col)
        cx.issue("mul", output, v.cols(col), inverse)
        cx.issue("fill", fallback, fallback, float(col == 0))
        cx.issue("copy_if", output, fallback, tiny)
    cx.release(tiny)
    cx.release(fallback)
    cx.release(inverse)
    return unit, length
