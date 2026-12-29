"""Inline reciprocal square root and three-component normalization."""

import nki

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import unary_kernel
from neuron_sim.primitives.prim_recip import _refined, _split, _table_domain
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="prim_rsqrt",
    summary="Inline reciprocal square root and three-component normalization on resident float32 tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit_rsqrt", "emit_rsqrt_rounded", "emit_normalize3"),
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
    an ulp on some inputs. The table plus two Newton steps is 1 ulp off for 26% (perfect squares included).
    :func:`emit_rsqrt_rounded` is correctly rounded on both."""
    if exact:
        if seed is not None:
            raise ValueError("exact=True takes no seed")
        return cx.binary("rsqrt_exact", x)
    mask = _table_domain(cx, x, 2.**-64, 2.**64)
    return _refined(cx, x, mask, "rsqrt", seed, steps)


def _product(cx, left, right, left_halves, right_halves):
    """Dekker's product: ``left * right = product + error`` exactly, from Veltkamp halves of both factors."""
    product = cx.binary("mul", left, right)
    error = cx.binary("mul", left_halves[0], right_halves[0])
    cx.issue("sub", error, error, product)
    term = cx.temp(*left.shape)
    for one, other in ((left_halves[0], right_halves[1]), (left_halves[1], right_halves[0]),
                       (left_halves[1], right_halves[1])):
        cx.issue("mul", term, one, other)
        cx.issue("add", error, error, term)
    cx.release(term)
    return product, error


def _sum(cx, left, right):
    """Knuth's sum: ``left + right = total + error`` exactly. Releases both operands."""
    total = cx.binary("add", left, right)
    other = cx.binary("sub", total, left)
    first = cx.binary("sub", total, other)
    cx.issue("sub", first, left, first)
    cx.issue("sub", other, right, other)
    cx.issue("add", first, first, other)
    for tile in (other, left, right):
        cx.release(tile)
    return total, first


def emit_rsqrt_rounded(cx, x):
    """1 / sqrt(x) correctly rounded: the float32 nearest the exact value, the same bits on every device.

    ``emit_rsqrt(exact=True)`` is faithful only, and not the same on every device (the GpSimd rsqrt is 1 ulp off
    for 13% of inputs on Trainium2, the NKI simulator's ``1 / sqrt(x)`` for about a quarter). Here:

    1. ``x = s * 4**k`` with ``s`` in [1, 4) (a subnormal ``x`` first scaled by 2**24); ``2**-k`` is the device
       rsqrt of ``4**k`` snapped to its power of two, and ``y = rsqrt(s)``. Both may be an ulp off.
    2. The correctly rounded value is ``y`` or its neighbour on the side of ``t = 1 / sqrt(s)``: the sign of
       ``s * y**2 - 1`` (Dekker's products ``s * y = V + v``, ``V * y = W + w``, ``v * y = G + g``) gives the side,
       ``u`` the signed step to the neighbour, and ``t`` lies past the midpoint ``m = y + u / 2`` exactly when
       ``D = s * m**2 - 1 = (W - 1) + w + G + g + (V + v) u + s u**2 / 4`` has the sign opposite to ``u``. ``D`` is
       summed with Knuth's error-free sums to within about 2**-70; no float32 input has ``0 < |D| < 2**-50`` (the
       closest, s = 0x403a18e3, has 2**-50.7; every input of [1, 4) was checked). If ``y`` is an ulp from the
       correctly rounded value, ``t`` is past that midpoint, so one step suffices.
    3. ``y`` moves one step where it must, then scales back by ``2**-k`` (and 2**12 for a subnormal ``x``).

    Zero, negative, infinite and NaN inputs give NumPy's ``1 / sqrt(x)``: +-inf for +-0, NaN for a negative
    input, 0 for inf, NaN for NaN (its sign and payload aside). Cost: 122 Vector and 2 GpSimd instructions
    (``exact=True``: 1 GpSimd).
    """
    small = cx.binary("lt", x, 2.**-126)
    value = cx.binary("scale", small, 2.**24 - 1)
    cx.issue("offset", value, value, 1.)
    cx.issue("mul", value, value, x)                      # x, or a subnormal x times 2**24
    cx.issue("scale", small, small, 2.**12 - 1)
    cx.issue("offset", small, small, 1.)                  # 2**12 for a subnormal x, else 1
    power = cx.binary("mask_bits", value, 0x7F800000)
    even = cx.binary("mask_bits", value, 0x00800000)      # the biased exponent is odd: the exponent is even
    cx.issue("gt", even, even, 0.)
    cx.issue("scale", even, even, .5)
    cx.issue("offset", even, even, .5)
    cx.issue("mul", power, power, even)                   # 4**k
    cx.issue("rsqrt_exact", power, power)                 # 2**-k within an ulp ...
    cx.issue("scale", power, power, 1.25)
    cx.issue("mask_bits", power, power, 0x7F800000)       # ... and exactly
    cx.issue("mul", value, value, power)
    cx.issue("mul", value, value, power)                  # s in [1, 4)
    y = cx.binary("rsqrt_exact", value)
    value_halves, y_halves = _split(cx, value), _split(cx, y)
    big, small_part = _product(cx, value, y, value_halves, y_halves)     # V + v = s * y
    for tile in value_halves:
        cx.release(tile)
    big_halves = _split(cx, big)
    unit, unit_error = _product(cx, big, y, big_halves, y_halves)        # W + w = V * y
    for tile in big_halves:
        cx.release(tile)
    small_halves = _split(cx, small_part)
    cross, cross_error = _product(cx, small_part, y, small_halves, y_halves)   # G + g = v * y
    for tile in (*small_halves, *y_halves):
        cx.release(tile)
    cx.issue("offset", unit, unit, -1.)                   # W - 1, exact
    side = cx.binary("add", unit, unit_error)
    cx.issue("add", side, side, cross)
    cx.issue("lt", side, side, 0.)                        # s * y**2 < 1: t above y
    up = cx.binary("mask_bits", y, 0x7F800000)
    down = cx.binary("greater", y, up)
    cx.issue("scale", down, down, .5)
    cx.issue("offset", down, down, .5)
    cx.issue("scale", up, up, 2.**-23)                    # the step above y
    cx.issue("mul", down, down, up)                       # the step below y
    cx.issue("add", up, up, down)
    cx.issue("mul", up, up, side)
    cx.issue("sub", up, up, down)                         # u: +step above where t is above y, -step below else
    cx.release(down)
    cx.release(side)
    tail = cx.binary("mul", up, up)
    cx.issue("mul", tail, tail, value)
    cx.issue("scale", tail, tail, .25)                    # s * u**2 / 4
    cx.release(value)
    term = cx.binary("mul", small_part, up)
    cx.issue("add", tail, tail, term)                     # + v * u
    cx.issue("add", tail, tail, cross_error)
    cx.release(small_part)
    cx.release(cross_error)
    cx.issue("mul", term, big, up)                        # V * u, exact
    cx.release(big)
    high, low = _sum(cx, unit, term)
    middle, middle_error = _sum(cx, unit_error, cross)
    cx.issue("add", tail, tail, middle_error)
    cx.release(middle_error)
    middle, middle_error = _sum(cx, low, middle)
    cx.issue("add", tail, tail, middle_error)
    cx.release(middle_error)
    high, low = _sum(cx, high, middle)
    cx.issue("add", tail, tail, low)
    cx.release(low)
    cx.issue("add", high, high, tail)                     # D, its sign exact
    cx.release(tail)
    cx.issue("mul", high, high, up)
    cx.issue("lt", high, high, 0.)
    cx.issue("mul", up, up, high)
    cx.release(high)
    cx.issue("add", y, y, up)
    cx.release(up)
    cx.issue("mul", y, y, power)
    cx.issue("mul", y, y, small)
    for tile in (power, small, even):
        cx.release(tile)
    result = cx.binary("recip_exact", x)                  # +-0: +-inf, inf: 0, NaN: NaN
    flag = cx.binary("lt", x, 0.)
    invalid = cx.temp(*x.shape)
    cx.issue("fill", invalid, invalid, float("inf"))
    cx.issue("sub", invalid, invalid, invalid)            # NaN
    cx.issue("copy_if", result, invalid, flag)            # negative: NaN
    cx.issue("gt", flag, x, 0.)
    cx.issue("lt", invalid, x, float("inf"))
    cx.issue("mul", flag, flag, invalid)
    cx.release(invalid)
    cx.issue("copy_if", result, y, flag)
    cx.release(flag)
    cx.release(y)
    return result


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
