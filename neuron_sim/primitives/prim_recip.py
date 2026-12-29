"""Inline reciprocal and guarded division on resident float32 tiles."""

import nki

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import unary_kernel
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="prim_recip",
    summary="Inline reciprocal and guarded division on resident float32 tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit_recip", "emit_recip_or", "emit_div", "emit_div_rounded"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding("prim_recip", ("x",), ("recip",))


def _table_domain(cx, magnitude, lower, upper):
    low_ok = cx.binary("ge", magnitude, lower)
    high_ok = cx.binary("lt", magnitude, upper)
    cx.issue("mul", low_ok, low_ok, high_ok)
    cx.release(high_ok)
    return low_ok


def _refined(cx, x, mask, kind, seed, steps):
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative build-time integer")
    safe = cx.select(mask, x, 1.)
    value = cx.binary(kind + "_lut", safe) if seed is None else seed(cx, safe)
    for _ in range(steps):
        product = cx.binary("mul", safe, value)
        if kind == "rsqrt":
            cx.issue("mul", product, product, value)
        cx.issue(kind + "_step", product, product, 2. if kind == "recip" else 1.5)
        cx.issue("mul", value, value, product)
        cx.release(product)
    cx.release(safe)
    result = cx.binary(kind + "_exact", x)
    cx.issue("copy_if", result, value, mask)
    cx.release(value)
    cx.release(mask)
    return result


def emit_recip(cx, x, *, seed=None, steps=1, exact=False):
    """1 / x. By default the Scalar-engine table seeds ``steps`` Newton steps, with the Vector-engine reciprocal
    outside [2**-40, 2**40]. ``exact=True`` takes the Vector-engine reciprocal everywhere: on Trainium2 it is
    float32 division's 1 / x bit for bit (chip day r2: every input in [1, 2), a million random bit patterns with
    subnormal inputs and results, zeros, infinities, the powers of two; tests/chip/primitives/test_prim_recip.py),
    while the table plus one Newton step is 1 to 2 ulp off, a power of two included (1 / 0.25 reads 3.9999998); the
    NKI simulator gives the correctly rounded value either way."""
    if exact:
        if seed is not None:
            raise ValueError("exact=True takes no seed")
        return cx.binary("recip_exact", x)
    magnitude = cx.binary("abs", x)
    mask = _table_domain(cx, magnitude, 2.**-40, 2.**40)
    cx.release(magnitude)
    return _refined(cx, x, mask, "recip", seed, steps)


def build(m=None, G=1, *, rows=1, width=1, seed=None, steps=1):
    return unary_kernel(m, BINDING, nki.jit, emit_recip, G, rows, width, seed, steps)


def emit_recip_or(cx, x, mask, fill, **options):
    safe = cx.select(mask, x, 1.)
    inverse = emit_recip(cx, safe, **options)
    cx.release(safe)
    result = cx.select(mask, inverse, fill)
    cx.release(inverse)
    return result


def emit_div(cx, a, b, **options):
    magnitude = cx.binary("abs", b)
    subnormal = cx.binary("lt", magnitude, 2.**-126)
    cx.release(magnitude)
    large = cx.binary("fill", b, 2.**24)
    scale = cx.select(subnormal, large, 1.)
    cx.release(large)
    cx.release(subnormal)
    denominator = cx.binary("mul", b, scale)
    numerator = cx.binary("mul", a, scale)
    cx.release(scale)
    inverse = emit_recip(cx, denominator, **options)
    cx.release(denominator)
    result = cx.binary("mul", numerator, inverse)
    cx.release(numerator)
    cx.release(inverse)
    return result


def _split(cx, value):
    """Veltkamp's split, ``value = high + low`` exactly with 12 significant bits in each half: a product of two
    halves is exact in float32."""
    scaled = cx.binary("scale", value, 4097.)
    high = cx.binary("sub", scaled, value)
    cx.issue("sub", high, scaled, high)
    cx.release(scaled)
    return high, cx.binary("sub", value, high)


def _residual(cx, numerator, quotient, denominator, halves):
    """``numerator - quotient * denominator`` with Dekker's product ``quotient * denominator = product + error``.

    ``numerator - product`` is exact (Sterbenz) and so is the result when ``quotient`` is faithful (within an ulp of
    ``numerator / denominator``): the residual is then a float32, under 2**24 units of ulp(quotient) times
    ulp(denominator). One ulp and a half off, it may round once, in its last bit."""
    high, low = _split(cx, quotient)
    other_high, other_low = halves
    product = cx.binary("mul", quotient, denominator)
    error = cx.binary("mul", high, other_high)
    cx.issue("sub", error, error, product)
    term = cx.temp(*quotient.shape)
    for left, right in ((high, other_low), (low, other_high), (low, other_low)):
        cx.issue("mul", term, left, right)
        cx.issue("add", error, error, term)
    for tile in (term, high, low):
        cx.release(tile)
    residual = cx.binary("sub", numerator, product)
    cx.issue("sub", residual, residual, error)
    cx.release(product)
    cx.release(error)
    return residual


def _rounded_quotient(cx, x, y, down, up, floor):
    """``x / y`` correctly rounded, for ``y`` in [1, 2) and ``x`` zero or in [2**-87, 2**100).

    The grid is float32's, coarsened where ``floor`` is nonzero: there the caller's result is ``quotient * down``
    and may be subnormal. ``floor`` is 1.5 times the smallest normal number of that result, scaled by ``up`` (1 /
    ``down``), and the quotient is rounded to the result's grid: multiplying by ``down`` rounds a faithful quotient
    onto it (faithful there too), ``up`` scales back exactly, and below ``floor`` the step is the subnormal one."""
    reciprocal = cx.binary("recip_exact", y)
    halves = _split(cx, y)
    quotient = cx.binary("mul", x, reciprocal)
    residual = _residual(cx, x, quotient, y, halves)
    cx.issue("mul", residual, residual, reciprocal)
    cx.issue("add", quotient, quotient, residual)
    cx.release(residual)
    cx.release(reciprocal)
    cx.issue("mul", quotient, quotient, down)
    cx.issue("mul", quotient, quotient, up)
    residual = _residual(cx, x, quotient, y, halves)
    for tile in halves:
        cx.release(tile)
    level = cx.binary("greater", floor, quotient)
    raised = cx.select(level, floor, quotient)
    power = cx.binary("mask_bits", raised, 0x7F800000)
    cx.issue("greater", level, raised, power)
    cx.release(raised)
    cx.issue("scale", level, level, .5)
    cx.issue("offset", level, level, .5)
    step = cx.binary("scale", power, 2.**-23)
    cx.release(power)
    half = cx.binary("scale", step, .5)
    cx.issue("mul", half, half, y)
    rise = cx.binary("greater", residual, half)
    cx.issue("mul", half, half, level)
    cx.issue("neg", residual, residual)
    cx.issue("greater", residual, residual, half)
    cx.release(half)
    cx.issue("mul", rise, rise, step)
    cx.issue("add", quotient, quotient, rise)
    cx.issue("mul", step, step, level)
    cx.issue("mul", residual, residual, step)
    cx.issue("sub", quotient, quotient, residual)
    for tile in (rise, step, level, residual):
        cx.release(tile)
    return quotient


def emit_div_rounded(cx, a, b, *, exact=False):
    """``a / b`` exactly as float32 division gives it: the correctly rounded quotient, bit for bit with NumPy, on
    the chip, the NKI simulator and the reference alike.

    ``emit_div`` multiplies by a reciprocal and rounds twice: an ulp from the quotient in about a quarter of cases
    with a correctly rounded reciprocal, more with the Scalar-engine table (27 / 3 reads 8.999999 on Trainium2). A
    residual correction ``q + (a - q * b) / b`` with a rounded residual is still an ulp off near rounding
    midpoints. Here every operation is a Vector-engine add, subtract, multiply, compare, bit mask or reciprocal,
    each correctly rounded; the reciprocal is taken of numbers in [1, 2) and of powers of two only:

    1. Magnitudes and signs apart. A subnormal or zero ``b`` scales both by 2**24 (the quotient is unchanged);
       ``b = y * 2**e`` with ``y`` in [1, 2), and the quotient is ``x / y`` with ``x = |a| * 2**-e``. Where that
       ``x`` is above 2**100 or below 2**-100 it is taken 2**64 times smaller or larger (exact, in the normal
       range), so every intermediate below is a normal number.
    2. ``q = x * (1 / y)``, within 1.5 ulp; one correction with Dekker's exact residual ``x - q * y`` makes it
       faithful. Rounded to the result's grid (the subnormal one when the quotient is below 2**-126; one rounding
       of a faithful value, so faithful on that grid), its residual is exact.
    3. The quotient lies past the midpoint toward ``q``'s neighbour exactly when that residual exceeds half the
       step times ``y`` (a power-of-two scaling, exact); no quotient of two float32 values is a midpoint, so the
       comparison decides, and ``q`` moves one step (half a step below a power of two, a whole subnormal step
       below 2**-126). One multiplication by 2**64, 1 or 2**-64 gives the result, overflow to infinity included.

    Every sign and every operand gives NumPy's result: zero, subnormal, infinite and NaN operands and subnormal,
    zero and overflowing quotients included; the one difference is a NaN result's sign and payload, which NumPy
    takes from the host CPU (the result is a NaN wherever NumPy's is). Measured on Trainium2 (chip day r2): the
    Vector engine keeps subnormal numbers (gradual underflow, bit for bit with NumPy) and its reciprocal is correctly
    rounded (all 2**23 inputs in [1, 2), a million random bit patterns), so the guarantee holds there as in the NKI
    simulator. ``exact`` is accepted for the callers written for the reciprocal-product form; it changes nothing.
    Cost: 98 Vector-engine instructions per division (``emit_div``: 16 Vector and 4 Scalar, 8 and 1 with
    ``exact=True``; the residual correction this replaces: 39 and 10, 23 and 4 with ``exact=True``)."""
    del exact
    negative = cx.binary("mask_bits", a, 0x80000000)
    sign = cx.binary("mask_bits", b, 0x80000000)
    cx.issue("mul", negative, negative, sign)
    cx.issue("signbit", negative, negative)
    cx.release(sign)
    numerator = cx.binary("mask_bits", a, 0x7FFFFFFF)
    denominator = cx.binary("mask_bits", b, 0x7FFFFFFF)
    pair = cx.binary("lt", denominator, 2.**-126)
    cx.issue("scale", pair, pair, 2.**24 - 1)
    cx.issue("offset", pair, pair, 1.)
    cx.issue("mul", numerator, numerator, pair)
    cx.issue("mul", denominator, denominator, pair)
    unit = cx.binary("mask_bits", denominator, 0x7F800000)
    cx.issue("ge", pair, denominator, 0.)
    cx.issue("mul", unit, unit, pair)
    cx.issue("recip_exact", unit, unit)
    y = cx.binary("mul", denominator, unit)
    cx.release(denominator)
    # |a| / 2**e rounded: the result itself where it is 0 (|b| infinite included), infinite or NaN (b = 0).
    estimate = cx.binary("mul", numerator, unit)
    special = cx.binary("le", estimate, 0.)
    cx.issue("gt", pair, unit, 2.**127)
    cx.issue("add", special, special, pair)
    up = cx.binary("lt", estimate, 2.**-100)
    floor = cx.binary("scale", up, 1.5 * 2.**-62)
    cx.issue("scale", up, up, 2.**64)
    cx.issue("offset", up, up, 1.)
    down = cx.binary("ge", estimate, 2.**100)
    cx.issue("scale", down, down, 2.**64)
    cx.issue("offset", down, down, 1.)
    cx.issue("mul", numerator, numerator, up)
    cx.issue("recip_exact", pair, down)
    cx.issue("mul", numerator, numerator, pair)
    cx.issue("mul", numerator, numerator, unit)
    cx.release(unit)
    cx.issue("recip_exact", pair, up)
    quotient = _rounded_quotient(cx, numerator, y, pair, up, floor)
    cx.release(floor)
    cx.release(y)
    cx.issue("mul", quotient, quotient, down)
    cx.issue("mul", quotient, quotient, pair)
    cx.release(up)
    cx.release(down)
    cx.issue("ge", pair, numerator, 2.**100)
    cx.release(numerator)
    cx.issue("add", special, special, pair)
    cx.issue("copy_if", quotient, estimate, special)
    cx.release(special)
    cx.release(estimate)
    cx.issue("neg", pair, quotient)
    cx.issue("copy_if", quotient, pair, negative)
    cx.release(pair)
    cx.release(negative)
    return quotient
