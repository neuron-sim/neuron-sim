"""Division, reciprocal and inverse square root on a NeuronCore, bit for bit against NumPy float32.

``prim_recip.emit_div_rounded`` runs on the core over every kind of pair of tests/primitives/test_prim_recip.py
(random bit patterns, every exponent pair, near-midpoint, subnormal and overflowing quotients, zeros, infinities
and NaNs, both signs) and over every float32 numerator in [1, 2) against one denominator; each quotient must be
float32 division's. The two hardware operations ``exact=True`` takes are measured over every input of a binade or
two: the Vector-engine reciprocal is correctly rounded; the GpSimd inverse square root is faithful (within one
ulp), not correctly rounded.
"""

import json

import numpy as np
import pytest

from tests.primitives import test_prim_recip as division
from tests.support.chip_probe import Probe, inline

pytestmark = pytest.mark.chip

ROWS = 512
LANES = 128 * ROWS


def _probe(emit, width):
    shape = (128, 1, ROWS, width)
    function, context = division.program(emit, shape)
    return Probe(inline(getattr(emit, '__name__', 'emit'), context, function, np.zeros(shape, 'f')))


def _on_core(probe, columns):
    """``columns`` (n, width) through the compiled program, ``LANES`` lanes per launch; the first output, flat."""
    count, width = columns.shape
    batches = -(-count // LANES)
    block = np.zeros((batches * LANES, width), 'f')
    block[:count] = columns
    output = probe.run(block.reshape(batches * 128, 1, ROWS, width))[0]
    return np.asarray(output).reshape(-1)[:count]


@pytest.fixture(scope='module')
def quotients():
    return _probe(division.quotient_program(), 2)


@pytest.mark.parametrize('kind', division.KINDS)
def test_div_rounded(quotients, kind):
    pairs = division.division_pairs(kind, 4 * LANES, seed=200 + division.KINDS.index(kind))
    division.assert_quotients(_on_core(quotients, pairs), pairs)


def test_div_rounded_every_numerator(quotients):
    """All 2**23 numerators in [1, 2), both signs alternating, over one random denominator."""
    numerators = (np.arange(2**23, dtype=np.uint32) | np.uint32(0x3F800000)).view('f').copy()
    numerators[1::2] *= -1
    pairs = np.stack([numerators, np.full(2**23, np.float32(1.3770943), 'f')], -1)
    division.assert_quotients(_on_core(quotients, pairs), pairs)


def _significands(*exponents):
    return np.concatenate([(np.arange(2**23, dtype=np.uint32) | np.uint32(exponent << 23)).view('f')
                           for exponent in exponents])


def test_recip_exact_is_correctly_rounded(record_property):
    """``emit_recip(exact=True)`` (the Vector-engine reciprocal) is float32 division's 1 / x: every input in
    [1, 2), a million random bit patterns (every exponent, subnormals, NaNs) and the powers of two."""
    probe = _probe(lambda cx, source: cx.binary('recip_exact', source), 1)
    rng = np.random.default_rng(41)
    powers = np.ldexp(np.float32(1), np.arange(-149, 128)).astype('f')
    values = np.concatenate([_significands(127), powers, -powers, rng.integers(0, 2**32, 2**20, dtype=np.uint64)
                             .astype(np.uint32).view('f'), np.array([0., -0., np.inf, -np.inf, np.nan], 'f')])
    got = _on_core(probe, values[:, None])
    with np.errstate(all='ignore'):
        expected = np.float32(1) / values
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(got), nan)
    wrong = np.count_nonzero(got[~nan].view(np.uint32) != expected[~nan].view(np.uint32))
    record_property('recip_exact', json.dumps(dict(inputs=int(values.size), wrong=int(wrong))))
    assert wrong == 0


def _rsqrt_rounded(x):
    """Correctly rounded float32 1 / sqrt(x) for positive normal float32 ``x``: float64 (within 2**-52 relative),
    then exact rational arithmetic where that is near a midpoint."""
    from fractions import Fraction

    root = 1 / np.sqrt(x.astype('d'))
    rounded = root.astype('f')
    up, down = np.nextafter(rounded, np.float32(np.inf)), np.nextafter(rounded, np.float32(0))
    near = np.zeros(x.shape, bool)
    for neighbour in (up, down):
        near |= abs(root - (rounded.astype('d') + neighbour) / 2) < 2.**-40 * root
    for index in np.flatnonzero(near):
        candidates = sorted({float(down[index]), float(rounded[index]), float(up[index])})
        chosen = candidates[0]
        for low, high in zip(candidates[:-1], candidates[1:], strict=True):
            middle = (Fraction(low) + Fraction(high)) / 2
            if middle * middle * Fraction(float(x[index])) < 1:          # 1 / sqrt(x) above the midpoint
                chosen = high
        rounded[index] = chosen
    return rounded


def test_rsqrt_exact_is_faithful(record_property):
    """``emit_rsqrt(exact=True)`` (the GpSimd inverse square root) is within one ulp of the correctly rounded
    1 / sqrt(x) on every input in [1, 4) and a million random positive normal ones; it is not correctly rounded
    (13% of [1, 4) on chip day r2), which the property records."""
    probe = _probe(lambda cx, source: cx.binary('rsqrt_exact', source), 1)
    rng = np.random.default_rng(43)
    random = np.ldexp(rng.uniform(1, 2, 2**20), rng.integers(-126, 128, 2**20)).astype('f')
    report = {}
    for label, values in (('[1, 4)', _significands(127, 128)), ('random normal', random)):
        got = _on_core(probe, values[:, None])
        expected = _rsqrt_rounded(values)
        distance = got.view(np.int32).astype(np.int64) - expected.view(np.int32)
        report[label] = dict(inputs=int(values.size), one_ulp=int(np.count_nonzero(distance)),
                             max_ulp=int(abs(distance).max()))
        assert abs(distance).max() <= 1, (label, report[label])
    record_property('rsqrt_exact', json.dumps(report))
