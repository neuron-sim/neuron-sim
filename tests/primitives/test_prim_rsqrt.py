"""Inline reciprocal square root and three-component normalization, simulated and as a compiled program.
"""

import numpy as np
import pytest

from tests.primitives.test_prim_recip import check_values, divide, guarded, perturbed, program, run, samples


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_rsqrt(compiled, tmp_path):
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    data = samples()
    got, = run(emit_rsqrt, data, tmp_path if compiled else None)
    with np.errstate(all="ignore"):
        check_values(got, 1 / np.sqrt(data))


@pytest.mark.simulator
@pytest.mark.parametrize("direction", [-1, 1])
def test_rsqrt_newton(direction):
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    data = np.ones((128, 1, 2, 3), 'f')
    seed = perturbed("rsqrt_lut", direction)
    raw, refined = run(lambda cx, src: (emit_rsqrt(cx, src, seed=seed, steps=0),
                                        emit_rsqrt(cx, src, seed=seed, steps=1)), data)
    np.testing.assert_array_equal(raw.view('i') - data.view('i'), direction * 400)
    check_values(refined, data, 1)


@pytest.mark.simulator
def test_rsqrt_second_step():
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    data = np.ones((128, 1, 1, 1), 'f')
    seed = perturbed("rsqrt_lut", 1, 40000)
    once, twice = run(lambda cx, src: (emit_rsqrt(cx, src, seed=seed, steps=1),
                                       emit_rsqrt(cx, src, seed=seed)), data)
    assert np.all(data.view('i') - once.view('i') > 100)
    check_values(twice, data, 1)


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_normalize(compiled, tmp_path):
    from neuron_sim.primitives.prim_rsqrt import emit_normalize3

    data = np.random.default_rng(951).normal(size=(128, 2, 5, 3)).astype('f')
    data[0, 0] = [[0, 0, 0], [0, 1e-18, 0], [0, 0, 1e-15], [-1e30, 0, 2e30], [3, np.nan, 4]]
    data[0, 1, 0] = [0., np.nextafter(np.float32(1e-15), np.float32(0)), 0.]
    with np.errstate(all="ignore"):
        unit, length = run(emit_normalize3, data, tmp_path if compiled else None)
        expected = np.sqrt(np.sum(data * data, axis=-1, keepdims=True))
        tiny = expected < 1e-15
        check_values(length, expected)
        check_values(unit, np.where(tiny, np.array([1, 0, 0], 'f'), data / np.where(tiny, 1., expected)))


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_independence(nenv):
    from neuron_sim.primitives.prim_recip import emit_recip
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt

    rng = np.random.default_rng(991)
    real = rng.uniform(.1, 20, size=(nenv, 3, 2)).astype('f')

    def padded():
        packed = rng.uniform(-10, 10, (256, 3, 2)).astype('f')
        packed[:nenv] = real
        return packed.reshape(128, 2, 3, 2)

    def both(cx, src):
        return emit_rsqrt(cx, src), emit_recip(cx, src)

    for left, right, ref in zip(run(both, padded()), run(both, padded()), (1 / np.sqrt(real), 1 / real), strict=True):
        selected = left.reshape(256, 3, 2)[:nenv]
        np.testing.assert_array_equal(selected, right.reshape(256, 3, 2)[:nenv])
        check_values(selected, ref)


@pytest.mark.simulator
@pytest.mark.parametrize("group", [1, 4])
def test_accounting(group):
    from neuron_sim.primitives.prim_recip import emit_recip
    from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
    from neuron_sim.runtime import conv

    for emit, vector, scalar, gpsimd, dma, peak in ((emit_recip, 9, 3, 0, 2, 60), (emit_rsqrt, 12, 3, 1, 2, 60),
                                                    (guarded, 14, 3, 0, 3, 36), (divide, 16, 4, 0, 2, 36),
                                                    (emit_normalize3, 33, 3, 1, 3, 40)):
        _, cx = program(emit, (128, group, 1, 3))
        assert cx.instructions == dict(Tensor=0, Vector=vector, Scalar=scalar, GpSimd=gpsimd, DMA=dma)
        assert cx.peak == group * peak <= conv.CAPACITY
    cx = conv.Context(group)
    src = cx.temp(1, conv.CAPACITY // (8 * group))
    with pytest.raises(conv.CapacityError):
        emit_rsqrt(cx, src)


def rsqrt_rounded(x):
    """NumPy's float32 ``1 / sqrt(x)``, correctly rounded: the float32 nearest the exact value for a positive finite
    ``x`` (float64, then exact rational arithmetic where that is near a midpoint); +-inf for +-0, 0 for inf, NaN
    for a negative input or NaN."""
    from fractions import Fraction

    shape, x = np.shape(x), np.asarray(x, 'f').reshape(-1)
    with np.errstate(all='ignore'):
        result = (np.float32(1) / np.sqrt(x)).astype('f')
    positive = np.flatnonzero((x > 0) & np.isfinite(x))
    values = x[positive]
    root = 1 / np.sqrt(values.astype('d'))
    rounded = root.astype('f')
    up, down = np.nextafter(rounded, np.float32(np.inf)), np.nextafter(rounded, np.float32(0))
    near = np.zeros(values.shape, bool)
    for neighbour in (up, down):
        near |= abs(root - (rounded.astype('d') + neighbour) / 2) < 2.**-40 * root
    for index in np.flatnonzero(near):
        candidates = sorted({float(down[index]), float(rounded[index]), float(up[index])})
        chosen = candidates[0]
        for low, high in zip(candidates[:-1], candidates[1:], strict=True):
            middle = (Fraction(low) + Fraction(high)) / 2
            if middle * middle * Fraction(float(values[index])) < 1:          # 1 / sqrt(x) above the midpoint
                chosen = high
        rounded[index] = chosen
    result[positive] = rounded
    return result.reshape(shape)


RSQRT_KINDS = ('random', 'binade', 'midpoint', 'subnormal', 'special')
# The inputs of [1, 4) whose 1 / sqrt(x) lies nearest a midpoint between two float32 values (every input checked).
RSQRT_HARD = (0x403A18E3, 0x4009F038, 0x407FFFFE, 0x3FBA2A39, 0x3FED3230, 0x3FD2208F, 0x3F8A5C86, 0x3FDAE942)


def rsqrt_inputs(kind, count, seed):
    """``count`` float32 inputs of one kind:

    - ``random``: uniform random bit patterns (every exponent, both signs, subnormals, infinities and NaNs);
    - ``binade``: uniform in [1, 4), where every input's significand and exponent parity occurs;
    - ``midpoint``: inputs of [1, 4) whose 1 / sqrt(x) lies within 2**-12 ulp of a midpoint, led by
      :data:`RSQRT_HARD`, each at a random even power of two;
    - ``subnormal``: positive subnormal inputs and the normal ones just above;
    - ``special``: zeros, infinities, NaN, negative inputs, the extremes, powers of two and perfect squares.
    """
    rng = np.random.default_rng(seed)
    if kind == 'random':
        values = rng.integers(0, 2**32, count, dtype=np.uint64).astype(np.uint32).view('f')
    elif kind == 'binade':
        values = rng.uniform(1, 4, count).astype('f')
    elif kind == 'midpoint':
        found = [np.array(RSQRT_HARD, np.uint32).view('f')]
        while sum(map(len, found)) < count:
            values = rng.uniform(1, 4, 2**22).astype('f')
            root = 1 / np.sqrt(values.astype('d'))
            step = np.where(root < 1, 2.**-24, 2.**-23)
            distance = abs(root / step - np.floor(root / step) - .5)
            found.append(values[distance < 2.**-12])
        values = np.concatenate(found)[:count]
        values = np.ldexp(values, 2 * rng.integers(-62, 63, count)).astype('f')
        values[:len(RSQRT_HARD)] = np.array(RSQRT_HARD, np.uint32).view('f')
    elif kind == 'subnormal':
        values = rng.integers(1, 2**24, count, dtype=np.uint32).view('f')
    else:
        limits = np.finfo('f')
        special = np.array([0., -0., np.inf, -np.inf, np.nan, -1., -limits.smallest_subnormal, -limits.max,
                            limits.max, limits.tiny, limits.smallest_subnormal, 2.**-127, 1., 4., 2., 25., 100.,
                            .25, 3.], 'f')
        powers = np.ldexp(np.float32(1), np.arange(-149, 128)).astype('f')
        squares = (rng.integers(1, 2**12, count).astype('d') ** 2 * 4.**rng.integers(-40, 40, count)).astype('f')
        values = np.concatenate([special, powers, squares])
    return np.ascontiguousarray(values[:count], 'f')


def assert_rsqrt(got, values):
    """``got`` is the correctly rounded ``1 / sqrt(values)`` bit for bit (a NaN where NumPy's is a NaN)."""
    expected = rsqrt_rounded(values)
    got = np.asarray(got, 'f').reshape(expected.shape)
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(got), nan)
    wrong = np.flatnonzero(got[~nan].view(np.uint32) != expected[~nan].view(np.uint32))
    assert not wrong.size, [(hex(values[~nan][i].view(np.uint32)), got[~nan][i], expected[~nan][i])
                            for i in wrong[:8]]


def rsqrt_program(cx, source):
    from neuron_sim.primitives.prim_rsqrt import emit_rsqrt_rounded

    return emit_rsqrt_rounded(cx, source)


def emulated_rsqrt(values, rsqrt):
    """``emit_rsqrt_rounded`` in the emulation of test_prim_recip, with ``rsqrt`` as the device's rsqrt."""
    from neuron_sim.runtime import conv
    from tests.primitives.test_prim_recip import emulate

    cx = conv.Context(1)
    source = cx.temp(1, 1)
    result = rsqrt_program(cx, source)
    got = np.empty(values.size, 'f')
    for start in range(0, values.size, 2**16):
        chunk = values.reshape(-1)[start:start + 2**16]
        slots = emulate(cx.ops, cx.shapes, {source.slot: chunk.reshape(-1, 1, 1, 1)}, rsqrt=rsqrt)
        got[start:start + chunk.size] = slots[result.slot].reshape(-1)
    return got, cx


def _float32_rsqrt(values):
    with np.errstate(all='ignore'):
        return (np.float32(1) / np.sqrt(values)).astype('f')


@pytest.mark.simulator
@pytest.mark.parametrize('kind', RSQRT_KINDS)
def test_rsqrt_rounded(kind):
    """``emit_rsqrt_rounded`` gives the correctly rounded 1 / sqrt(x); the simulator's own rsqrt (float32
    ``1 / sqrt(x)``, rounded twice) misses some, so the check tells the two apart."""
    values = rsqrt_inputs(kind, 128 * 8, seed=RSQRT_KINDS.index(kind))
    got, plain = run(lambda cx, src: (rsqrt_program(cx, src), cx.binary('rsqrt_exact', src)),
                     values.reshape(128, 1, 8, 1))
    assert_rsqrt(got, values)
    expected = rsqrt_rounded(values)
    apart = ~np.isnan(expected) & (plain.reshape(-1).view(np.uint32) != expected.view(np.uint32))
    assert apart.sum() >= (0 if kind == 'special' else 8), apart.sum()


@pytest.mark.simulator
def test_rsqrt_rounded_emulation_is_the_kernel():
    """The emulation of the tile operations, with the simulator's rsqrt, gives the NKI simulator's bits on every kind
    of input: what :func:`test_rsqrt_rounded_proof` proves is the kernel's program."""
    values = np.concatenate([rsqrt_inputs(kind, 128 * 8, seed=10 + index) for index, kind in enumerate(RSQRT_KINDS)])
    values = np.concatenate([values, np.zeros(-len(values) % 128, 'f')])
    simulated, = run(rsqrt_program, values.reshape(128, 1, -1, 1))
    emulated, cx = emulated_rsqrt(values, _float32_rsqrt)
    np.testing.assert_array_equal(emulated.view(np.uint32), simulated.reshape(-1).view(np.uint32))
    assert (cx.instructions['Vector'], cx.instructions['GpSimd'], cx.instructions['Scalar']) == (122, 2, 0)


@pytest.mark.simulator
def test_rsqrt_rounded_proof():
    """The correctly rounded 1 / sqrt(x) for every input of [1, 4) (every significand at both exponent parities,
    so every positive normal input up to a power of four) in emulation, with the device's rsqrt correctly rounded,
    one ulp above and one ulp below (any rsqrt within an ulp of correctly rounded, as the chip's is), and for
    100,000 inputs of each kind of :func:`rsqrt_inputs` with the simulator's rsqrt."""
    values = (np.arange(2**24, dtype=np.uint32) + np.uint32(0x3F800000)).view('f')
    expected = rsqrt_rounded(values).view(np.uint32)
    for towards in (None, np.inf, 0.):
        def device(x, towards=towards):
            rounded = (1 / np.sqrt(x.astype('d'))).astype('f')       # within 2**-29 ulp of correctly rounded
            return rounded if towards is None else np.nextafter(rounded, np.float32(towards))
        got = emulated_rsqrt(values, device)[0]
        np.testing.assert_array_equal(got.view(np.uint32), expected)
    for index, kind in enumerate(RSQRT_KINDS):
        values = rsqrt_inputs(kind, 100_000, seed=100 + index)
        assert_rsqrt(emulated_rsqrt(values, _float32_rsqrt)[0], values)
