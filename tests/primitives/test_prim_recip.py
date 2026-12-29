"""Inline reciprocal and guarded division in the NKI simulator and as a trn2 compiled program.

The last part freezes runtime denominators and replays the production inline reciprocal.
"""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import compiled

BACKENDS = ('nki', 'compiled')


def program(emit, shape):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv

    cx = conv.Context(shape[1])
    source = cx.temp(*shape[2:])
    result = emit(cx, source)
    results = result if isinstance(result, tuple) else (result,)
    assert cx.live == 4 * shape[1] * sum(np.prod(tile.shape) for tile in (source, *results))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in results)
    cx.instructions["DMA"] += 1 + len(results)

    @nki.jit
    def kernel(data):
        slots = [nl.ndarray(size, dtype=nl.float32, buffer=nl.sbuf) for size in shapes]
        nisa.dma_copy(dst=slots[0], src=data)
        conv.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel, cx


def run(emit, data, folder=None):
    import nki

    from neuron_sim.primitives import prim_recip, prim_rsqrt
    from neuron_sim.primitives.prim_recip import emit_recip

    if emit in (emit_recip, prim_rsqrt.emit_rsqrt):
        module = prim_recip if emit is emit_recip else prim_rsqrt
        kernel = module.build(G=data.shape[1], rows=data.shape[2], width=data.shape[3]).function
    else:
        kernel, _ = program(emit, data.shape)
    if folder is None:
        outputs = nki.simulate(kernel)(data)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, data, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    return outputs if isinstance(outputs, tuple) else (outputs,)


def samples():
    data = np.geomspace(1e-30, 1e30, 128 * 2 * 6).astype('f')
    limits = np.finfo('f')
    data[1::3] *= -1
    data[12:26] = [0., -0., -4., np.inf, -np.inf, np.nan, limits.max, -limits.max, limits.smallest_subnormal,
                   -limits.smallest_subnormal, .75 * limits.tiny, -.75 * limits.tiny, limits.tiny, -limits.tiny]
    data[26] = -np.nan
    for index, exponent in enumerate((-64, -42, -40, 40, 42, 64)):
        edge = np.float32(2.**exponent)
        start = 27 + 3 * index
        data[start:start + 3] = [np.nextafter(edge, np.float32(0)), edge, np.nextafter(edge, np.float32(np.inf))]
    return data.reshape(128, 2, 3, 2)


def check_values(got, expected, maxulp=4):
    for classify in (np.isnan, np.isposinf, np.isneginf, np.isfinite):
        np.testing.assert_array_equal(classify(got), classify(expected))
    np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(got[finite], expected[finite], maxulp=maxulp)
    return np.max(abs(got[finite].view('i').astype('int64') - expected[finite].view('i').astype('int64')))


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_recip(compiled, tmp_path):
    from neuron_sim.primitives.prim_recip import emit_recip

    data = samples()
    got, = run(emit_recip, data, tmp_path if compiled else None)
    with np.errstate(all="ignore"):
        check_values(got, np.reciprocal(data))


def perturbed(op, direction, ulps=400):
    def seed(cx, data):
        result = cx.binary(op, data)
        factor = cx.binary("fill", data, 1. + direction * ulps * (2.**-23 if direction > 0 else 2.**-24))
        cx.issue("mul", result, result, factor)
        cx.release(factor)
        return result
    return seed


@pytest.mark.simulator
@pytest.mark.parametrize("direction", [-1, 1])
def test_recip_newton(direction):
    from neuron_sim.primitives.prim_recip import emit_recip

    data = np.ones((128, 1, 2, 3), 'f')
    seed = perturbed("recip_lut", direction)
    raw, refined = run(lambda cx, src: (emit_recip(cx, src, seed=seed, steps=0),
                                        emit_recip(cx, src, seed=seed)), data)
    np.testing.assert_array_equal(raw.view('i') - data.view('i'), direction * 400)
    check_values(refined, data, 1)


def guarded(cx, src):
    from neuron_sim.primitives.prim_recip import emit_recip_or

    numerator, denominator, fill = (src.cols(index) for index in range(3))
    mask = cx.binary("lt", numerator, 0.)
    selected = emit_recip_or(cx, denominator, mask, fill)
    return mask, selected


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_guarded(compiled, tmp_path):
    data = np.resize(np.array([1, np.nan, 27, -2, 4, 17, 3, 0, -8, -1, -2, 32], 'f'), (128, 2, 2, 3))
    with np.errstate(all="raise"):
        mask, selected = run(guarded, data, tmp_path if compiled else None)
    expected = data[..., :1] < 0
    np.testing.assert_array_equal(mask, expected)
    with np.errstate(all="ignore"):
        check_values(selected, np.where(expected, 1 / data[..., 1:2], data[..., 2:]))


def divide(cx, src):
    from neuron_sim.primitives.prim_recip import emit_div

    return emit_div(cx, src.cols(0), src.cols(1))


@pytest.mark.compiled
def test_div(tmp_path):
    data = np.random.default_rng(5).uniform(.25, 8, (128, 2, 3, 2)).astype('f')
    smallest = np.finfo('f').smallest_subnormal
    data[0, 0] = [[smallest, -smallest], [0., smallest], [1., -0.]]
    with np.errstate(all="ignore"):
        got, = run(divide, data, tmp_path)
        check_values(got, data[..., :1] / data[..., 1:])


@pytest.mark.simulator
def test_unknown():
    from neuron_sim.runtime import conv

    cx = conv.Context(1)
    dst = cx.temp(1, 1)
    with pytest.raises(ValueError, match="unknown tile operation"):
        cx.issue("typo", dst, dst, dst)
    with pytest.raises(ValueError, match="unknown tile operation"):
        conv.execute_ops([np.empty((128, 1, 1, 1))], [("typo", dst.ref(), dst.ref(), dst.ref())])


@pytest.mark.simulator
def test_comparison_direction():
    def compare(cx, src):
        return cx.binary("lt", src, 2.), cx.binary("ge", src, 2.)

    data = np.resize(np.array([2., 1., -3., 4., np.nan], 'f'), (128, 2, 3, 2))
    lower, upper = run(compare, data)
    np.testing.assert_array_equal(lower, data < 2.)
    np.testing.assert_array_equal(upper, data >= 2.)


def freeze(path, nenv, seed):
    if nenv < 1:
        raise ValueError('expected at least one environment')
    rows = np.arange(nenv)
    rng = np.random.default_rng(seed)
    mantissas = rng.uniform(1, 1.9, nenv).astype(np.float32)
    denominator = np.ldexp(mantissas, (rows * 37) % 73 - 36)
    denominator[1::2] *= -1
    np.savez(path, denominator=denominator, expected=np.reciprocal(denominator))


def replay(path, backend, record):
    from neuron_sim.primitives.prim_recip import emit_recip
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        denominator = packet['denominator']
        assert denominator.ndim == 1 and denominator.dtype == np.float32
        nenv = len(denominator)
        group = (nenv + 127) // 128
        port = denominator[np.arange(128 * group) % nenv].reshape(128, group, 1, 1)
        if backend == 'nki':
            with _testing.simulator_only():
                output, = run(emit_recip, port)
        elif backend == 'compiled':
            with TemporaryDirectory() as artifacts:
                output, = run(emit_recip, port, artifacts)
        else:
            raise ValueError(backend)
        assert output.shape == port.shape and output.dtype == np.float32
        actual = output.reshape(-1)[:nenv]
        expected = packet['expected']
        assert expected.shape == actual.shape and expected.dtype == np.float32
        try:
            max_ulp = check_values(actual, expected)
        except AssertionError as error:
            raise AssertionError(f'{backend} reciprocal mismatch: {error}') from error
    np.savez(record, backend=backend, actual=actual, max_ulp=max_ulp)


def run_replay(packet, backend, record):
    command = 'import runpy, sys; runpy.run_path(sys.argv[1])["replay"](*sys.argv[2:])'
    return subprocess.run([sys.executable, '-c', command, __file__, str(packet), backend, str(record)],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    packet = tmp_path / 'input.npz'
    freeze(packet, nenv, seed=80)
    with np.load(packet, allow_pickle=False) as archive:
        denominator, expected = archive['denominator'], archive['expected']
        assert denominator.shape == (nenv,)
        assert np.all((2.**-40 <= abs(denominator)) & (abs(denominator) < 2.**40))
        if nenv > 1:
            assert np.all(denominator[:-1] != denominator[1:])
            assert abs(denominator).max() / abs(denominator).min() > 1e6
    for backend in BACKENDS:
        record = tmp_path / f'{backend}.npz'
        result = run_replay(packet, backend, record)
        assert result.returncode == 0, result.stdout + result.stderr
        with np.load(record, allow_pickle=False) as saved:
            assert saved['backend'].item() == backend
            assert saved['max_ulp'].item() == check_values(saved['actual'], expected)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['fixed', 'swap'])
def test_changed_denominator(tmp_path, fault, backend):
    packet = tmp_path / 'input.npz'
    freeze(packet, 7, seed=80)
    with np.load(packet, allow_pickle=False) as archive:
        fields = dict(archive)
    denominator = fields['denominator']
    if fault == 'fixed':
        denominator[:] = denominator[0]
    else:
        denominator[[0, 2]] = denominator[[2, 0]]
    np.savez(packet, **fields)
    result = run_replay(packet, backend, tmp_path / f'{backend}.npz')
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'AssertionError: {backend} reciprocal mismatch:' in result.stderr, result.stderr


# -- correctly rounded division ------------------------------------------------------------------------------------

# Pairs whose quotient lies a few 2**-24 ulp from a rounding midpoint, as (numerator, denominator) bit patterns (the
# sensor clock's tick-time divisions): one residual correction is not enough for the first, the reciprocal product
# rounds the wrong way for most.
HARD = ((0x38fd0929, 0x4370753b), (0x3f641076, 0x3ffe21b5), (0x3f25dc0c, 0x40613783), (0x3ef631a3, 0x40e3a245),
        (0x3f325d6f, 0x4163b665), (0x3ee1082d, 0x41d90923), (0x3f132bb8, 0x424a2e19), (0x3f27520e, 0x42bec1b1),
        (0x3f3a1153, 0x43463899), (0x3ee22226, 0x43a7a3f3), (0x3f18ed69, 0x3fae2a0b), (0x3ed8bd81, 0x401df405),
        (0x3ec2d4cf, 0x409b8c9d))


def _signed(rng, values):
    return (values * rng.choice(np.array([-1, 1], 'f'), values.shape)).astype('f')


def _special_pairs():
    """Every pair of zeros, infinities, NaN, the extreme normal and subnormal numbers and a few ordinary values,
    both signs: (numerator, denominator) rows."""
    limits = np.finfo('f')
    values = np.array([0., np.inf, np.nan, limits.max, limits.tiny, limits.smallest_subnormal, .75 * limits.tiny,
                       2.**-127, 2.**127, 1.5 * 2.**127, 1., 3., 27., .1, 2.**100, 2.**-100, 2.**64, 2.**-64], 'f')
    values = np.concatenate([values, -values])
    return np.stack(np.meshgrid(values, values, indexing='ij'), -1).reshape(-1, 2)


def division_pairs(kind, count, seed):
    """``count`` (numerator, denominator) float32 rows of one kind, both signs:

    - ``random``: uniform random bit patterns (every exponent, subnormals, infinities and NaNs);
    - ``exponents``: random significands at every pair of exponents from -149 to 127;
    - ``midpoint``: quotients a few 2**-24 ulp from a midpoint between two float32 values (numerator = the midpoint
      times the denominator, rounded), led by :data:`HARD`;
    - ``subnormal``: the same around midpoints of the subnormal grid and around 2**-126, the smallest normal;
    - ``overflow``: the same just below the largest float32 and its overflow to infinity;
    - ``special``: every pair of the values of :func:`_special_pairs`, then exact quotients (product numerators).
    """
    rng = np.random.default_rng(seed)
    if kind == 'random':
        pairs = rng.integers(0, 2**32, (count, 2), dtype=np.uint64).astype(np.uint32).view('f')
    elif kind == 'exponents':
        exponents = rng.integers(-149, 128, (count, 2))
        pairs = _signed(rng, np.ldexp(rng.uniform(1, 2, (count, 2)), exponents).astype('f'))
    elif kind == 'special':
        special = _special_pairs()
        product = np.ldexp(rng.integers(1, 2**12, count).astype('d'), rng.integers(-150, 120, count))
        denominator = np.ldexp(rng.integers(1, 2**12, count).astype('d'), rng.integers(-20, 20, count))
        with np.errstate(over='ignore'):
            exact = np.stack([product * denominator, denominator], -1).astype('f')
        pairs = np.concatenate([special, _signed(rng, exact)])[:count]
    else:
        exponents = {'midpoint': 0, 'subnormal': rng.integers(-60, 60, count), 'overflow': rng.integers(-60, 0, count)}
        denominator = np.ldexp(rng.uniform(1, 2, count), exponents[kind])
        if kind == 'midpoint':
            quotient = rng.uniform(.5, 2, count).astype('f')
            midpoint = quotient.astype('d') + np.spacing(quotient).astype('d') / 2
        else:
            if kind == 'subnormal':
                steps = rng.integers(0, 2**23, count).astype('d') + .5
                midpoint = np.where(rng.random(count) < .5, steps, 2**23 + steps) * 2.**-149
            else:
                steps = 2**24 - rng.integers(1, 2**12, count).astype('d') + .5
                midpoint = steps * 2.**104 * rng.choice([1., 2.], count)
        denominator = denominator.astype('f')
        with np.errstate(over='ignore'):
            numerator = (midpoint * denominator.astype('d')).astype('f')
        pairs = _signed(rng, np.stack([numerator, denominator], -1))
        if kind == 'midpoint':
            pairs[:len(HARD)] = np.array(HARD, np.uint32).view('f')
    return np.ascontiguousarray(pairs[:count], 'f')


def assert_quotients(got, pairs):
    """``got`` is float32 division's quotient bit for bit (any NaN where NumPy's is a NaN)."""
    with np.errstate(all='ignore'):
        expected = pairs[:, 0] / pairs[:, 1]
    got = np.asarray(got, 'f').reshape(expected.shape)
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(got), nan)
    wrong = np.flatnonzero(got[~nan].view(np.uint32) != expected[~nan].view(np.uint32))
    assert not wrong.size, [(pairs[~nan][i].view(np.uint32).tolist(), got[~nan][i], expected[~nan][i])
                            for i in wrong[:8]]


def quotient_program(exact=False):
    def emit(cx, source):
        from neuron_sim.primitives.prim_recip import emit_div_rounded

        return emit_div_rounded(cx, source.cols(0), source.cols(1), exact=exact)
    return emit


def emulate(ops, shapes, inputs, rsqrt=None):
    """The tile operations ``ops`` in NumPy float32, each rounded to nearest even with gradual underflow (the
    IEEE operations the Vector engine performs; ``recip_exact`` correctly rounded, ``rsqrt_exact`` the function
    ``rsqrt``). ``inputs`` maps slots to arrays; returns every slot, each (lanes, G, rows, width)."""
    lanes = len(next(iter(inputs.values())))
    slots = [np.zeros((lanes, *shape[1:]), 'f') for shape in shapes]
    for slot, value in inputs.items():
        slots[slot][...] = value
    compare = {'lt': np.less, 'le': np.less_equal, 'ge': np.greater_equal, 'gt': np.greater}
    arithmetic = {'mul': np.multiply, 'add': np.add, 'sub': np.subtract}

    def view(ref):
        index, first, end, col, stop = ref
        return slots[index][:, :, first:end, col:stop]

    with np.errstate(all='ignore'):
        for op, dest, left, right in ops:
            dst, lhs = view(dest), view(left)
            if op in arithmetic:
                dst[...] = arithmetic[op](lhs, view(right))
            elif op in compare:
                dst[...] = compare[op](lhs, np.float32(right))
            elif op == 'greater':
                dst[...] = lhs > view(right)
            elif op == 'scale':
                dst[...] = lhs * np.float32(right)
            elif op == 'offset':
                dst[...] = lhs + np.float32(right)
            elif op == 'recip_exact':
                dst[...] = np.float32(1) / lhs
            elif op == 'rsqrt_exact' and rsqrt is not None:
                dst[...] = rsqrt(lhs)
            elif op == 'mask_bits':
                dst.view(np.uint32)[...] = lhs.view(np.uint32) & np.uint32(right)
            elif op == 'neg':
                dst.view(np.uint32)[...] = lhs.view(np.uint32) ^ np.uint32(0x80000000)
            elif op == 'signbit':
                dst[...] = lhs.view(np.int32) < 0
            elif op == 'fill':
                dst[...] = np.float32(right)
            elif op == 'copy':
                dst[...] = lhs
            elif op == 'copy_if':
                dst[...] = np.where(view(right).view(np.uint32) != 0, lhs, dst)
            else:
                raise ValueError(f'no emulation of {op}')
    return slots


def emulated_division(pairs, exact=False):
    from neuron_sim.runtime import conv

    cx = conv.Context(1)
    source = cx.temp(1, 2)
    result = quotient_program(exact)(cx, source)
    got = np.empty(len(pairs), 'f')
    for start in range(0, len(pairs), 2**16):          # cache-sized blocks: a tenth of the time of one block
        chunk = pairs[start:start + 2**16]
        slots = emulate(cx.ops, cx.shapes, {source.slot: chunk.reshape(-1, 1, 1, 2)})
        got[start:start + len(chunk)] = slots[result.slot].reshape(-1)
    return got, cx


KINDS = ('random', 'exponents', 'midpoint', 'subnormal', 'overflow', 'special')


@pytest.mark.simulator
@pytest.mark.parametrize('exact', [False, True])
@pytest.mark.parametrize('kind', KINDS)
def test_div_rounded(kind, exact):
    """``emit_div_rounded`` gives float32 division's quotient bit for bit; the reciprocal product misses some
    (the check tells the two apart)."""
    from neuron_sim.primitives.prim_recip import emit_div

    pairs = division_pairs(kind, 128 * 2 * 8, seed=KINDS.index(kind))
    data = pairs.reshape(128, 2, 8, 2)
    got, product = run(lambda cx, src: (quotient_program(exact)(cx, src),
                                        emit_div(cx, src.cols(0), src.cols(1), exact=True)), data)
    assert_quotients(got, pairs)
    with np.errstate(all='ignore'):
        expected = (pairs[:, 0] / pairs[:, 1])
    apart = ~np.isnan(expected) & (product.reshape(-1).view(np.uint32) != expected.view(np.uint32))
    assert apart.sum() >= (1 if kind == 'special' else 8), apart.sum()


@pytest.mark.simulator
def test_div_rounded_emulation_is_the_kernel():
    """The NumPy emulation of the division's tile operations gives the NKI simulator's bits (and so float32
    division's) on every kind of pair: what :func:`test_div_rounded_proof` proves is the kernel's program."""
    pairs = np.concatenate([division_pairs(kind, 128 * 8, seed=10 + index) for index, kind in enumerate(KINDS)])
    data = pairs.reshape(128, 1, -1, 2)
    simulated, = run(quotient_program(), data)
    emulated, cx = emulated_division(pairs)
    np.testing.assert_array_equal(emulated.view(np.uint32), simulated.reshape(-1).view(np.uint32))
    assert cx.instructions['Vector'] == 98 and cx.instructions['Scalar'] == cx.instructions['GpSimd'] == 0


@pytest.mark.simulator
def test_div_rounded_proof():
    """Float32 division's quotient bit for bit over 18 million pairs in emulation: all 2**23 significands of [1, 2),
    random signs, over 1.0000001 and over a random denominator, and 200,000 pairs of each kind of
    :func:`division_pairs`. Longer runs of the same emulation on chip day r2 (2.2 billion pairs of these kinds, half
    of them with the reciprocal of ``y`` moved one ulp at random, the error a faithful reciprocal may have) found
    no mismatch."""
    significands = (np.arange(2**23, dtype=np.uint32) | np.uint32(0x3F800000)).view('f')
    rng = np.random.default_rng(2026)
    for denominator in (np.float32(1.0000001), np.float32(-rng.uniform(1, 2))):
        pairs = np.stack([_signed(rng, significands), np.full(2**23, denominator, 'f')], -1)
        assert_quotients(emulated_division(pairs)[0], pairs)
    for index, kind in enumerate(KINDS):
        pairs = division_pairs(kind, 200_000, seed=100 + index)
        assert_quotients(emulated_division(pairs)[0], pairs)
