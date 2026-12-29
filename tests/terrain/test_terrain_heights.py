"""Height grids of the nine terrain kinds, the difficulty scale and argument checks."""

import numpy as np
import pytest

from neuron_sim.errors import InvalidArgumentError, UnknownNameError
from neuron_sim.terrain import terrain_heights as th

ROWS, COLS, SCALE = 31, 41, 0.1
RANDOM_KINDS = ("random_uniform", "stepping_stones", "discrete_obstacles")


def _rng(seed):
    return np.random.default_rng(seed)


def test_kinds_name_nine_functions():
    assert th.KINDS == ("flat", "random_uniform", "slope", "pyramid_slope", "stairs", "pyramid_stairs",
                        "stepping_stones", "discrete_obstacles", "wave")
    for kind in th.KINDS:
        assert callable(getattr(th, kind))


@pytest.mark.parametrize("kind", th.KINDS)
def test_every_kind_shape_dtype_finite(kind):
    heights = th.heights(kind, ROWS, COLS, SCALE, difficulty=0.7, rng=_rng(3))
    assert heights.shape == (ROWS, COLS)
    assert heights.dtype == np.float64
    assert np.all(np.isfinite(heights))


@pytest.mark.parametrize("kind", th.KINDS)
def test_every_kind_without_rng_is_deterministic(kind):
    first = getattr(th, kind)(ROWS, COLS, SCALE)
    second = getattr(th, kind)(ROWS, COLS, SCALE)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("kind", RANDOM_KINDS)
def test_seeds_reproduce_and_differ(kind):
    same = th.heights(kind, ROWS, COLS, SCALE, difficulty=0.5, rng=_rng(11))
    again = th.heights(kind, ROWS, COLS, SCALE, difficulty=0.5, rng=_rng(11))
    other = th.heights(kind, ROWS, COLS, SCALE, difficulty=0.5, rng=_rng(12))
    np.testing.assert_array_equal(same, again)
    assert not np.array_equal(same, other)


def test_flat_height():
    np.testing.assert_array_equal(th.flat(4, 5, 0.2, height=-0.3), np.full((4, 5), -0.3))


def test_stairs_step_heights_exact():
    heights = th.stairs(ROWS, COLS, SCALE, step_width=0.5, step_height=0.1, direction="x")
    expected = (np.arange(COLS) // 5) * 0.1
    np.testing.assert_allclose(heights, np.broadcast_to(expected, (ROWS, COLS)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.unique(heights), 0.1 * np.arange(COLS // 5 + 1), rtol=0, atol=1e-12)


def test_stairs_directions_and_sign():
    along_y = th.stairs(ROWS, COLS, SCALE, step_width=0.5, step_height=0.1, direction="y")
    np.testing.assert_allclose(along_y[:, 0], (np.arange(ROWS) // 5) * 0.1, rtol=0, atol=1e-12)
    assert np.all(along_y == along_y[:, :1])
    mirrored = th.stairs(ROWS, COLS, SCALE, step_width=0.5, step_height=0.1, direction="-y")
    np.testing.assert_allclose(mirrored, along_y[::-1], rtol=0, atol=1e-12)
    down = th.stairs(ROWS, COLS, SCALE, step_width=0.5, step_height=-0.1)
    np.testing.assert_allclose(down, -th.stairs(ROWS, COLS, SCALE, step_width=0.5, step_height=0.1), atol=1e-12)


def test_slope_grade():
    heights = th.slope(ROWS, COLS, SCALE, grade=0.25, direction="x")
    np.testing.assert_allclose(np.diff(heights, axis=1), 0.25 * SCALE, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.diff(heights, axis=0), 0.0, atol=1e-12)
    assert heights[0, 0] == 0.0
    along_y = th.slope(ROWS, COLS, SCALE, grade=-0.25, direction="y")
    np.testing.assert_allclose(np.diff(along_y, axis=0), -0.25 * SCALE, rtol=0, atol=1e-12)
    mirrored = th.slope(ROWS, COLS, SCALE, grade=0.25, direction="-x")
    np.testing.assert_allclose(mirrored, heights[:, ::-1], rtol=0, atol=1e-12)
    assert mirrored[0, -1] == pytest.approx(0.0, abs=1e-12)


def test_pyramid_slope_centre_platform():
    heights = th.pyramid_slope(81, 81, SCALE, grade=0.2, platform=2.0)
    top = 0.2 * (4.0 - 1.0)
    assert heights.max() == pytest.approx(top)
    np.testing.assert_allclose(heights[30:51, 30:51], top, atol=1e-12)
    assert np.all(heights[0, :] == 0) and np.all(heights[:, -1] == 0)
    assert heights[10, 40] == pytest.approx(0.2 * 1.0)
    np.testing.assert_allclose(th.pyramid_slope(81, 81, SCALE, grade=0.2, platform=2.0, inverted=True), -heights)


def test_pyramid_stairs_centre_platform_and_rings():
    heights = th.pyramid_stairs(81, 81, SCALE, step_width=0.3, step_height=0.1, platform=2.0)
    top = 0.1 * 10
    np.testing.assert_allclose(heights[30:51, 30:51], top, atol=1e-12)
    np.testing.assert_allclose(heights / 0.1, np.round(heights / 0.1), atol=1e-9)
    assert np.all(heights[0, :] == 0)
    assert heights[3, 40] == pytest.approx(0.1)
    inverted = th.pyramid_stairs(81, 81, SCALE, step_width=0.3, step_height=0.1, platform=2.0, inverted=True)
    np.testing.assert_allclose(inverted, -heights)


def test_stepping_stones_pits_and_stones():
    heights = th.stepping_stones(81, 81, 0.05, stone_size=0.5, gap=0.3, pit_depth=0.7, platform=0.6, rng=_rng(4))
    values = set(np.unique(heights).tolist())
    assert values == {-0.7, 0.0}
    assert np.mean(heights == -0.7) > 0.1
    np.testing.assert_array_equal(heights[34:47, 34:47], 0.0)


def test_stepping_stones_height_noise():
    heights = th.stepping_stones(81, 81, 0.05, stone_size=0.5, gap=0.3, height_noise=0.04, pit_depth=1.0,
                                 rng=_rng(5))
    stones = heights[heights > -1.0]
    assert np.all(np.abs(stones) <= 0.04)
    assert len(np.unique(stones)) > 2


def test_stepping_stones_pitch_below_one_sample_is_raised():
    """A stone and its gap narrower than one sample are scaled up to one sample, keeping their ratio."""
    small = th.stepping_stones(81, 81, SCALE, stone_size=SCALE / 4, gap=SCALE / 4, rng=_rng(7))
    raised = th.stepping_stones(81, 81, SCALE, stone_size=SCALE / 2, gap=SCALE / 2, rng=_rng(7))
    np.testing.assert_array_equal(small, raised)
    solid = th.stepping_stones(81, 81, SCALE, stone_size=1e-4, gap=0.0, platform=0.0)
    assert set(np.unique(solid).tolist()) <= {-1.0, 0.0}
    assert np.mean(solid == 0.0) > 0.9            # no gap: the stones cover the tile


def _stepping_stones_one_mask_per_stone(rows, cols, scale, *, stone_size, gap, height_noise, pit_depth, platform,
                                       rng):
    """The previous stepping_stones (a full-grid mask per stone, O(N^4) on a dense tile), verbatim, as the
    reference the sliced one must match bit for bit, with the same draws from ``rng``."""
    size, space, noise, depth, top = stone_size, gap, height_noise, pit_depth, platform
    x, y = th._coordinates(rows, cols, scale)
    width, length = (cols - 1) * scale, (rows - 1) * scale
    pitch = size + space
    if pitch < scale:
        factor = scale / pitch
        size *= factor
        space *= factor
        pitch = scale
    result = np.full((rows, cols), -depth, dtype=np.float64)
    row_start = 0.0
    while row_start <= length:
        in_row = (y >= row_start - th._EDGE * scale) & (y < row_start + size - th._EDGE * scale)
        start = float(rng.uniform(0.0, pitch)) - pitch
        while start <= width:
            stone = in_row & (x >= start - th._EDGE * scale) & (x < start + size - th._EDGE * scale)
            result[stone] = float(rng.uniform(-noise, noise)) if noise > 0 else 0.0
            start += pitch
        row_start += pitch
    result[th._centre_mask(x, y, rows, cols, scale, top)] = 0.0
    return result


STONE_CASES = [
    # rows, cols, scale, stone_size, gap, height_noise, pit_depth, platform
    (81, 81, 0.05, 0.5, 0.3, 0.0, 0.7, 0.6),
    (81, 81, 0.05, 0.5, 0.3, 0.04, 1.0, 1.0),          # positive noise
    (41, 57, 0.1, 0.1, 0.0, 0.03, 1.0, 0.0),           # one stone per sample, no gap
    (41, 57, 0.1, 0.025, 0.025, 0.05, 1.0, 1.0),       # pitch below one sample: rescaled
    (33, 33, 0.1, 0.02, 0.3, 0.05, 0.5, 0.0),          # stones narrower than a sample: rows that cover nothing
    (17, 3, 1 / 3, 0.4, 0.13, 0.2, 1.0, 2.0),
    (2, 2, 0.3, 1.5, 0.05, 0.1, 1.0, 0.0),
]


@pytest.mark.parametrize("case", STONE_CASES)
@pytest.mark.parametrize("seed", [0, 1, 7, 2026])
def test_stepping_stones_matches_one_mask_per_stone(case, seed):
    rows, cols, scale, size, gap, noise, depth, platform = case
    kw = dict(stone_size=size, gap=gap, height_noise=noise, pit_depth=depth, platform=platform)
    ours, theirs = _rng(seed), _rng(seed)
    got = th.stepping_stones(rows, cols, scale, rng=ours, **kw)
    expected = _stepping_stones_one_mask_per_stone(rows, cols, scale, rng=theirs, **kw)
    assert got.dtype == expected.dtype and got.tobytes() == expected.tobytes()
    assert ours.random() == theirs.random()          # the same draws were taken, in the same number


def test_stepping_stones_dense_tile_is_not_quartic():
    # One stone per sample on 256 x 256: a full-grid mask per stone took about 2.7 s here; the sliced rows take
    # about 10 ms. The bound leaves a wide margin either way.
    import time

    start = time.perf_counter()
    th.stepping_stones(256, 256, 0.1, stone_size=0.1, gap=0.0, rng=_rng(0))
    assert time.perf_counter() - start < 1.0


def test_discrete_obstacles_heights_away_from_zero():
    heights = th.discrete_obstacles(81, 81, SCALE, count=30, min_size=0.4, max_size=1.5, max_height=0.2,
                                    platform=1.0, rng=_rng(6))
    raised = np.abs(heights[heights != 0])
    assert raised.size > 0
    assert np.all((raised >= 0.1 - 1e-12) & (raised <= 0.2 + 1e-12))
    assert np.any(heights > 0) and np.any(heights < 0)
    np.testing.assert_array_equal(heights[36:45, 36:45], 0.0)
    np.testing.assert_array_equal(th.discrete_obstacles(11, 11, SCALE, count=0), 0.0)


def test_wave_bounds_and_phase():
    heights = th.wave(81, 81, SCALE, amplitude=0.3, wavelength=2.0)
    assert np.all(np.abs(heights) <= 0.3 + 1e-12)
    assert heights[0, 0] == pytest.approx(0.15)
    assert heights.max() == pytest.approx(0.3, abs=0.01)
    np.testing.assert_allclose(heights[:, 0], 0.15 * np.cos(2 * np.pi * np.arange(81) * SCALE / 2.0), atol=1e-12)


def test_random_uniform_range_and_step():
    heights = th.random_uniform(ROWS, COLS, SCALE, min_height=-0.08, max_height=0.06, step=0.02, downsample=0.5,
                                rng=_rng(7))
    assert heights.min() >= -0.08 - 1e-12 and heights.max() <= 0.06 + 1e-12
    nodes = heights[::5, ::5]
    np.testing.assert_allclose(nodes / 0.02, np.round(nodes / 0.02), atol=1e-9)
    assert len(np.unique(np.round(nodes, 9))) > 1
    constant = th.random_uniform(5, 5, SCALE, min_height=0.03, max_height=0.03, step=0.0, rng=_rng(1))
    np.testing.assert_allclose(constant, 0.03)


def test_random_uniform_raises_a_fine_downsample_to_a_quarter_scale():
    for rows, downsample in ((5, SCALE / 5), (81, 1e-4)):
        fine = th.random_uniform(rows, rows, SCALE, downsample=downsample, rng=_rng(2))
        assert fine.shape == (rows, rows)
        assert fine.min() >= -0.05 - 1e-12 and fine.max() <= 0.05 + 1e-12
        np.testing.assert_array_equal(fine, th.random_uniform(rows, rows, SCALE, downsample=SCALE / 4, rng=_rng(2)))


def test_random_uniform_default_on_a_coarse_grid():
    heights = th.random_uniform(9, 9, 1.0, rng=_rng(4))
    assert heights.shape == (9, 9)
    assert heights.min() >= -0.05 - 1e-12 and heights.max() <= 0.05 + 1e-12


def test_difficulty_params_values():
    assert th.difficulty_params("flat", 0.3) == {}
    assert th.difficulty_params("stairs", 0.5) == pytest.approx({"step_width": 0.31, "step_height": 0.14})
    assert th.difficulty_params("random_uniform", 1.0) == pytest.approx({"min_height": -0.1, "max_height": 0.1})
    assert th.difficulty_params("stepping_stones", 0.0) == pytest.approx({"stone_size": 1.5, "gap": 0.05})


@pytest.mark.parametrize("kind, key, sign", [
    ("random_uniform", "max_height", 1), ("slope", "grade", 1), ("pyramid_slope", "grade", 1),
    ("stairs", "step_height", 1), ("pyramid_stairs", "step_height", 1), ("stepping_stones", "stone_size", -1),
    ("stepping_stones", "gap", 1), ("discrete_obstacles", "max_height", 1), ("wave", "amplitude", 1),
])
def test_difficulty_params_monotone(kind, key, sign):
    values = [th.difficulty_params(kind, d)[key] for d in np.linspace(0.0, 1.0, 6)]
    assert all(sign * (b - a) > 0 for a, b in zip(values, values[1:], strict=False))


def test_heights_merges_difficulty_and_params():
    by_difficulty = th.heights("slope", ROWS, COLS, SCALE, difficulty=0.5)
    np.testing.assert_array_equal(by_difficulty, th.slope(ROWS, COLS, SCALE, grade=0.2))
    overridden = th.heights("slope", ROWS, COLS, SCALE, difficulty=0.5, grade=0.05, direction="y")
    np.testing.assert_array_equal(overridden, th.slope(ROWS, COLS, SCALE, grade=0.05, direction="y"))
    np.testing.assert_array_equal(th.heights("wave", ROWS, COLS, SCALE), th.wave(ROWS, COLS, SCALE))


@pytest.mark.parametrize("call", [
    lambda: th.flat(1, 5, SCALE),
    lambda: th.flat(5, 1, SCALE),
    lambda: th.flat(5.0, 5, SCALE),
    lambda: th.flat(5, 5, 0.0),
    lambda: th.flat(5, 5, -0.1),
    lambda: th.flat(5, 5, float("nan")),
    lambda: th.flat(5, 5, SCALE, height=float("inf")),
    lambda: th.flat(5, 5, SCALE, rng=7),
    lambda: th.slope(5, 5, SCALE, direction="z"),
    lambda: th.stairs(5, 5, SCALE, step_width=0.0),
    lambda: th.pyramid_slope(5, 5, SCALE, platform=-1.0),
    lambda: th.random_uniform(5, 5, SCALE, min_height=0.1, max_height=-0.1),
    lambda: th.random_uniform(5, 5, SCALE, downsample=0.0),
    lambda: th.stepping_stones(5, 5, SCALE, stone_size=0.0),
    lambda: th.stepping_stones(5, 5, SCALE, pit_depth=-1.0),
    lambda: th.discrete_obstacles(5, 5, SCALE, min_size=2.0, max_size=1.0),
    lambda: th.discrete_obstacles(5, 5, SCALE, count=-1),
    lambda: th.wave(5, 5, SCALE, wavelength=0.0),
    lambda: th.difficulty_params("stairs", 1.5),
    lambda: th.difficulty_params("stairs", -0.1),
    lambda: th.heights("stairs", 5, 5, SCALE, grade=0.1),
])
def test_bad_arguments_raise(call):
    with pytest.raises(InvalidArgumentError):
        call()


def test_unknown_parameter_names_what_the_kind_takes():
    with pytest.raises(InvalidArgumentError, match="step_width"):
        th.heights("stairs", 5, 5, SCALE, bogus=1.0)


@pytest.mark.parametrize("call", [
    lambda: th.heights("lava", 5, 5, SCALE),
    lambda: th.difficulty_params("stair", 0.5),
])
def test_unknown_kind_raises(call):
    with pytest.raises(UnknownNameError, match="terrain kind") as caught:
        call()
    assert isinstance(caught.value, KeyError)
