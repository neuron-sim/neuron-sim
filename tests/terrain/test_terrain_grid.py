"""Terrain objects: generate, grid, from_heights, height_at and read-only storage."""

import dataclasses

import numpy as np
import pytest

from neuron_sim.errors import InvalidArgumentError, ShapeError, UnknownNameError
from neuron_sim.terrain import terrain_grid as tg
from neuron_sim.terrain import terrain_heights as th


def _bumpy(rows=21, cols=31, scale=0.1, seed=0):
    return tg.from_heights(np.random.default_rng(seed).uniform(-0.2, 0.3, size=(rows, cols)), scale)


def test_generate_sizes_and_coordinates():
    terrain = tg.generate("flat", size=(6.0, 4.0), horizontal_scale=0.1)
    assert terrain.shape == (41, 61)
    assert terrain.size == pytest.approx((6.0, 4.0))
    assert terrain.xs.shape == (61,) and terrain.ys.shape == (41,)
    assert terrain.xs[0] == pytest.approx(-3.0) and terrain.xs[-1] == pytest.approx(3.0)
    assert terrain.ys[0] == pytest.approx(-2.0) and terrain.ys[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(np.diff(terrain.xs), 0.1)
    assert terrain.kinds == (("flat",),)
    assert terrain.difficulties == ((0.0,),)
    np.testing.assert_allclose(terrain.origins, [[[0.0, 0.0, 0.0]]])


def test_generate_rounds_size_to_samples():
    terrain = tg.generate("flat", size=(1.04, 0.96), horizontal_scale=0.2)
    assert terrain.shape == (6, 6)
    assert terrain.size == pytest.approx((1.0, 1.0))


def test_generate_kind_difficulty_and_params():
    stairs = tg.generate("stairs", size=(4.0, 3.0), horizontal_scale=0.05, difficulty=0.5)
    assert stairs.kinds == (("stairs",),) and stairs.difficulties == ((0.5,),)
    np.testing.assert_array_equal(stairs.heights, th.heights("stairs", 61, 81, 0.05, difficulty=0.5))
    gentle = tg.generate("slope", size=(4.0, 4.0), difficulty=1.0, grade=0.1)
    np.testing.assert_allclose(np.diff(gentle.heights, axis=1), 0.1 * 0.1, atol=1e-12)
    centre = tg.generate("slope", size=(4.0, 4.0), grade=0.1)
    assert centre.origins[0, 0, 2] == pytest.approx(0.2)


def test_generate_seeds():
    first = tg.generate("random_uniform", size=(3.0, 3.0), seed=5)
    again = tg.generate("random_uniform", size=(3.0, 3.0), seed=5)
    other = tg.generate("random_uniform", size=(3.0, 3.0), seed=6)
    np.testing.assert_array_equal(first.heights, again.heights)
    assert not np.array_equal(first.heights, other.heights)
    np.testing.assert_array_equal(first.heights, th.random_uniform(31, 31, 0.1, rng=np.random.default_rng(5)))
    assert tg.generate("random_uniform", size=(3.0, 3.0), seed=None).shape == (31, 31)


@pytest.mark.parametrize("call, error", [
    (lambda: tg.generate("lava"), UnknownNameError),
    (lambda: tg.generate("flat", size=(0.0, 1.0)), InvalidArgumentError),
    (lambda: tg.generate("flat", size=(1.0,)), InvalidArgumentError),
    (lambda: tg.generate("flat", size=(0.01, 1.0)), InvalidArgumentError),
    (lambda: tg.generate("flat", horizontal_scale=-0.1), InvalidArgumentError),
    (lambda: tg.generate("flat", seed=-1), InvalidArgumentError),
    (lambda: tg.generate("flat", seed=1.5), InvalidArgumentError),
    (lambda: tg.generate("stairs", difficulty=2.0), InvalidArgumentError),
    (lambda: tg.generate("stairs", grade=0.1), InvalidArgumentError),
])
def test_generate_errors(call, error):
    with pytest.raises(error):
        call()


def test_grid_layout_and_tiles():
    kinds = ("flat", "slope", "stairs")
    terrain = tg.grid(kinds, levels=3, tile_size=(2.0, 3.0), horizontal_scale=0.1, seed=4)
    assert terrain.shape == (3 * 30 + 1, 3 * 20 + 1)
    assert terrain.kinds == (kinds, kinds, kinds)
    assert terrain.difficulties == ((0.0,) * 3, (0.5,) * 3, (1.0,) * 3)
    assert terrain.origins.shape == (3, 3, 3)
    children = np.random.SeedSequence(4).spawn(9)
    for r, difficulty in enumerate((0.0, 0.5, 1.0)):
        for c, kind in enumerate(kinds):
            rng = np.random.default_rng(children[r * 3 + c])
            tile = th.heights(kind, 30, 20, 0.1, difficulty=difficulty, rng=rng)
            np.testing.assert_array_equal(terrain.heights[r * 30:(r + 1) * 30, c * 20:(c + 1) * 20], tile)
    np.testing.assert_array_equal(terrain.heights[-1], terrain.heights[-2])
    np.testing.assert_array_equal(terrain.heights[:, -1], terrain.heights[:, -2])


def test_grid_origins_inside_their_tiles():
    terrain = tg.grid(("pyramid_slope", "stairs"), levels=4, tile_size=(4.0, 2.0), horizontal_scale=0.1, border=1.0)
    size_x, size_y = terrain.size
    for r in range(4):
        for c in range(2):
            x, y, z = terrain.origins[r, c]
            left = -size_x / 2 + 1.0 + c * 4.0
            bottom = -size_y / 2 + 1.0 + r * 2.0
            assert left < x < left + 4.0
            assert bottom < y < bottom + 2.0
            assert z == pytest.approx(terrain.height_at(x, y))
    assert terrain.origins[3, 0, 2] > terrain.origins[0, 0, 2]


def test_grid_border_is_flat():
    terrain = tg.grid(("pyramid_slope",), levels=1, tile_size=(2.0, 2.0), horizontal_scale=0.1, border=0.5,
                      difficulty_range=(1.0, 1.0))
    assert terrain.shape == (2 * 5 + 20 + 1, 2 * 5 + 20 + 1)
    heights = terrain.heights
    for edge in (heights[:5], heights[-6:], heights[:, :5], heights[:, -6:]):
        np.testing.assert_array_equal(edge, 0.0)
    assert heights.max() > 0


def test_grid_difficulty_range_and_single_level():
    terrain = tg.grid(("wave",), levels=3, tile_size=(2.0, 2.0), difficulty_range=(0.2, 0.6))
    np.testing.assert_allclose([row[0] for row in terrain.difficulties], (0.2, 0.4, 0.6))
    single = tg.grid("wave", levels=1, tile_size=(2.0, 2.0), difficulty_range=(0.3, 0.9))
    assert single.kinds == (("wave",),) and single.difficulties == ((0.3,),)


@pytest.mark.parametrize("levels, bounds", [(4, (0.2, 1.0)), (14, (0.9, 0.0)), (2, (0.0, 1.0)), (7, (1.0, 0.0))])
def test_grid_difficulty_range_ends_are_the_given_values(levels, bounds):
    # low + (high - low) * r / (levels - 1) rounds to 1.0000000000000002 for (0.2, 1.0) over 4 levels and to
    # -1.1e-16 for (0.9, 0.0) over 14, which the kind refused as outside [0, 1]: the ends are the given values.
    terrain = tg.grid("slope", levels=levels, tile_size=(1.0, 1.0), difficulty_range=bounds)
    assert terrain.difficulties[0] == (bounds[0],)
    assert terrain.difficulties[-1] == (bounds[1],)
    assert all(0.0 <= row[0] <= 1.0 for row in terrain.difficulties)


def test_grid_default_kinds():
    terrain = tg.grid(levels=2, tile_size=(1.0, 1.0), horizontal_scale=0.1)
    assert terrain.kinds == (th.KINDS, th.KINDS)
    assert terrain.shape == (2 * 10 + 1, 9 * 10 + 1)


def test_grid_random_uniform_on_a_coarse_grid():
    terrain = tg.grid(("random_uniform",), levels=2, horizontal_scale=1.0)
    assert terrain.shape == (2 * 8 + 1, 8 + 1)
    assert np.all(np.isfinite(terrain.heights))
    assert np.all(np.abs(terrain.heights) <= 0.1 + 1e-12)


def test_grid_default_kinds_on_a_coarse_grid():
    """Every default kind is valid at a coarse scale over the whole difficulty range (stepping_stones at
    difficulty 1 has a pitch of 0.9 m, below one sample, and is scaled up to it)."""
    terrain = tg.grid(horizontal_scale=1.0)
    assert terrain.shape == (5 * 8 + 1, 9 * 8 + 1)
    assert np.all(np.isfinite(terrain.heights))


def test_grid_seeds():
    one = tg.grid(("random_uniform", "discrete_obstacles"), levels=2, tile_size=(2.0, 2.0), seed=1)
    again = tg.grid(("random_uniform", "discrete_obstacles"), levels=2, tile_size=(2.0, 2.0), seed=1)
    other = tg.grid(("random_uniform", "discrete_obstacles"), levels=2, tile_size=(2.0, 2.0), seed=2)
    np.testing.assert_array_equal(one.heights, again.heights)
    assert not np.array_equal(one.heights, other.heights)


@pytest.mark.parametrize("call, error", [
    (lambda: tg.grid(()), InvalidArgumentError),
    (lambda: tg.grid(("flat", "lava")), UnknownNameError),
    (lambda: tg.grid(levels=0), InvalidArgumentError),
    (lambda: tg.grid(levels=True), InvalidArgumentError),
    (lambda: tg.grid(difficulty_range=(0.0, 2.0)), InvalidArgumentError),
    (lambda: tg.grid(difficulty_range=0.5), InvalidArgumentError),
    (lambda: tg.grid(tile_size=(0.1, 0.1), horizontal_scale=0.1), InvalidArgumentError),
    (lambda: tg.grid(border=-1.0), InvalidArgumentError),
])
def test_grid_errors(call, error):
    with pytest.raises(error):
        call()


def test_height_at_exact_at_samples():
    terrain = _bumpy()
    x, y = np.meshgrid(terrain.xs, terrain.ys)
    np.testing.assert_allclose(terrain.height_at(x, y), terrain.heights, rtol=0, atol=1e-12)


def test_height_at_is_bilinear_and_clamped():
    terrain = _bumpy()
    h, xs, ys = terrain.heights, terrain.xs, terrain.ys
    middle = terrain.height_at((xs[4] + xs[5]) / 2, (ys[7] + ys[8]) / 2)
    assert middle == pytest.approx(h[7:9, 4:6].mean())
    quarter = terrain.height_at(xs[4] + 0.025, ys[7])
    assert quarter == pytest.approx(0.75 * h[7, 4] + 0.25 * h[7, 5])
    assert terrain.height_at(xs[0] - 5.0, ys[0] - 5.0) == pytest.approx(h[0, 0])
    assert terrain.height_at(xs[-1] + 1.0, ys[3]) == pytest.approx(h[3, -1])
    assert isinstance(terrain.height_at(0.0, 0.0), float)
    assert terrain.height_at(np.zeros(3), 0.0).shape == (3,)
    assert terrain.height_at(np.zeros((2, 1)), np.zeros(4)).shape == (2, 4)


def test_height_at_linear_on_a_slope():
    terrain = tg.generate("slope", size=(4.0, 2.0), horizontal_scale=0.1, grade=0.3)
    x = np.array([-1.93, -0.41, 0.0, 0.777, 1.99])
    np.testing.assert_allclose(terrain.height_at(x, 0.13), 0.3 * (x + 2.0), atol=1e-12)


def test_height_at_rejects_non_finite():
    with pytest.raises(InvalidArgumentError):
        _bumpy().height_at(float("nan"), 0.0)


def test_from_heights_copies_and_describes_one_tile():
    source = np.arange(12.0).reshape(3, 4)
    terrain = tg.from_heights(source, 0.5)
    source[0, 0] = 100.0
    assert terrain.heights[0, 0] == 0.0
    assert terrain.heights.dtype == np.float64
    assert terrain.kinds == (("custom",),) and terrain.difficulties == ((0.0,),)
    assert terrain.size == pytest.approx((1.5, 1.0))
    np.testing.assert_allclose(terrain.origins[0, 0], (0.0, 0.0, terrain.height_at(0.0, 0.0)))
    assert terrain.origins[0, 0, 2] == pytest.approx(5.5)


@pytest.mark.parametrize("heights, scale, error", [
    (np.zeros(5), 0.1, ShapeError),
    (np.zeros((1, 5)), 0.1, ShapeError),
    (np.zeros((2, 2, 2)), 0.1, ShapeError),
    (np.array([[0.0, np.nan], [0.0, 0.0]]), 0.1, InvalidArgumentError),
    (np.zeros((3, 3)), 0.0, InvalidArgumentError),
    (np.zeros((3, 3)), float("inf"), InvalidArgumentError),
    ([["a", "b"], ["c", "d"]], 0.1, InvalidArgumentError),
])
def test_from_heights_validation(heights, scale, error):
    with pytest.raises(error):
        tg.from_heights(heights, scale)


def test_terrain_is_read_only():
    terrain = _bumpy()
    assert not terrain.heights.flags.writeable
    assert not terrain.origins.flags.writeable
    with pytest.raises(ValueError):
        terrain.heights[0, 0] = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        terrain.horizontal_scale = 0.2


def test_terrain_layout_checks():
    with pytest.raises(ShapeError):
        tg.Terrain(np.zeros((3, 3)), 0.1, (("flat", "slope"),), ((0.0,),), np.zeros((1, 2, 3)))
    with pytest.raises(ShapeError):
        tg.Terrain(np.zeros((3, 3)), 0.1, (("flat",),), ((0.0,),), np.zeros((1, 1, 2)))
    with pytest.raises(ShapeError):
        tg.Terrain(np.zeros((3, 3)), 0.1, ("flat",), ((0.0,),), np.zeros((1, 1, 3)))
    terrain = tg.Terrain([[0, 1], [2, 3]], 1, [["custom"]], [[0]], [[[0, 0, 1.5]]])
    assert terrain.kinds == (("custom",),) and terrain.difficulties == ((0.0,),)
    assert terrain.horizontal_scale == 1.0 and terrain.origins.dtype == np.float64


def test_terrain_repr_is_short():
    text = repr(tg.grid(("flat", "wave"), levels=2, tile_size=(1.0, 1.0)))
    assert text == "Terrain(shape=(21, 21), horizontal_scale=0.1, tiles=(2, 2))"


def test_terrain_to_mjcf_has_an_hfield():
    text = tg.generate("wave", size=(2.0, 2.0)).to_mjcf(name="ground")
    assert '<hfield name="ground" nrow="21" ncol="21"' in text
    assert 'type="hfield"' in text
