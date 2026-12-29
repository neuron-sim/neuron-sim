"""Shadow maps of any ``shadow_size`` on the device: depth maps in bands of rows, map lookups on fetched texels.

One shadow map of the default ``shadow_size`` (256 x 256 float32 texels, 262,144 bytes) is larger than one SBUF
partition (212,984 bytes), so the kernels that keep whole maps per partition do not fit it. On the simulator and
trainium the maps are computed and read in pieces instead:

depth maps  shadow_depth_pass in its band form (``build(..., rows=n)``): one partition renders ``n`` rows of one
            light's map from one chunk of the scene triangles, so every (environment, light, band, chunk) is a
            partition of the launches. ``rows`` fills the launch's 128 partitions up to what one partition holds;
            the chunks of triangles (only when the triangles of a scene do not fit one partition with one row)
            are joined by their nearest depth, the order-independent minimum the kernel takes over the faces.
lookups     the map lookup kernels (shadow_filter, shadow_receiver, soft_shadow, cascade_shadow, point_shadow,
            spotlight_shading, projector_light) in their taps form (``build(..., taps=True)``, see
            ``render/lighting/shadow_filter/kernel.py``) on tiles of 64 pixels per partition
            (``tiles.PIXELS``): a launch writes the address of every texel each pixel reads (``tap_index``); the
            texels at those addresses are fetched from the maps by index into the next launch's ``taps`` input,
            only the texels the tile touches; launches repeat until the addresses repeat (two for a lookup whose
            addresses are fixed by the projection, three for soft_shadow, whose filter width depends on the
            blockers found). The outputs are those of the last launch, which read every texel at the address
            it asked for: the map form's result.

Kernels launch through ``route`` (a local plan's, as in ``step_shadow.build``) or, without one, on the device the
render selections were attached on (``statics.device``) as standalone launches (``executor.using``). On
``'reference'`` nothing here runs: the callers use the NumPy references.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import statics, tiles

# launches of one lookup before the addresses must have repeated (soft_shadow needs three)
_ROUNDS = 6
_PARTITIONS = 128


@contextmanager
def launches(model, route=None, *, device=None):
    """The route of the map kernels: ``route`` when given; else, on ``device`` (default: the device the selections
    were attached on, ``statics.device``), standalone launches there (the identity route inside
    ``executor.using``); None on ``'reference'``."""
    if route is not None:
        yield route
        return
    device = statics.device(model) if device is None else device
    if device == 'reference':
        yield None
        return
    from neuron_sim.runtime import executor

    with executor.using(device):
        yield _identity


def _identity(kernel):
    return kernel


class _Batch(SimpleNamespace):
    """The fields of one kernel call (``conv.Kernel.simulate`` reads ``nenv``, ``dtype`` and the port fields)."""

    def replace(self, **fields):
        return _Batch(**{**vars(self), **fields})


class _Rows:
    """``source[rows[index]]`` for a batch's partition indices: a partition field read without copying the
    source once per partition."""

    def __init__(self, source, rows):
        self.source, self.rows = source, rows

    def __getitem__(self, index):
        return self.source[self.rows[index]]


# ---- depth maps ---------------------------------------------------------------------------------------------------

# the triangles of a scene go to the band kernel in chunks of a quarter of them, so that a band takes only the
# chunks of the triangles that can cover it (``depth_maps``), at most four times the partitions of the whole set
_SPLIT = 4


def _band_kernel(model, ntri, size, pairs):
    """``(kernel, chunk)``: the band form of shadow_depth_pass for maps of ``size`` texels a side and ``pairs``
    (environment, light) pairs, and the triangles per chunk. Cached on the model.

    The chunk is a quarter of the triangles (:data:`_SPLIT`; fewer when one row of the map with them overflows a
    partition): :func:`depth_maps` gives a band only the chunks of the triangles that can cover it. Rows per band and
    partition groups ``G`` are chosen for the fewest instructions over all launches (a launch issues one band's
    instructions for ``128 * G`` partitions), within the bytes of a partition: per further row, its texels'
    depth and hit and its center.
    """
    def make():
        from neuron_sim.render.lighting.shadow_depth_pass import kernel as depth_pass
        from neuron_sim.runtime import conv

        chunk, first = max(1, -(-ntri // _SPLIT)), None
        while first is None:
            try:
                first = depth_pass.build(chunk, 1, size, size, rows=1)
            except conv.CapacityError:
                if chunk == 1:
                    raise conv.CapacityError(f'shadow_depth_pass: one row of a {size}-texel map does not fit one '
                                             'partition') from None
                chunk = -(-chunk // 2)
        units = pairs * -(-max(1, ntri) // chunk)
        row = 8 * size + 4
        best = None
        for group in (1, 2, 4, 8):
            room = conv.CAPACITY // group - first.sbuf_estimate
            if room < 0:
                break
            rows = max(1, min(size, 1 + room // row, -(-units * size // (_PARTITIONS * group))))
            rows = -(-size // -(-size // rows))
            cost = rows * -(-units * -(-size // rows) // (_PARTITIONS * group))
            if best is None or cost < best[0]:
                best = cost, group, rows
        _, group, rows = best
        while True:
            if (group, rows) == (1, 1):
                return first, chunk
            try:
                return depth_pass.build(chunk, 1, size, size, group, rows=rows), chunk
            except conv.CapacityError:
                group, rows = (group // 2, rows) if group > 1 else (1, -(-rows // 2) if rows > 2 else 1)

    return model.cache((__name__, 'band', ntri, size, pairs), make)


def depth_maps(model, tri, view, projection, near, far, size, route):
    """Depth maps (E,L,size,size) of the triangles ``tri`` (E,T,3,3) by shadow_depth_pass's band form, launched
    through ``route``; clear texels hold 1, as the reference's.

    A partition renders one band of one light's map from one chunk of triangles; a band takes only the triangles
    that can cover a texel of it (:func:`_covers`), in chunks, and its map is the nearest depth over its chunks, 1
    where it has none: the kernel's map of all the triangles, bit for bit, since a texel's depth is the minimum
    over the triangles that cover it, in any order and grouping. (2026-12-29 chip profile: a step with 1024-texel
    maps spent 61 ms of 112 in the depth pass, whose Vector instructions run every triangle over every texel of
    every band; about 3 of the profile scene's 14 triangles can cover a band.)"""
    from neuron_sim.render.lighting.shadow_depth_pass.kernel import centers

    nenv, nlight = view.shape[:2]
    ntri = tri.shape[1]
    kernel, chunk = _band_kernel(model, ntri, size, nenv * nlight)
    rows = kernel.band[0]
    bands = -(-size // rows)
    lines = centers(size, size)[1]
    rows_y = lines[np.minimum(np.arange(bands)[:, None] * rows + np.arange(rows), size - 1)]
    cover = _covers(tri, view, projection, near, rows_y[:, 0], rows_y[:, -1], size)
    # partitions: (environment, light, band) with its covering triangles in chunks; padding is not valid
    pairs, faces = np.nonzero(cover.reshape(-1, ntri))
    counts = np.bincount(pairs, minlength=nenv * nlight * bands)
    parts = -(-counts // chunk)
    count = int(parts.sum())
    depth = np.ones((nenv * nlight * bands, rows * size), np.float32)
    if count:
        unit = np.repeat(np.arange(len(parts)), parts)
        first = np.cumsum(parts) - parts
        slot = np.zeros((count, chunk), np.int64)
        valid = np.zeros((count, chunk), bool)
        order = np.arange(len(faces)) - (np.cumsum(counts) - counts)[pairs]
        piece = first[pairs] + order // chunk
        slot[piece, order % chunk] = faces
        valid[piece, order % chunk] = True
        env, light, band = np.unravel_index(unit, (nenv, nlight, bands))
        world = np.where(valid[..., None, None], tri[env[:, None], slot], 0).astype(np.float32)
        pair = env * nlight + light
        matrices = (np.asarray(value, np.float32).reshape(nenv * nlight, 1, 4, 4) for value in (view, projection))
        planes = (np.asarray(value, np.float32).reshape(nenv * nlight, 1) for value in (near, far))
        batch = _Batch(nenv=count, dtype=np.float32, tri_vert=world, valid=valid,
                       light_view=_Rows(next(matrices), pair), light_projection=_Rows(next(matrices), pair),
                       near=_Rows(next(planes), pair), far=_Rows(next(planes), pair),
                       light_valid=np.ones((count, 1), bool), band_y=rows_y[band],
                       depth=np.empty((count, rows * size), np.float32), hit=np.empty((count, 0), bool))
        result = route(kernel).simulate(batch).depth.reshape(count, rows * size)
        # the chunks of a band are consecutive partitions: its first, then the nearest with each further one
        for level in range(int(parts.max())):
            held = np.flatnonzero(parts > level)
            joined = result[first[held] + level]
            depth[held] = joined if level == 0 else np.minimum(depth[held], joined)
    return depth.reshape(nenv, nlight, bands * rows, size)[:, :, :size]


def _covers(tri, view, projection, near, top, bottom, size):
    """(E,L,B,T): whether triangle T can cover a texel of band B of light L's map, whose texel centres run from
    ``top`` to ``bottom`` (B,) in y. False only where shadow_depth_pass's float32 coverage test fails on every
    texel of the band.

    What the kernel covers. With the corners' clip-space (x, y, w) ``c_k``, edges ``e_k = c_(k+1) x c_(k+2)``
    oriented by the sign of ``det = c_0 . e_0``, a texel ``p = (px, py, 1)`` takes ``e_k . p = b_k |det| / h_w``,
    ``b_k`` the barycentrics of the point X of the triangle's plane that projects to p and ``h_w`` its w. All three
    are at least 0 only where X is in the triangle and in front (``h_w > 0``); the interpolated near distance
    ``sum e_k . p (d_k - near)`` is ``|det| (d_X - near) / h_w``, at least 0 only where X is at least ``near``
    deep. So the kernel covers the projection of the triangle clipped to depth ``>= near``: a convex polygon.

    float32. An edge function is off by at most ``1e-6 * M_i * M_j`` at a texel (``M`` a corner's largest
    clip-coordinate magnitude ``|P| |V| |corner|``; the products, the corners' rounding and the sum over |px|,
    |py| <= 1); each edge is moved out by ``1e-4 * M_i * M_j``. The near distance is off by far less than the
    clipping slack ``max(near / 2, 1e-4 * span)``. The orientation is right when ``|det|`` is above 1e-4 of the
    product of the corners' lengths (its error is below 1e-6 of it).

    The polygon is the triangle's three moved edges and, when the clipping cuts it, the line of the triangle at
    the clipping depth; its y span is that of the pairwise intersections of the lines that satisfy all of them,
    widened by two texels; one whose x span, so widened, misses the map's texel centres covers nothing, as does one
    entirely behind the clipping depth. A triangle is taken in every band when an input is not finite, the
    determinant is at most its bound, the clipping line's points are not clearly in front (w), or the polygon is
    unbounded or has no corner. The result is also limited by :func:`_ahead`, the bound for triangles wholly in
    front of the light: each is a superset of the bands the kernel covers, so both are.
    """
    tri, view, projection, near = (np.asarray(value, np.float64) for value in (tri, view, projection, near))
    corners = np.concatenate((tri, np.ones((*tri.shape[:-1], 1))), -1)
    local = np.einsum('elij,etkj->eltki', view, corners)
    clip = np.einsum('elij,eltkj->eltki', projection, local)[..., [0, 1, 3]]
    magnitude = np.einsum('elij,eltkj->eltki', np.abs(projection),
                          np.einsum('elij,etkj->eltki', np.abs(view), np.abs(corners)))[..., [0, 1, 3]].max(-1)
    with np.errstate(all='ignore'):
        nxt, far = [1, 2, 0], [2, 0, 1]
        edges = np.cross(clip[..., nxt, :], clip[..., far, :])
        det = np.einsum('...i,...i', clip[..., 0, :], edges[..., 0, :])
        edges = edges * np.sign(det)[..., None, None]
        oriented = np.abs(det) > 1e-4 * np.linalg.norm(clip, axis=-1).prod(-1)
        lines = edges.copy()
        lines[..., 2] += 1e-4 * magnitude[..., nxt] * magnitude[..., far]
        # clipping to depth near - slack
        depth = -local[..., 2]
        lower = near[:, :, None, None]
        slack = np.maximum(lower / 2, 1e-4 * (np.abs(depth - lower).max(-1, keepdims=True) + np.abs(lower)))
        ahead = depth - (lower - slack)
        front = ahead >= 0
        cross = front != front[..., nxt]
        t = ahead / (ahead - ahead[..., nxt])
        points = local + t[..., None] * (local[..., nxt, :] - local)
        cut = np.einsum('elij,eltkj->eltki', projection, points)[..., [0, 1, 3]]
        cuts = cross.sum(-1) == 2
        ends = np.where(cross[..., None], cut, np.nan)
        first = np.where(cross[..., 0, None], ends[..., 0, :],
                         np.where(cross[..., 1, None], ends[..., 1, :], ends[..., 2, :]))
        last = np.where(cross[..., 2, None], ends[..., 2, :],
                        np.where(cross[..., 1, None], ends[..., 1, :], ends[..., 0, :]))
        clear = ~cuts | ((first[..., 2] > 1e-6 * np.abs(first).max(-1)) & (last[..., 2] > 1e-6 * np.abs(last).max(-1)))
        a, b = first[..., :2] / first[..., 2:], last[..., :2] / last[..., 2:]
        cutline = np.stack((a[..., 1] - b[..., 1], b[..., 0] - a[..., 0], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]),
                           -1)
        inner = np.where(front[..., None], clip, 0).sum(-2) / np.maximum(front.sum(-1), 1)[..., None]
        inner = inner[..., :2] / inner[..., 2:]
        side = np.sign(np.einsum('...i,...i', cutline[..., :2], inner) + cutline[..., 2])
        cutline = np.where(cuts[..., None], cutline * side[..., None], [0., 0., 1.])
        lines = np.concatenate((lines, cutline[..., None, :]), -2)          # (E,L,T,4,3)
        # pairwise intersections that satisfy every line
        i, j = np.triu_indices(4, 1)
        li, lj = lines[..., i, :], lines[..., j, :]
        solve = li[..., 0] * lj[..., 1] - li[..., 1] * lj[..., 0]
        px = (li[..., 1] * lj[..., 2] - li[..., 2] * lj[..., 1]) / solve
        py = (li[..., 2] * lj[..., 0] - li[..., 0] * lj[..., 2]) / solve
        value = (lines[..., None, :, 0] * px[..., None] + lines[..., None, :, 1] * py[..., None]
                 + lines[..., None, :, 2])
        scale = np.abs(lines).sum(-1)[..., None, :] * (1 + np.abs(px) + np.abs(py))[..., None]
        feasible = (np.isfinite(px) & np.isfinite(py) & (solve != 0)
                    & (value >= -1e-9 * scale).all(-1))
        low = np.where(feasible, py, np.inf).min(-1) - 4. / size
        high = np.where(feasible, py, -np.inf).max(-1) + 4. / size
        edge = (size - 1) / size + 4. / size      # the outermost texel centres' x, and two texels
        beside = (np.where(feasible, px, -np.inf).max(-1) < -edge) | (np.where(feasible, px, np.inf).min(-1) > edge)
        # bounded: the lines' normals leave no half-turn empty
        normal = lines[..., :2]
        present = np.abs(normal).sum(-1) > 0
        angle = np.sort(np.where(present, np.arctan2(normal[..., 1], normal[..., 0]), np.inf), -1)
        count = present.sum(-1)
        wrapped = np.where(np.arange(4) == (count - 1)[..., None], angle[..., :1] + 2 * np.pi,
                           np.concatenate((angle[..., 1:], angle[..., :1]), -1))
        gaps = np.where(np.arange(4) < count[..., None], wrapped - angle, 0)
        bounded = (count >= 3) & (gaps.max(-1) < np.pi - 1e-9)
        sure = (oriented & clear & ((bounded & feasible.any(-1)) | ~front.any(-1))
                & np.isfinite(clip).all((-2, -1)) & np.isfinite(magnitude).all(-1) & np.isfinite(local).all((-2, -1))
                & np.isfinite(near)[:, :, None])
        empty = ~front.any(-1) | beside
    inside = (high[:, :, None] >= np.asarray(bottom)[:, None]) & (low[:, :, None] <= np.asarray(top)[:, None])
    return _ahead(tri, view, projection, top, bottom, size) & (~sure[:, :, None] | (inside & ~empty[:, :, None]))


def _ahead(tri, view, projection, top, bottom, size):
    """(E,L,B,T): as :func:`_covers`, from the y span of a triangle with every corner in front of the light, whose
    margins are tighter than the clipped span's (the profile scene's sun and spot light at 1024 texels: 3.64
    triangles a band with both, 3.73 with the clipped span alone, 5% more Vector instructions in the depth pass).

    The kernel covers a texel where the three edge functions of the triangle's clip-space (x, y, w) corners are
    all at least 0. For a triangle with its corners in front of the light (w > 0) the exact set is the triangle in
    normalized coordinates (x/w, y/w), so within its y span. float32 moves the corners (each clip coordinate by
    at most 4 ulps of the sum of its products' magnitudes) and errs an edge function by at most
    ``3e-6 * w_i * w_j * (1 + |n_i|)(1 + |n_j|)`` against ``w_i * w_j * L * d`` at distance ``d`` from an edge of
    length ``L``; the span is widened by ten times both bounds and two texels. The kernel orients the edges by the
    sign of the corners' determinant, which float32 gets right when it is above 1e-4 of the product of the corners'
    lengths (its error is below 1e-6 of it). A triangle with a corner not clearly in front (w at most 1e-3 of its
    x and y), a corner beyond 1e3, a determinant at most that bound or a non-finite input is taken in every band.
    """
    tri, view, projection = (np.asarray(value, np.float64) for value in (tri, view, projection))
    corners = np.concatenate((tri, np.ones((*tri.shape[:-1], 1))), -1)
    local = np.einsum('elij,etkj->eltki', view, corners)
    clip = np.einsum('elij,eltkj->eltki', projection, local)
    magnitude = np.einsum('elij,eltkj->eltki', np.abs(projection),
                          np.einsum('elij,etkj->eltki', np.abs(view), np.abs(corners)))
    x, y, w = clip[..., 0], clip[..., 1], clip[..., 3]
    with np.errstate(all='ignore'):
        front = (w > 1e-3 * np.maximum(np.abs(x), np.abs(y))) & (w > 0)
        safe = np.where(front, w, 1.)
        nx, ny = x / safe, y / safe
        reach = np.maximum(np.abs(nx), np.abs(ny))
        moved = 4 * np.finfo(np.float32).eps * magnitude[..., [0, 1, 3]].max(-1) / safe * (1 + reach)
        lengths = np.hypot(nx - np.roll(nx, 1, -1), ny - np.roll(ny, 1, -1))
        edge = 3e-6 * (1 + reach.max(-1)) ** 2 / lengths.min(-1)
        margin = 10 * (moved.max(-1) + edge) + 4. / size
        homogeneous = clip[..., [0, 1, 3]]
        det = np.linalg.det(homogeneous)
        oriented = np.abs(det) > 1e-4 * np.linalg.norm(homogeneous, axis=-1).prod(-1)
        sure = (front.all(-1) & (reach.max(-1) <= 1e3) & oriented & np.isfinite(margin)
                & np.isfinite(clip).all((-2, -1)) & np.isfinite(magnitude).all((-2, -1)))
        low, high = ny.min(-1) - margin, ny.max(-1) + margin
    inside = (high[:, :, None] >= np.asarray(bottom)[:, None]) & (low[:, :, None] <= np.asarray(top)[:, None])
    return ~sure[:, :, None] | inside


# ---- map lookups --------------------------------------------------------------------------------------------------

def lookup(model, name, route, valid, *args, env=(), maps='depth', camera=False, ports=None, **kwargs):
    """``name``'s kernel in its taps form for the pixels of ``valid`` (E, *P), on tiles of ``tiles.PIXELS`` pixels.

    The arguments are the reference's. ``env`` names the per-environment ones (positions or keywords), repeated for
    every tile of the environment; ``maps`` names the maps (position or keyword; per environment, never copied per
    tile: its texels reach the kernel only through ``taps``); arrays with the pixel axes of ``valid`` are cut
    into tiles; the rest is passed as it is. With ``camera`` (cascade_shadow, whose arguments have an environment and
    a camera axis; ``valid`` is (E, 1, *P)) a tile keeps a camera axis of one. Returns the kernel's per-pixel outputs
    ``ports`` (default every output of ``BINDING.writes``) in the reference's pixel layout, as a namespace.
    """
    module = ops.locate(name, 'kernel')
    tiling = tiles._Tiling(np.shape(valid))
    texels = None

    def place(key, value):
        nonlocal texels
        if key == maps:
            array = np.asarray(value, np.float32)
            texels = array.reshape(len(array), -1)
            return np.broadcast_to(np.zeros((), np.float32), (tiling.nenv * tiling.tiles, *array.shape[1:]))
        if key in env:
            return tiling.repeat(value)
        tiled = tiling.cut(value)
        return tiled[:, None] if camera and tiled is not value else tiled

    args = tuple(place(index, value) for index, value in enumerate(args))
    kwargs = {key: place(key, value) for key, value in kwargs.items()}
    spec, data = module.bind(*args, **kwargs)
    kernel = model.cache((__name__, 'taps', name, spec), lambda: module.build(spec, taps=True))
    owner = np.repeat(np.arange(tiling.nenv), tiling.tiles)
    result = _fetching(kernel, data, texels, owner, route)
    if ports is None:
        ports = tuple(port for port in kernel.writes if port != 'tap_index')
    return SimpleNamespace(**{port: tiling.join(_flat(getattr(result, port), camera), name) for port in ports})


def _flat(value, camera):
    """A per-pixel output of a tile: without the camera axis of one (``camera``)."""
    return value.reshape(len(value), *value.shape[2:]) if camera and value.ndim > 2 and value.shape[1] == 1 \
        else value


def _fetching(kernel, data, texels, owner, route):
    """Launch ``kernel`` (taps form) on ``data`` until the texel addresses repeat; ``texels`` (E, M) are the flat
    maps of the environments, ``owner`` the environment of every partition row of ``data``."""
    fields = {port: getattr(data, port) for port in kernel.reads + kernel.writes if hasattr(data, port)}
    count = data.nenv
    width = len(kernel.tap_columns)
    rows = kernel.shapes[kernel.reads.index('taps')][2]
    offsets = np.array([offset for _, offset in kernel.tap_columns], np.int64)
    batch = _Batch(nenv=count, dtype=np.float32, **fields, taps=np.zeros((count, rows, width), np.float32),
                   tap_index=np.empty((count, rows, width), np.int32))
    previous = None
    for _ in range(_ROUNDS):
        result = route(kernel).simulate(batch)
        addresses = result.tap_index
        if previous is not None and np.array_equal(addresses, previous):
            return result
        flat = addresses.astype(np.int64) + offsets
        if flat.size and (flat.min() < 0 or flat.max() >= texels.shape[1]):
            raise IndexError(f'{kernel.segment}: a texel address outside the maps')
        batch = batch.replace(taps=texels[owner[:, None, None], flat])
        previous = addresses
    raise RuntimeError(f'{kernel.segment}: the texel addresses did not settle in {_ROUNDS} launches')
