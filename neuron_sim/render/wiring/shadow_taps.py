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

def _band_kernel(model, ntri, size, pairs):
    """``(kernel, chunk)``: the band form of shadow_depth_pass for maps of ``size`` texels a side and ``pairs``
    (environment, light) pairs, and the triangles per chunk. Cached on the model.

    The chunk is every triangle unless one row of the map with them overflows a partition. Rows per band and
    partition groups ``G`` are chosen for the fewest instructions over all launches (a launch issues one band's
    instructions for ``128 * G`` partitions), within the bytes of a partition: per further row, its texels'
    depth and hit and its center.
    """
    def make():
        from neuron_sim.render.lighting.shadow_depth_pass import kernel as depth_pass
        from neuron_sim.runtime import conv

        chunk, first = max(1, ntri), None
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
    through ``route``; clear texels hold 1, as the reference's."""
    from neuron_sim.render.lighting.shadow_depth_pass.kernel import centers

    nenv, nlight = view.shape[:2]
    ntri = tri.shape[1]
    kernel, chunk = _band_kernel(model, ntri, size, nenv * nlight)
    rows = kernel.band[0]
    bands, chunks = -(-size // rows), -(-max(1, ntri) // chunk)
    count = nenv * nlight * bands * chunks
    # partition order: environment, light, band, chunk
    env, light, band, part = np.unravel_index(np.arange(count), (nenv, nlight, bands, chunks))
    world = np.zeros((nenv, chunks * chunk, 3, 3), np.float32)
    world[:, :ntri] = tri
    valid = np.zeros((nenv, chunks * chunk), bool)
    valid[:, :ntri] = True
    world = world.reshape(nenv * chunks, chunk, 3, 3)
    valid = valid.reshape(nenv * chunks, chunk)
    pieces = env * chunks + part
    pair = env * nlight + light
    lines = centers(size, size)[1]
    band_y = lines[np.minimum(band[:, None] * rows + np.arange(rows), size - 1)]
    matrices = (np.asarray(value, np.float32).reshape(nenv * nlight, 1, 4, 4) for value in (view, projection))
    planes = (np.asarray(value, np.float32).reshape(nenv * nlight, 1) for value in (near, far))
    batch = _Batch(nenv=count, dtype=np.float32, tri_vert=_Rows(world, pieces), valid=_Rows(valid, pieces),
                   light_view=_Rows(next(matrices), pair), light_projection=_Rows(next(matrices), pair),
                   near=_Rows(next(planes), pair), far=_Rows(next(planes), pair),
                   light_valid=np.ones((count, 1), bool), band_y=band_y,
                   depth=np.empty((count, rows * size), np.float32), hit=np.empty((count, rows * size), bool))
    result = route(kernel).simulate(batch)
    depth = result.depth.reshape(nenv, nlight, bands, chunks, rows, size).min(axis=3)
    return depth.reshape(nenv, nlight, bands * rows, size)[:, :, :size]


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
