"""Per-pixel kernels of the host passes, launched on the Sim's device in tiles of pixels.

The inserts and variants that the lighting and texture passes compute on the host (``RenderChain.host``) call
per-pixel operators (light_profile, two_sided_material, the texture lookups, ...). Their device entries take the
reference's arguments and lay out one environment per partition with every pixel of the environment in it, which
does not fit on-chip memory beyond a few hundred pixels. :func:`run` calls the device entry with the pixels of each
environment cut into tiles of :data:`PIXELS` pixels (or ``pixels``), each tile in its own partition, and puts the
outputs back in the frame's pixel order. Each pixel's result is the kernel's on that pixel: the operators shade every pixel on its
own, so the tiles change the layout only.

Arguments are told apart by their leading axes: an array whose leading axes are the frame's pixel axes
``(E, *P)`` (``valid.shape``), also inside a record, is cut into tiles; the arguments named in ``env``
(positions or keywords) have one row per environment and are repeated for every tile of the environment; every
other argument (a shared table, a texture, a scalar) is passed as it is. The tables an operator keeps in each
partition (a profile, an atlas) still have to fit on-chip memory; the kernel's build raises ``CapacityError``
when they do not, and attach checks the tables of ``Options`` with that build (``capacity.check``).

On ``'reference'`` the NumPy reference runs on the whole frame, as it is.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['PIXELS', 'run']

# pixels per partition by default; an operator whose per-pixel state does not fit on-chip memory with it passes a
# smaller ``pixels`` to :func:`run` (texture_tile_set: 213,080 bytes per partition at 64 pixels, 212,984 fit)
PIXELS = 64


def _record(value):
    return isinstance(value, tuple) and hasattr(value, '_fields')


class _Tiling:
    def __init__(self, shape, pixels=PIXELS):
        self.pixels = pixels
        self.shape = tuple(shape)
        self.nenv = shape[0]
        self.count = int(np.prod(shape[1:], dtype=np.int64))
        self.tiles = max(1, -(-self.count // pixels))
        self.padded = self.tiles * pixels

    def pixel(self, value):
        return isinstance(value, np.ndarray) and value.shape[:len(self.shape)] == self.shape

    def cut(self, value):
        """Pixel arrays (E, *P, ...) to (E * tiles, pixels, ...); records field by field."""
        if _record(value):
            return type(value)(*(self.cut(item) for item in value))
        if not self.pixel(value):
            return value
        tail = value.shape[len(self.shape):]
        flat = value.reshape(self.nenv, self.count, *tail)
        if self.padded != self.count:
            # the padding repeats the last pixel; its results are dropped
            pad = ((0, 0), (0, self.padded - self.count)) + ((0, 0),) * len(tail)
            flat = np.pad(flat, pad, mode='edge')
        return flat.reshape(self.nenv * self.tiles, self.pixels, *tail)

    def repeat(self, value):
        """A per-environment argument for every tile of its environment."""
        if _record(value):
            return type(value)(*(self.repeat(item) for item in value))
        array = np.asarray(value)
        if array.ndim == 0:
            return value
        if array.shape[0] != self.nenv:
            raise ValueError(f'a per-environment argument of shape {array.shape} for {self.nenv} environments')
        return np.repeat(array, self.tiles, axis=0)

    def join(self, value, name):
        """Kernel outputs of the tiles back to the frame's pixels; records and tuples item by item."""
        if isinstance(value, dict):
            return {key: self.join(item, name) for key, item in value.items()}
        if _record(value):
            return type(value)(*(self.join(item, name) for item in value))
        if isinstance(value, tuple):
            return tuple(self.join(item, name) for item in value)
        array = np.asarray(value)
        if array.shape[:2] != (self.nenv * self.tiles, self.pixels):
            raise ValueError(f'{name}: an output of shape {array.shape} is not one row per pixel of the tiles')
        tail = array.shape[2:]
        flat = array.reshape(self.nenv, self.padded, *tail)[:, :self.count]
        return flat.reshape(*self.shape, *tail)


def run(name, device, valid, *args, env=(), pixels=PIXELS, **kwargs):
    """``name`` on ``device`` for the pixels of ``valid`` (E, *P): its reference on ``'reference'``, else its device
    entry on tiles of the pixels (``ops.run``), with the outputs in the reference's pixel layout.

    ``env`` names the per-environment arguments: positions of ``args`` and keywords of ``kwargs``; ``pixels`` is the
    number of pixels per tile.
    """
    if device == 'reference':
        return ops.reference(name)(*args, **kwargs)
    tiling = _Tiling(np.shape(valid), pixels)
    args = tuple(tiling.repeat(value) if index in env else tiling.cut(value) for index, value in enumerate(args))
    kwargs = {key: tiling.repeat(value) if key in env else tiling.cut(value) for key, value in kwargs.items()}
    return tiling.join(ops.run(name, *args, device=device, **kwargs), name)
