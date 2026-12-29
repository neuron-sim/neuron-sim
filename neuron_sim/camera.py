"""Cameras of a simulation: images, poses, recordings and a debug preview.

``sim.camera(name)`` returns a :class:`Camera` handle for one camera of the model. ``Camera.render()``
returns images of every selected environment as NumPy arrays, with these conventions:

- ``rgb``: ``uint8`` ``(n, height, width, 3)``, the shaded geom colours scaled to 0..255.
- ``depth``: ``float32`` ``(n, height, width)``, axial distance along the camera's viewing axis (not the
  length of the ray); ``-1`` where the pixel sees nothing.
- ``segmentation``: ``int32`` ``(n, height, width)``, the MJCF id of the geom each pixel sees (with contact
  ``Options(nonconvex=...)`` every convex piece of a split mesh reports its geom); ``-1`` where it sees
  nothing.
- ``normal``: ``float32`` ``(n, height, width, 3)``, the surface normal of each pixel in world coordinates.

Rendering uses the engine's batch camera, which draws every camera of every environment in one call on the
Sim's own device, from the camera poses of the last ``step`` or ``forward``. ``Camera.render(mode='pathtrace')``
returns path traced images in the same conventions instead (see ``neuron_sim.render.wiring.pathtrace``).
``Camera.published()`` returns, in the same conventions, the frame the step itself published when the Sim
renders on every step (``ns.render.Options(lighting=True)``), without rendering again.

A camera added with ``Scene.add_camera`` sits on a mocap body, so ``Camera.set_pose`` can move it.
:class:`VideoWriter` writes frames to a video file (with the optional ``imageio`` package) or to numbered PNG
files, and :func:`write_png` writes one PNG with the standard library only. :func:`to_rgb8` turns float colours
(a camera image, or the linear ``raster_rgb`` field read with ``sim.read``) into the ``uint8`` colours both of
them take. :class:`Preview` draws one environment with MuJoCo's own OpenGL renderer, for debugging.
"""

from __future__ import annotations

import pathlib
import re
import struct
import warnings
import zlib
from typing import TYPE_CHECKING

import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.sim import model_names

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from neuron_sim.sim import Sim

__all__ = ["Camera", "Preview", "VideoWriter", "look_at", "lookup", "preview", "render_all", "to_rgb8", "write_png"]

_VIDEO_SUFFIXES = (".mp4", ".mov", ".gif")
_FFMPEG_SUFFIXES = (".mp4", ".mov")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_FRAME_NAME = re.compile(r"frame_\d+\.png")
_NO_CAMERAS = "the model has no cameras; add one with Scene.add_camera or a <camera> element in the model"
_MODES = ("raster", "pathtrace")
# image key of Camera.render -> the raster field it comes from
_IMAGE_FIELDS = {"rgb": "raster_rgb", "depth": "raster_depth", "segmentation": "raster_geomid",
                 "normal": "raster_normal"}


# ---------------------------------------------------------------------------------------------------------
# Rotation helpers (quaternions are (w, x, y, z), batched over leading axes).

def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Unit vectors along the last axis; zero vectors stay zero."""
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norm > 0, norm, 1.0)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b``."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw), axis=-1)


def _quat_conj(quat: np.ndarray) -> np.ndarray:
    """Conjugate (the inverse of a unit quaternion)."""
    return np.asarray(quat, dtype=np.float64) * np.array([1.0, -1.0, -1.0, -1.0])


def _quat_rotate(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate ``vector`` by the unit quaternion ``quat``."""
    quat = np.asarray(quat, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    w = quat[..., :1]
    u = quat[..., 1:]
    t = 2.0 * np.cross(u, vector)
    return vector + w * t + np.cross(u, t)


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """Unit quaternion with ``w >= 0`` of rotation matrices ``(..., 3, 3)``; returns ``(..., 4)``.

    Each matrix uses the most stable of the four standard formulas (the largest of the trace and the three
    diagonal entries), so the result is accurate for every rotation.
    """
    m = np.asarray(mat, dtype=np.float64)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    trace = m00 + m11 + m22

    def scale(value):
        return 2.0 * np.sqrt(np.maximum(value, 1e-12))

    s0 = scale(1.0 + trace)
    s1 = scale(1.0 + m00 - m11 - m22)
    s2 = scale(1.0 - m00 + m11 - m22)
    s3 = scale(1.0 - m00 - m11 + m22)
    candidates = np.stack((
        np.stack((s0 / 4, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0), axis=-1),
        np.stack(((m21 - m12) / s1, s1 / 4, (m01 + m10) / s1, (m02 + m20) / s1), axis=-1),
        np.stack(((m02 - m20) / s2, (m01 + m10) / s2, s2 / 4, (m12 + m21) / s2), axis=-1),
        np.stack(((m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, s3 / 4), axis=-1),
    ), axis=0)
    choice = np.argmax(np.stack((trace, m00, m11, m22), axis=0), axis=0)
    quat = np.take_along_axis(candidates, choice[None, ..., None], axis=0)[0]
    quat = _normalize(quat)
    return np.where(quat[..., :1] < 0, -quat, quat)


def look_at(pos, lookat, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World orientation of a camera at ``pos`` that looks at ``lookat``.

    MuJoCo cameras look along their own -Z axis with +Y pointing up in the image. The camera axes are
    ``z = normalize(pos - lookat)``, ``x = normalize(cross(up, z))`` and ``y = cross(z, x)``; the rotation
    matrix has columns ``x, y, z``. When ``up`` is parallel to the viewing direction (or zero), ``(0, 1, 0)`` is
    used as up instead, or ``(1, 0, 0)`` if that is parallel too.

    Parameters
    ----------
    pos, lookat : array_like, shape (..., 3)
        Camera position and the point it looks at, in world coordinates. Leading axes broadcast.
    up : array_like, shape (..., 3), optional
        The world direction that should appear up in the image. Default ``(0, 0, 1)``.

    Returns
    -------
    numpy.ndarray, float64, shape (..., 4)
        Unit quaternions ``(w, x, y, z)`` with ``w >= 0``.

    Raises
    ------
    ShapeError
        When an argument does not end in an axis of length 3, or the shapes do not broadcast.
    CameraError
        When ``pos`` and ``lookat`` are the same point, or a value is not finite.
    """
    from neuron_sim.errors import CameraError, ShapeError

    arrays = [np.asarray(value, dtype=np.float64) for value in (pos, lookat, up)]
    for label, array in zip(("pos", "lookat", "up"), arrays, strict=True):
        if array.ndim == 0 or array.shape[-1] != 3:
            raise ShapeError(f"{label} must have shape (3,) or (..., 3); got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise CameraError(f"{label} must be finite")
    try:
        pos, lookat, up = np.broadcast_arrays(*arrays)
    except ValueError as error:
        raise ShapeError(f"pos, lookat and up do not broadcast together: {error}") from None
    batch = pos.shape[:-1]
    forward = (pos - lookat).reshape(-1, 3)
    distance = np.linalg.norm(forward, axis=-1, keepdims=True)
    if np.any(distance <= 1e-12):
        raise CameraError("the camera position and the point it looks at must differ")
    z = forward / distance
    x = np.cross(_normalize(up.reshape(-1, 3)), z)
    for fallback in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
        parallel = np.linalg.norm(x, axis=-1) < 1e-6
        if not np.any(parallel):
            break
        x[parallel] = np.cross(np.asarray(fallback), z[parallel])
    x = _normalize(x)
    y = np.cross(z, x)
    return _mat_to_quat(np.stack((x, y, z), axis=-1)).reshape(*batch, 4)


# ---------------------------------------------------------------------------------------------------------
# Images

def to_rgb8(image: ArrayLike) -> np.ndarray:
    """8-bit colours of float colours, as :meth:`Camera.render` makes its ``rgb`` image.

    Each value is clipped to [0, 1], scaled by 255 and rounded to the nearest integer with ``np.rint`` (a
    value exactly halfway goes to the even neighbour). Use it for the float colours of a camera image and for
    the published ``raster_rgb`` field read with ``sim.read``, whose colours are linear and not clipped (a lit
    pixel may exceed 1). The result can go straight to :func:`write_png` or :class:`VideoWriter`.

    Parameters
    ----------
    image : array_like
        Colours, any shape (for example ``(height, width, 3)`` or ``(nenv, ncam, height, width, 3)``). Float
        arrays are scaled in their own dtype; integer and boolean values are taken as floats, so ``1`` is
        full intensity. ``inf`` gives 255, ``-inf`` and ``nan`` give 0.

    Returns
    -------
    numpy.ndarray, uint8
        The 8-bit colours, with the shape of ``image``.

    Raises
    ------
    InvalidTypeError
        When ``image`` does not hold real numbers (complex, text or object values).

    Examples
    --------
    >>> ns.to_rgb8([-0.2, 0.0, 0.2, 0.5, 1.0, 1.7])
    array([  0,   0,  51, 128, 255, 255], dtype=uint8)
    >>> lit = ns.to_rgb8(sim.read("raster_rgb")["raster_rgb"][:, camera.index])   # (nenv, height, width, 3)
    """
    array = np.asarray(image)
    if array.dtype.kind not in "biuf":
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"to_rgb8 needs real numbers; got dtype {array.dtype}")
    if array.dtype.kind != "f":
        array = array.astype(np.float64)
    scaled = np.rint(array * 255)
    return np.clip(np.where(np.isnan(scaled), 0, scaled), 0, 255).astype(np.uint8)


def _published_images(sim) -> frozenset[str]:
    """The raster image fields the step of ``sim`` publishes: the outputs of its declared render chains.

    Empty when no render option that renders on every step is attached (``ns.render.Options(lighting=True)``,
    or ``texture``, which publishes ``raster_rgb`` or the images its ``outputs`` name).
    """
    from neuron_sim.runtime.plan import declarations
    from neuron_sim.runtime.render_chain import RenderChain

    names = frozenset(name for item in declarations(sim._model) if isinstance(item, RenderChain)
                      for name in item.outputs)
    return names & frozenset(sim.fields())


def _select(images, ids, index, rgb, depth, segmentation, normal) -> dict[str, np.ndarray]:
    """The requested images of camera ``index`` for the environment rows ``ids``."""
    out = {}
    if rgb:
        out["rgb"] = to_rgb8(images["raster_rgb"][ids, index])
    if depth:
        out["depth"] = np.asarray(images["raster_depth"][ids, index], dtype=np.float32).copy()
    if segmentation:
        out["segmentation"] = np.asarray(images["raster_geomid"][ids, index], dtype=np.int32).copy()
    if normal:
        out["normal"] = np.asarray(images["raster_normal"][ids, index], dtype=np.float32).copy()
    return out


def _render_solver(sim):
    """The attached render solver, or None when the render topic is not attached."""
    try:
        return sim.solver("render")
    except KeyError:
        return None


def _pathtrace(sim, ids, index, rgb, depth, segmentation, normal, refresh, record) -> tuple[dict, np.ndarray | None]:
    """Path traced images of camera ``index`` for the environment rows ``ids``, and the recorded rgb image.

    ``record`` is the environment whose rgb image is recorded, or None. The images come from the frame the step
    loop made at the latest step (``PathTrace(every=N)``) when it has the needed outputs and ``refresh`` is
    False, else from one ``sim.query('pathtrace', outputs=...)`` of the selected (and recorded) environments.
    """
    solver = _render_solver(sim)
    settings = None if solver is None else getattr(solver.options, "pathtrace", None)
    frames = None if solver is None else getattr(solver, "pathtrace", None)
    colour = "denoised_srgb" if getattr(settings, "denoise", None) is not None else "srgb"
    wanted = {"rgb": colour if rgb or record is not None else None, "depth": "depth" if depth else None,
              "segmentation": "segmentation" if segmentation else None, "normal": "normal" if normal else None}
    outputs = tuple(dict.fromkeys(name for name in wanted.values() if name is not None))
    if not outputs:
        return {}, None
    rows = [int(env) for env in ids]
    if record is not None and record not in rows:
        rows.append(record)
    rows = np.asarray(rows, dtype=np.intp)
    current = (not refresh and frames is not None and frames.current()
               and all(name in frames.latest for name in outputs))
    images = frames.select(rows) if current else sim.query("pathtrace", outputs=outputs, env_ids=rows)
    count = len(ids)
    dtypes = {"rgb": np.uint8, "depth": np.float32, "segmentation": np.int32, "normal": np.float32}
    out = {key: np.asarray(images[name][:count, index], dtype=dtypes[key]).copy()
           for key, name in wanted.items() if name is not None and (key != "rgb" or rgb)}
    # the query and the frame store hold MJCF geom ids (render.wiring.pathtrace maps the convex pieces)
    recorded = None
    if record is not None:
        row = int(np.flatnonzero(rows == record)[0])
        recorded = np.asarray(images[colour][row, index], dtype=np.uint8).copy()
    return out, recorded


def _rows(value, n: int, width: int, label: str) -> np.ndarray:
    """``value`` as float64 ``(n, width)``: a single ``(width,)`` row is repeated for every environment."""
    from neuron_sim.errors import CameraError, ShapeError

    array = np.asarray(value, dtype=np.float64)
    if array.shape == (width,):
        array = np.broadcast_to(array, (n, width))
    elif array.shape != (n, width):
        raise ShapeError(f"{label} must have shape ({width},) or ({n}, {width}); got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise CameraError(f"{label} must be finite")
    return np.array(array)


def _unknown_camera(sim, name) -> str:
    """Message for a camera name the model does not have."""
    from neuron_sim.errors import unknown

    named = [item for item in model_names(sim._model, "camera") if item]
    if not int(sim._model.ncam):
        return f"unknown camera {name!r}; {_NO_CAMERAS}"
    return unknown("camera", name, named)


# ---------------------------------------------------------------------------------------------------------
# Camera handle

class Camera:
    """One camera of a simulation.

    Get it with ``sim.camera(name)``, or from ``Scene.add_camera``, which returns an unbound camera that the
    Scene binds to its Sim in ``Scene.build``. An unbound camera knows only its name and the resolution and
    field of view it was added with; everything else raises ``NotBuiltError`` until the scene is built.

    Images (see the module docstring for the conventions): ``render`` draws every camera of every environment
    in one batch query and keeps this camera's images. Rendering shows the camera poses of the last ``step``
    or ``forward``; after a ``step`` these are the poses at the start of that step. ``published`` returns this
    camera's images of the frame the step published, when a render option renders on every step.

    A camera can be moved with ``set_pose`` when it sits on a mocap body (every camera added with
    ``Scene.add_camera`` does). ``start_recording`` / ``stop_recording`` collect the rgb image of one
    environment at every render and write them as a video.
    """

    def __init__(self, name: str, *, resolution: tuple[int, int] | None = None, fov: float | None = None) -> None:
        """An unbound camera named ``name``.

        Parameters
        ----------
        name : str
            The camera's name in the model.
        resolution : (int, int), optional
            ``(width, height)`` in pixels, reported until the camera is bound.
        fov : float, optional
            Vertical field of view in degrees, reported until the camera is bound.
        """
        self._name = str(name)
        self._resolution = None if resolution is None else (int(resolution[0]), int(resolution[1]))
        self._fov = None if fov is None else float(fov)
        self._sim = None
        self._index = -1
        self._frames: list[np.ndarray] | None = None
        self._record_env = 0

    def _bind(self, sim: Sim) -> None:
        """Attach this handle to ``sim``; raises ``UnknownNameError`` when the model has no such camera."""
        from neuron_sim.errors import UnknownNameError

        names = model_names(sim._model, "camera")
        if not self._name or self._name not in names:
            raise UnknownNameError(_unknown_camera(sim, self._name))
        self._index = names.index(self._name)
        self._sim = sim

    def _require(self) -> Sim:
        """The bound Sim; ``NotBuiltError`` before binding."""
        if self._sim is None:
            from neuron_sim.errors import NotBuiltError

            raise NotBuiltError(f"camera {self._name!r} is not built yet; call Scene.build() first")
        return self._sim

    @property
    def name(self) -> str:
        """The camera's name in the model."""
        return self._name

    @property
    def bound(self) -> bool:
        """True once the camera belongs to a Sim."""
        return self._sim is not None

    @property
    def sim(self) -> Sim:
        """The Sim this camera belongs to. Raises ``NotBuiltError`` before the scene is built."""
        return self._require()

    @property
    def index(self) -> int:
        """The camera's id in the model. Raises ``NotBuiltError`` before the scene is built."""
        self._require()
        return self._index

    @property
    def resolution(self) -> tuple[int, int]:
        """``(width, height)`` in pixels.

        Raises ``NotBuiltError`` for an unbound camera that was created without a resolution.
        """
        if self._sim is None:
            if self._resolution is None:
                self._require()
            return self._resolution
        width, height = self._sim._model.cam_resolution[self._index]
        return int(width), int(height)

    @property
    def fov(self) -> float:
        """Vertical field of view in degrees.

        Raises ``NotBuiltError`` for an unbound camera that was created without a field of view.
        """
        if self._sim is None:
            if self._fov is None:
                self._require()
            return self._fov
        return float(self._sim._model.cam_fovy[self._index])

    @property
    def movable(self) -> bool:
        """True when ``set_pose`` can move the camera: its body is a mocap body and the camera is fixed to it."""
        sim = self._require()
        model = sim._model
        body = int(model.cam_bodyid[self._index])
        return int(model.body_mocapid[body]) >= 0 and int(model.cam_mode[self._index]) == 0

    @property
    def recording(self) -> bool:
        """True between ``start_recording`` and ``stop_recording``."""
        return self._frames is not None

    def render(self, rgb: bool = True, depth: bool = False, segmentation: bool = False, normal: bool = False,
               *, env_ids=None, refresh: bool = False, mode: str = "raster") -> dict[str, np.ndarray]:
        """Images of this camera in the selected environments.

        With ``mode="raster"`` (the default) each call runs the batch camera query, which draws every camera of
        every environment on the Sim's device, and keeps this camera's rows. To get several cameras from one
        query use :func:`render_all`.

        With ``mode="pathtrace"`` the images are path traced with the settings of ``Options.pathtrace`` (else
        ``PathTrace()``): ``rgb`` is the sRGB image (the denoised one when the settings denoise), ``depth``,
        ``segmentation`` and ``normal`` the path tracer's passes, in the conventions below. When the step loop
        made a frame (``PathTrace(every=N)``) after the latest step and it holds the needed outputs, that frame
        is returned without rendering, unless ``refresh`` is True; otherwise one ``sim.query('pathtrace')``
        renders the selected environments. After a ``reset``, ``write`` or ``set_pose`` without a step, pass
        ``refresh=True`` to see the new state. ``sim.restore``, ``sim.set_state``, ``sim.fork`` and ``ns.load``
        mark the step loop's frame stale, so the next render renders anew and the temporal history of the
        restored rows starts again; ``sim.clone`` copies the frame rows with the state.

        Parameters
        ----------
        rgb, depth, segmentation, normal : bool
            Which images to return. Only the requested keys are in the result.
        env_ids : sequence of int, optional
            Environments to return, default all.
        refresh : bool
            Run ``sim.forward()`` first, so the images show the current state, including a ``set_pose`` or a
            state write made since the last step. In ``"pathtrace"`` mode it also renders anew instead of
            returning the step loop's frame.
        mode : str
            ``"raster"`` (the batch camera) or ``"pathtrace"`` (the path tracer).

        Returns
        -------
        dict
            ``"rgb"``: uint8 ``(n, height, width, 3)``; ``"depth"``: float32 ``(n, height, width)``, axial
            distance, -1 where nothing is hit; ``"segmentation"``: int32 ``(n, height, width)`` geom ids, -1
            where nothing is hit; ``"normal"``: float32 ``(n, height, width, 3)`` world normals.
            ``n = len(env_ids)`` or ``nenv``.

        Raises
        ------
        NotBuiltError
            Before the scene is built.
        InvalidTypeError, OutOfRangeError
            For a wrong ``env_ids``.
        InvalidArgumentError
            For an unknown ``mode``.

        Notes
        -----
        While recording, the rgb image of the recorded environment is added to the recording, whatever
        images and environments are requested; in ``"pathtrace"`` mode it is the path traced rgb image.
        """
        if not isinstance(mode, str) or mode not in _MODES:
            from neuron_sim.errors import InvalidArgumentError

            raise InvalidArgumentError(f"mode must be one of {', '.join(map(repr, _MODES))}; got {mode!r}")
        sim = self._require()
        ids = sim._env_ids(env_ids)
        if refresh:
            sim.forward()
        if mode == "pathtrace":
            record = self._record_env if self._frames is not None else None
            out, recorded = _pathtrace(sim, ids, self._index, rgb, depth, segmentation, normal, refresh, record)
            if recorded is not None:
                self._frames.append(recorded)
            return out
        images = sim.query("batch_camera")
        self._record(images)
        return _select(images, ids, self._index, rgb, depth, segmentation, normal)

    def published(self, rgb: bool = True, depth: bool = False, segmentation: bool = False, normal: bool = False,
                  *, env_ids=None) -> dict[str, np.ndarray]:
        """Images of this camera from the frame the last step published, without rendering.

        A Sim with ``ns.render.Options(lighting=True)`` (or another render option that renders on every
        step) publishes a frame of every camera of every environment at each ``step``, into the fields
        ``raster_rgb``, ``raster_depth``, ``raster_geomid`` and ``raster_normal``. This method reads this
        camera's part of that frame. The keys, dtypes and shapes are those of :meth:`render`; ``rgb`` is
        :func:`to_rgb8` of ``raster_rgb``, whose lit colours are linear and not clipped.

        The frame shows the poses at the start of the last step, like ``render`` after a step. Only a step
        publishes a frame: ``forward``, ``set_pose`` and state writes do not change it, and before the first
        step the fields hold their initial values (depth and segmentation -1).

        Parameters
        ----------
        rgb, depth, segmentation, normal : bool
            Which images to return. Only the requested keys are in the result.
        env_ids : sequence of int, optional
            Environments to return, in the order given; default all.

        Returns
        -------
        dict
            ``"rgb"``: uint8 ``(n, height, width, 3)``; ``"depth"``: float32 ``(n, height, width)``, axial
            distance, -1 where nothing is hit; ``"segmentation"``: int32 ``(n, height, width)`` geom ids, -1
            where nothing is hit; ``"normal"``: float32 ``(n, height, width, 3)`` world normals.
            ``n = len(env_ids)`` or ``nenv``.

        Raises
        ------
        NotBuiltError
            Before the scene is built.
        CameraError
            When the Sim publishes no frame (attach ``ns.render.Options(lighting=True)``), or its step does not
            publish a requested image (a textured frame without lighting publishes ``raster_rgb`` only, unless
            its ``outputs`` name more).
        InvalidTypeError, OutOfRangeError
            For a wrong ``env_ids``.

        Notes
        -----
        On trainium ``render`` writes the images it draws into the same fields, so a ``render`` call between
        the step and this call replaces the published frame: read ``published`` first. Unlike ``render``,
        this method adds no frame to a recording.
        """
        from neuron_sim.errors import CameraError

        sim = self._require()
        requested = {"rgb": rgb, "depth": depth, "segmentation": segmentation, "normal": normal}
        needed = [_IMAGE_FIELDS[key] for key, wanted in requested.items() if wanted]
        published = _published_images(sim)
        if not published:
            raise CameraError(f"camera {self._name!r}: the Sim publishes no camera frame; attach "
                              "ns.render.Options(lighting=True) (Scene.add_options, or Sim(..., options=[...])) "
                              "to publish one at every step, or call render() to draw the current poses")
        missing = [name for name in needed if name not in published]
        if missing:
            raise CameraError(f"camera {self._name!r}: the Sim's step publishes {', '.join(sorted(published))} "
                              f"but not {', '.join(missing)}; ns.render.Options(lighting=True) publishes all four "
                              "images, or call render() to draw them")
        if not needed:
            sim._env_ids(env_ids, explain=True)
            return {}
        # sim.read reports raster_geomid as MJCF geom ids (convex pieces of split meshes mapped), as render() does
        images = sim.read(*needed, env_ids=env_ids)
        return _select(images, slice(None), self._index, rgb, depth, segmentation, normal)

    def _record(self, images) -> None:
        """Add the recorded environment's rgb image of a batch query result to the recording."""
        if self._frames is not None:
            self._frames.append(to_rgb8(images["raster_rgb"][self._record_env, self._index]))

    def set_pose(self, pos=None, lookat=None, up=(0.0, 0.0, 1.0), *, quat=None, env_ids=None) -> None:
        """Move the camera in the selected environments.

        The camera's mocap body is placed so that the camera itself, including any offset it has inside that
        body, ends at ``pos`` with the requested orientation. The new pose takes effect at the next ``step`` or
        ``forward``; ``render(refresh=True)`` shows it at once.

        Parameters
        ----------
        pos : array_like, shape (3,) or (n, 3), optional
            New camera position in world coordinates. Default: keep the current position.
        lookat : array_like, shape (3,) or (n, 3), optional
            Point to look at (see :func:`look_at`). Give at most one of ``lookat`` and ``quat``; with neither,
            the orientation is kept.
        up : array_like, shape (3,) or (n, 3)
            The world direction that appears up in the image, used with ``lookat``.
        quat : array_like, shape (4,) or (n, 4), optional
            World orientation of the camera ``(w, x, y, z)``; normalised here.
        env_ids : sequence of int, optional
            Environments to change, default all.

        Raises
        ------
        CameraError
            When the camera is not on a mocap body, when both ``lookat`` and ``quat`` or none of ``pos``,
            ``lookat`` and ``quat`` are given, or for a degenerate pose.
        ShapeError
            For arrays of the wrong shape.
        NotBuiltError
            Before the scene is built.
        """
        from neuron_sim.errors import CameraError

        sim = self._require()
        if not self.movable:
            raise CameraError(f"camera {self._name!r} is not on a mocap body; add it with Scene.add_camera, "
                              'or put it on a <body mocap="true"> in the model')
        if lookat is not None and quat is not None:
            raise CameraError("give lookat or quat, not both")
        if pos is None and lookat is None and quat is None:
            raise CameraError("set_pose needs pos, lookat or quat")
        ids = sim._env_ids(env_ids)
        n = len(ids)
        model = sim._model
        mocap = int(model.body_mocapid[int(model.cam_bodyid[self._index])])
        local_pos = np.asarray(model.cam_pos[self._index], dtype=np.float64)
        local_quat = _normalize(np.asarray(model.cam_quat[self._index], dtype=np.float64))
        state = sim.read("mocap_pos", "mocap_quat", env_ids=ids)
        body_pos = np.asarray(state["mocap_pos"][:, mocap], dtype=np.float64)
        body_quat = _normalize(np.asarray(state["mocap_quat"][:, mocap], dtype=np.float64))

        cam_pos = body_pos + _quat_rotate(body_quat, local_pos) if pos is None else _rows(pos, n, 3, "pos")
        if lookat is not None:
            cam_quat = look_at(cam_pos, _rows(lookat, n, 3, "lookat"), _rows(up, n, 3, "up"))
        elif quat is not None:
            wanted = _rows(quat, n, 4, "quat")
            if np.any(np.linalg.norm(wanted, axis=-1) < 1e-12):
                raise CameraError("quat must not be zero")
            cam_quat = _normalize(wanted)
        else:
            cam_quat = _quat_mul(body_quat, local_quat)
        new_quat = _normalize(_quat_mul(cam_quat, _quat_conj(local_quat)))
        new_pos = cam_pos - _quat_rotate(new_quat, local_pos)
        mocap_pos = np.array(state["mocap_pos"], dtype=sim.dtype)
        mocap_quat = np.array(state["mocap_quat"], dtype=sim.dtype)
        mocap_pos[:, mocap] = new_pos
        mocap_quat[:, mocap] = new_quat
        sim.write(env_ids=ids, mocap_pos=mocap_pos, mocap_quat=mocap_quat)

    def get_pose(self, env_ids=None) -> tuple[np.ndarray, np.ndarray]:
        """World pose of the camera from the last ``step`` or ``forward``.

        A ``set_pose`` shows here after the next ``step`` or ``forward``.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to return, default all.

        Returns
        -------
        pos : numpy.ndarray, shape (n, 3)
            Camera positions (``cam_xpos``), in the Sim's dtype.
        quat : numpy.ndarray, shape (n, 4)
            Camera orientations ``(w, x, y, z)`` with ``w >= 0``, from ``cam_xmat``, in the Sim's dtype.
        """
        sim = self._require()
        state = sim.read("cam_xpos", "cam_xmat", env_ids=env_ids)
        pos = np.array(state["cam_xpos"][:, self._index])
        mat = np.asarray(state["cam_xmat"][:, self._index]).reshape(-1, 3, 3)
        return pos, _mat_to_quat(mat).astype(pos.dtype)

    def start_recording(self, *, env: int = 0) -> None:
        """Start collecting the rgb image of environment ``env`` at every render of this camera.

        Every ``render`` of this camera and every :func:`render_all` adds one frame. Frames are kept in memory
        until ``stop_recording``.

        Parameters
        ----------
        env : int, optional
            The environment to record; default 0.

        Raises
        ------
        CameraError
            When the camera is already recording.
        InvalidTypeError, OutOfRangeError
            For a wrong ``env``.
        """
        from neuron_sim.errors import CameraError

        sim = self._require()
        if self._frames is not None:
            raise CameraError(f"camera {self._name!r} is already recording; call stop_recording first")
        self._record_env = int(sim._env_ids([env])[0])
        self._frames = []

    def stop_recording(self, path, fps: int = 30) -> pathlib.Path:
        """Stop recording and write the frames with :class:`VideoWriter`.

        Parameters
        ----------
        path : str or os.PathLike
            Video file (``.mp4``, ``.mov``, ``.gif``) or a folder for PNG frames. Without ``imageio`` (and its
            ffmpeg plugin for MP4), the frames go to the PNG folder ``<stem>_frames`` next to ``path``.
        fps : int
            Frames per second of the video.

        Returns
        -------
        pathlib.Path
            What was written: the video file, or the folder of PNG files.

        Raises
        ------
        CameraError
            When the camera is not recording, or no frame was rendered while recording; and from
            :class:`VideoWriter`, for a PNG folder that already holds numbered frames.
        InvalidArgumentError
            When ``fps`` is not a positive number.

        Notes
        -----
        The recording ends only when every frame is written. When writing fails (a wrong ``fps``, a folder that
        already holds frames, a file that cannot be written), the error is raised, the camera keeps its frames
        and goes on recording, and ``stop_recording`` can be called again with a corrected argument.
        """
        from neuron_sim.errors import CameraError

        if self._frames is None:
            raise CameraError(f"camera {self._name!r} is not recording; call start_recording first")
        frames = self._frames
        if not frames:
            self._frames = None
            raise CameraError(f"camera {self._name!r} recorded no frames; call render while recording")
        writer = VideoWriter(path, fps=fps)
        with writer:
            for frame in frames:
                writer.add(frame)
        self._frames = None
        return writer.path

    def __repr__(self) -> str:
        if self._sim is None:
            return f"Camera({self._name!r}, not built)"
        width, height = self.resolution
        return f"Camera({self._name!r}, {width}x{height}, fov={self.fov:g})"


def lookup(sim: Sim, name: str) -> Camera:
    """The handle of camera ``name`` of ``sim`` (what ``sim.camera(name)`` returns).

    Handles are cached on the Sim, so the same name always gives the same object.

    Raises
    ------
    InvalidTypeError
        When ``name`` is not a string.
    UnknownNameError
        When the model has no camera of that name; the message lists the camera names, or says how to add
        a camera when the model has none.
    """
    if not isinstance(name, str):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"camera name must be a string; got {type(name).__name__}")
    key = ("camera", name)
    camera = sim._handles.get(key)
    if camera is None:
        camera = Camera(name)
        camera._bind(sim)
        sim._handles[key] = camera
    return camera


def render_all(sim: Sim, *, rgb: bool = True, depth: bool = False, segmentation: bool = False,
               normal: bool = False, env_ids=None) -> dict[str | int, dict[str, np.ndarray]]:
    """Images of every camera from one batch camera query.

    Parameters are those of :meth:`Camera.render`. Cameras that are recording add their frame.

    Returns
    -------
    dict
        Camera name -> the dict :meth:`Camera.render` returns. An unnamed camera is keyed by its id.

    Raises
    ------
    CameraError
        When the model has no cameras.
    """
    names = model_names(sim._model, "camera")
    if not names:
        from neuron_sim.errors import CameraError

        raise CameraError(_NO_CAMERAS)
    ids = sim._env_ids(env_ids)
    images = sim.query("batch_camera")
    for key, handle in list(sim._handles.items()):
        if key[0] == "camera" and isinstance(handle, Camera):
            handle._record(images)
    return {name or index: _select(images, ids, index, rgb, depth, segmentation, normal)
            for index, name in enumerate(names)}


# ---------------------------------------------------------------------------------------------------------
# Files

def _chunk(tag: bytes, data: bytes) -> bytes:
    """One PNG chunk: length, tag, data and the CRC-32 of tag and data."""
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path, image) -> None:
    """Write an 8-bit RGB or grayscale image as a PNG file, with the standard library only.

    Parameters
    ----------
    path : str or os.PathLike
        File to write; its folder must exist.
    image : array_like, uint8, shape (height, width, 3) or (height, width)
        RGB colours or gray levels.

    Raises
    ------
    InvalidTypeError
        When the image is not ``uint8``.
    ShapeError
        For any other shape, or an empty image.
    """
    from neuron_sim.errors import InvalidTypeError, ShapeError

    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise InvalidTypeError(f"write_png needs a uint8 image; got dtype {array.dtype}")
    if array.ndim == 3 and array.shape[2] == 3:
        colour = 2
    elif array.ndim == 2:
        colour = 0
    else:
        raise ShapeError(f"write_png needs shape (height, width, 3) or (height, width); got {array.shape}")
    height, width = array.shape[:2]
    if not height or not width:
        raise ShapeError(f"write_png needs a non-empty image; got shape {array.shape}")
    rows = np.ascontiguousarray(array).reshape(height, -1)
    raw = np.concatenate((np.zeros((height, 1), dtype=np.uint8), rows), axis=1).tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, colour, 0, 0, 0)
    data = _PNG_SIGNATURE + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    pathlib.Path(path).write_bytes(data)


def _open_video(path: pathlib.Path, fps: float):
    """An imageio writer for ``path``, or None when imageio (or its ffmpeg plugin) is missing or fails."""
    try:
        import imageio

        options = {"fps": fps}
        if path.suffix.lower() in _FFMPEG_SUFFIXES:
            options["macro_block_size"] = 2
        return imageio.v2.get_writer(str(path), **options)
    except Exception:  # noqa: BLE001 - any failure falls back to PNG frames
        return None


def _refuse_old_frames(folder: pathlib.Path, error: type[Exception]) -> None:
    """Raise ``error`` naming ``folder`` when it already holds numbered PNG frames of an earlier recording."""
    if not folder.is_dir():
        return
    old = sorted(entry.name for entry in folder.iterdir() if _FRAME_NAME.fullmatch(entry.name))
    if old:
        raise error(f"the PNG folder {str(folder)!r} already holds {len(old)} numbered frame(s) ({old[0]}, ...) of "
                    f"an earlier recording; write to a new folder, or move those frames away first")


class VideoWriter:
    """Write uint8 frames to a video with ``imageio`` when it is installed, else to numbered PNG files.

    A path ending in ``.mp4``, ``.mov`` or ``.gif`` is a video file. When ``imageio`` is not importable or
    cannot open that file (MP4 needs the ``imageio-ffmpeg`` package too), the frames go to the folder
    ``<stem>_frames`` next to it instead, as ``frame_00000.png``, ``frame_00001.png``, ..., and one warning
    says so. Any other path is taken as that PNG folder itself. ``pip install imageio[ffmpeg]`` gives MP4.
    A PNG folder that already holds numbered frames (``frame_<digits>.png``) is refused, so that the frames
    of two recordings never mix.

    Use it as a context manager, or call ``close``::

        with ns.VideoWriter("run.mp4", fps=30) as video:
            for _ in range(100):
                sim.step()
                video.add(camera.render(refresh=True)["rgb"][0])
    """

    def __init__(self, path, fps: int = 30) -> None:
        """Open the output.

        Parameters
        ----------
        path : str or os.PathLike
            Video file or PNG folder (see the class docstring). Missing parent folders of a PNG folder are
            created.
        fps : int
            Frames per second of a video file; must be positive.

        Raises
        ------
        InvalidArgumentError
            When ``fps`` is not a positive number.
        CameraError
            When the PNG folder (``path``, or ``<stem>_frames`` for a video that falls back to PNG frames)
            already holds numbered frames; the message names the folder. Nothing is written.
        """
        from neuron_sim.errors import CameraError, InvalidArgumentError

        if isinstance(fps, bool) or not isinstance(fps, (int, float, np.integer, np.floating)) or not fps > 0:
            raise InvalidArgumentError(f"fps must be a positive number; got {fps!r}")
        target = pathlib.Path(path)
        self._writer = None
        self._size: tuple[int, ...] | None = None
        self._count = 0
        self._closed = False
        if target.suffix.lower() in _VIDEO_SUFFIXES:
            self._writer = _open_video(target, fps)
            if self._writer is None:
                folder = target.with_name(f"{target.stem}_frames")
                _refuse_old_frames(folder, CameraError)
                warnings.warn(f"could not write {target.name} (imageio with ffmpeg is not available); writing PNG "
                              f"frames to {folder} instead. pip install imageio[ffmpeg] to write video files",
                              stacklevel=2)
                target = folder
        if self._writer is None:
            _refuse_old_frames(target, CameraError)
            target.mkdir(parents=True, exist_ok=True)
        self._path = target

    @property
    def path(self) -> pathlib.Path:
        """The video file, or the folder of PNG files."""
        return self._path

    @property
    def count(self) -> int:
        """Number of frames added so far."""
        return self._count

    def add(self, frame) -> None:
        """Add one frame.

        Parameters
        ----------
        frame : array_like, uint8, shape (height, width, 3)
            Every frame of one writer has the same size.

        Raises
        ------
        InvalidTypeError
            When the frame is not ``uint8``.
        ShapeError
            For a wrong shape or a size that differs from the first frame.
        CameraError
            After ``close``.
        """
        from neuron_sim.errors import CameraError, InvalidTypeError, ShapeError

        if self._closed:
            raise CameraError("the video writer is closed")
        array = np.asarray(frame)
        if array.dtype != np.uint8:
            raise InvalidTypeError(f"frames must be uint8; got dtype {array.dtype}")
        if array.ndim != 3 or array.shape[2] != 3 or not array.shape[0] or not array.shape[1]:
            raise ShapeError(f"frames must have shape (height, width, 3); got {array.shape}")
        if self._size is None:
            self._size = array.shape
        elif array.shape != self._size:
            raise ShapeError(f"every frame must have shape {self._size}; got {array.shape}")
        if self._writer is not None:
            self._writer.append_data(np.ascontiguousarray(array))
        else:
            write_png(self._path / f"frame_{self._count:05d}.png", array)
        self._count += 1

    def close(self) -> pathlib.Path:
        """Finish the output and return what was written. Calling it again does nothing."""
        if not self._closed:
            self._closed = True
            if self._writer is not None:
                self._writer.close()
        return self._path

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        kind = "video" if self._writer is not None else "png"
        return f"VideoWriter({str(self._path)!r}, {kind}, frames={self._count})"


# ---------------------------------------------------------------------------------------------------------
# Debug preview

# Why MuJoCo's renderer cannot run in this process, once that is known. MuJoCo raises FatalError when it makes
# its render context without a current OpenGL context, and that failure leaves it unable to try again: the
# next attempt aborts the whole process. So the first failure is remembered and never retried.
_OPENGL_FAILURE: list[str] = []


def _opengl_problem(width: int, height: int) -> str | None:
    """Why no OpenGL context can be made for MuJoCo's renderer, or None when one can (as far as can be told).

    The GLFW backend (MuJoCo's default without ``MUJOCO_GL``) does not raise when it has no display: it
    leaves MuJoCo without a context, and MuJoCo then fails fatally. So that backend is probed here with an
    invisible window of the image size; the EGL and OSMesa backends raise by themselves.
    """
    if _OPENGL_FAILURE:
        return _OPENGL_FAILURE[0]
    context = getattr(loader.mujoco, "GLContext", None)
    if context is None:
        return "MuJoCo has no OpenGL backend (MUJOCO_GL disables it, or its dependencies are not installed)"
    if getattr(context, "__module__", "") != "mujoco.glfw":
        return None
    import glfw

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # glfw reports a missing display as a warning too
        if not glfw.init():
            return "GLFW cannot start (no display)"
        glfw.window_hint(glfw.VISIBLE, 0)
        window = glfw.create_window(int(width), int(height), "probe", None, None)
    if not window:
        return "GLFW cannot open a window (no display or no OpenGL driver)"
    glfw.destroy_window(window)
    return None


class Preview:
    """MuJoCo's own offscreen renderer, for debugging: draws one environment of a Sim with MuJoCo's visuals.

    It copies ``qpos`` (and the mocap poses) of one environment into a MuJoCo data object, runs MuJoCo's
    forward kinematics and draws it with lights, textures and shadows as MuJoCo shows them. It shows the rigid
    bodies of the model only: no particles, cloth or other deformables added by topic Options. It is
    independent of the engine's batch camera, so it can also be used to check that camera.

    It needs the MuJoCo model the Sim was built from (a file, MJCF text, a ``mujoco.MjModel`` or a Scene), and
    OpenGL. On a machine without a display, set the environment variable ``MUJOCO_GL=egl`` (GPU) or
    ``MUJOCO_GL=osmesa`` (software) before MuJoCo is imported. The image size may not exceed the model's
    offscreen buffer (640x480 by default; raise it with ``<visual><global offwidth=... offheight=.../>``).
    """

    def __init__(self, sim: Sim, *, width: int = 640, height: int = 480) -> None:
        """Create the renderer.

        Parameters
        ----------
        sim : Sim
            The simulation to draw; it must keep the MuJoCo model it was built from.
        width, height : int
            Image size in pixels; at most the model's offscreen buffer.

        Raises
        ------
        CameraError
            When the Sim has no MuJoCo model, or the image is larger than the model's offscreen buffer.
        DependencyError
            When the OpenGL context cannot be created.
        """
        from neuron_sim.errors import CameraError, DependencyError

        mjm = sim.mjmodel
        if mjm is None:
            raise CameraError("preview needs the MuJoCo model; build the Sim from a file, MJCF text, "
                              "a mujoco.MjModel or a Scene")
        mj = loader.mujoco
        self._sim = sim
        self._mjm = mjm
        self._renderer = None
        self._data = mj.MjData(mjm)
        remedy = ("on a machine without a display set MUJOCO_GL=egl or MUJOCO_GL=osmesa before MuJoCo is "
                  "imported")
        offscreen = mjm.vis.global_
        if int(width) > int(offscreen.offwidth) or int(height) > int(offscreen.offheight):
            raise CameraError(f"preview image {int(width)}x{int(height)} does not fit the model's offscreen "
                              f"buffer ({int(offscreen.offwidth)}x{int(offscreen.offheight)}); make it smaller "
                              f'or set <visual><global offwidth="{int(width)}" offheight="{int(height)}"/>'
                              "</visual> in the model")
        problem = _opengl_problem(int(width), int(height))
        if problem is not None:
            raise DependencyError(f"could not create an OpenGL context for the preview ({problem}); {remedy}")
        try:
            self._renderer = mj.Renderer(mjm, int(height), int(width))
        except ValueError as error:
            raise CameraError(f"preview image {int(width)}x{int(height)} does not fit the model's offscreen "
                              f"buffer ({error}); make it smaller or set "
                              f'<visual><global offwidth="{int(width)}" offheight="{int(height)}"/></visual> '
                              "in the model") from None
        except Exception as error:  # noqa: BLE001 - every OpenGL setup failure has the same remedy
            _OPENGL_FAILURE.append(str(error))
            raise DependencyError(f"could not create an OpenGL context for the preview ({error}); {remedy}") \
                from error

    def render(self, env: int = 0, camera: str | int | None = None) -> np.ndarray:
        """Draw environment ``env`` and return the image.

        Parameters
        ----------
        env : int
            Environment to draw.
        camera : str or int, optional
            Camera name or id; default MuJoCo's free camera.

        Returns
        -------
        numpy.ndarray, uint8, shape (height, width, 3)

        Raises
        ------
        UnknownNameError
            For an unknown camera name.
        OutOfRangeError
            For a camera id outside the model, or a wrong ``env``.
        CameraError
            After ``close``, or when the Sim's state does not match the MuJoCo model.
        """
        from neuron_sim.errors import CameraError, OutOfRangeError, UnknownNameError

        if self._renderer is None:
            raise CameraError("the preview is closed")
        sim, mjm, data = self._sim, self._mjm, self._data
        ids = sim._env_ids([env])
        if isinstance(camera, str):
            if camera not in model_names(sim._model, "camera") or not camera:
                raise UnknownNameError(_unknown_camera(sim, camera))
            view = camera
        elif camera is None:
            view = -1
        else:
            view = int(camera)
            if not -1 <= view < int(mjm.ncam):
                raise OutOfRangeError(f"camera id {view} out of range; the model has {int(mjm.ncam)} cameras")
        fields = ("qpos", "mocap_pos", "mocap_quat") if int(mjm.nmocap) else ("qpos",)
        state = sim.read(*fields, env_ids=ids)
        qpos = np.asarray(state["qpos"][0], dtype=np.float64)
        if qpos.shape != data.qpos.shape:
            raise CameraError(f"the Sim has {qpos.shape[0]} qpos values but the MuJoCo model has {int(mjm.nq)}")
        data.qpos[:] = qpos
        if int(mjm.nmocap):
            data.mocap_pos[:] = np.asarray(state["mocap_pos"][0], dtype=np.float64)
            data.mocap_quat[:] = np.asarray(state["mocap_quat"][0], dtype=np.float64)
        mj = loader.mujoco
        mj.mj_forward(mjm, data)
        self._renderer.update_scene(data, camera=view)
        return np.array(self._renderer.render(), dtype=np.uint8)

    def close(self) -> None:
        """Release the OpenGL context. Calling it again does nothing."""
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.close()

    def __enter__(self) -> Preview:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def preview(sim: Sim, *, env: int = 0, camera: str | int | None = None, width: int = 640,
            height: int = 480) -> np.ndarray:
    """One image of environment ``env`` drawn by MuJoCo's own renderer; see :class:`Preview` for what it shows
    and needs (OpenGL; ``MUJOCO_GL=egl`` or ``osmesa`` without a display).

    Parameters
    ----------
    sim : Sim
        The simulation to draw; it must keep the MuJoCo model it was built from (a file, MJCF text, a
        ``mujoco.MjModel`` or a Scene).
    env : int
        Environment to draw.
    camera : str or int, optional
        Camera name or id of the model; default MuJoCo's free camera.
    width, height : int
        Image size in pixels; at most the model's offscreen buffer (640x480 unless the model raises it).

    Returns
    -------
    numpy.ndarray, uint8, shape (height, width, 3)
        The image.

    Raises
    ------
    CameraError
        The Sim has no MuJoCo model, the image is larger than the model's offscreen buffer, or the Sim's
        state does not match the MuJoCo model.
    DependencyError
        No OpenGL context could be created.
    UnknownNameError
        ``camera`` names no camera of the model.
    OutOfRangeError
        ``camera`` is an id outside the model, or ``env`` is not an environment of the Sim.
    """
    with Preview(sim, width=width, height=height) as view:
        return view.render(env, camera)
