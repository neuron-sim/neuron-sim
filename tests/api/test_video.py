"""PNG files, the video writer and MuJoCo's preview renderer."""

import re
import struct
import sys
import warnings
import zlib

import mujoco
import numpy as np
import pytest

from neuron_sim import errors
from neuron_sim.camera import Preview, VideoWriter, preview, write_png
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim

XML = """<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 .1" rgba=".3 .6 .3 1"/>
    <body name="crate" pos="0 0 .2">
      <freejoint/>
      <geom name="crate" type="box" size=".2 .2 .2" rgba=".9 .2 .1 1"/>
    </body>
    <body name="rig" mocap="true" pos="0 0 2">
      <camera name="eye" fovy="60" resolution="32 24"/>
    </body>
  </worldbody>
</mujoco>"""

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunks(data):
    """Every chunk of a PNG file as (tag, body), checking the signature and each CRC."""
    assert data[:8] == SIGNATURE
    chunks, at = [], 8
    while at < len(data):
        length, = struct.unpack(">I", data[at:at + 4])
        tag = data[at + 4:at + 8]
        body = data[at + 8:at + 8 + length]
        crc, = struct.unpack(">I", data[at + 8 + length:at + 12 + length])
        assert crc == zlib.crc32(tag + body) & 0xFFFFFFFF, tag
        chunks.append((tag, body))
        at += 12 + length
    assert at == len(data)
    return chunks


def _frames(count, height=24, width=32, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (count, height, width, 3), dtype=np.uint8)


# ----------------------------------------------------------------------------------------------- PNG


@pytest.mark.parametrize("shape, colour", [((5, 7, 3), 2), ((6, 4), 0)], ids=["rgb", "gray"])
def test_write_png_layout(tmp_path, shape, colour):
    image = np.random.default_rng(3).integers(0, 256, shape, dtype=np.uint8)
    path = tmp_path / "image.png"
    assert write_png(path, image) is None
    chunks = _chunks(path.read_bytes())
    assert [tag for tag, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    width, height, depth, kind, compression, filtering, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (width, height) == (shape[1], shape[0])
    assert (depth, kind, compression, filtering, interlace) == (8, colour, 0, 0, 0)
    assert chunks[2][1] == b""
    channels = 3 if colour == 2 else 1
    rows = np.frombuffer(zlib.decompress(chunks[1][1]), dtype=np.uint8).reshape(height, 1 + width * channels)
    assert np.all(rows[:, 0] == 0)
    np.testing.assert_array_equal(rows[:, 1:].reshape(shape), image)


def test_write_png_accepts_non_contiguous_images(tmp_path):
    image = _frames(1, 8, 10)[0][:, ::2]
    write_png(tmp_path / "strided.png", image)
    rows = np.frombuffer(zlib.decompress(_chunks((tmp_path / "strided.png").read_bytes())[1][1]), dtype=np.uint8)
    np.testing.assert_array_equal(rows.reshape(8, 1 + 5 * 3)[:, 1:].reshape(8, 5, 3), image)


def test_write_png_rejects_bad_images(tmp_path):
    with pytest.raises(errors.InvalidTypeError):
        write_png(tmp_path / "a.png", np.zeros((4, 4, 3), dtype=np.float32))
    with pytest.raises(errors.ShapeError):
        write_png(tmp_path / "b.png", np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(errors.ShapeError):
        write_png(tmp_path / "c.png", np.zeros((0, 4, 3), dtype=np.uint8))
    assert not list(tmp_path.iterdir())


# ----------------------------------------------------------------------------------------------- VideoWriter


@pytest.mark.parametrize("name", ["clip.mp4", "clip.gif", "clip.MOV"])
def test_video_writer_falls_back_to_png_frames(tmp_path, monkeypatch, name):
    monkeypatch.setitem(sys.modules, "imageio", None)
    frames = _frames(4)
    with pytest.warns(UserWarning, match="clip_frames"):
        writer = VideoWriter(tmp_path / name, fps=10)
    with writer:
        for frame in frames:
            writer.add(frame)
        assert writer.count == 4
    assert writer.path == tmp_path / "clip_frames"
    assert writer.close() == tmp_path / "clip_frames"
    assert sorted(path.name for path in writer.path.iterdir()) == [f"frame_{k:05d}.png" for k in range(4)]
    write_png(tmp_path / "third.png", frames[2])
    assert (writer.path / "frame_00002.png").read_bytes() == (tmp_path / "third.png").read_bytes()


def test_video_writer_folder_path_writes_png_without_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with VideoWriter(tmp_path / "out" / "frames") as writer:
            writer.add(_frames(1)[0])
    assert writer.path == tmp_path / "out" / "frames"
    assert [path.name for path in writer.path.iterdir()] == ["frame_00000.png"]


def test_video_writer_rejects_bad_frames(tmp_path):
    writer = VideoWriter(tmp_path / "frames")
    writer.add(_frames(1)[0])
    with pytest.raises(errors.ShapeError, match="every frame"):
        writer.add(_frames(1, 12, 16)[0])
    with pytest.raises(errors.ShapeError):
        writer.add(np.zeros((24, 32), dtype=np.uint8))
    with pytest.raises(errors.InvalidTypeError):
        writer.add(np.zeros((24, 32, 3), dtype=np.float32))
    assert writer.count == 1
    writer.close()
    with pytest.raises(errors.CameraError, match="closed"):
        writer.add(_frames(1)[0])


@pytest.mark.parametrize("fps", [0, -1, "30", True, float("nan")])
def test_video_writer_rejects_bad_fps(tmp_path, fps):
    with pytest.raises(errors.InvalidArgumentError):
        VideoWriter(tmp_path / "frames", fps=fps)


def test_video_writer_writes_mp4(tmp_path):
    imageio = pytest.importorskip("imageio")
    pytest.importorskip("imageio_ffmpeg")
    frames = _frames(5)
    with VideoWriter(tmp_path / "clip.mp4", fps=10) as writer:
        for frame in frames:
            writer.add(frame)
    assert writer.path == tmp_path / "clip.mp4"
    assert writer.path.is_file() and writer.path.stat().st_size > 0
    assert not (tmp_path / "clip_frames").exists()
    reader = imageio.v2.get_reader(str(writer.path))
    try:
        decoded = [np.asarray(frame) for frame in reader]
    finally:
        reader.close()
    assert len(decoded) == 5
    assert decoded[0].shape == (24, 32, 3)


# ----------------------------------------------------------------------------------------------- Preview


def test_preview_needs_the_mujoco_model():
    sim = Sim(loader.put_model(mujoco.MjModel.from_xml_string(XML)))
    assert sim.mjmodel is None
    with pytest.raises(errors.CameraError, match="MuJoCo model"):
        Preview(sim)
    with pytest.raises(errors.CameraError, match="MuJoCo model"):
        preview(sim)


def _open_preview(sim, **size):
    try:
        return Preview(sim, **size)
    except errors.DependencyError as error:
        pytest.skip(f"no OpenGL context: {error}")


def test_preview_renders_an_environment():
    sim = Sim(XML, nenv=2)
    sim.write(env_ids=[1], qpos=np.array([[0.5, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]], dtype=sim.dtype))
    with _open_preview(sim) as view:
        free = view.render(env=1)
        assert free.dtype == np.uint8 and free.shape == (480, 640, 3)
        assert free.any()
        assert not np.array_equal(free, view.render(env=0))
        through = view.render(env=0, camera="eye")
        assert through.shape == (480, 640, 3)
        np.testing.assert_array_equal(through, view.render(env=0, camera=0))
        with pytest.raises(errors.UnknownNameError):
            view.render(camera="nope")
        with pytest.raises(errors.OutOfRangeError):
            view.render(camera=3)
        with pytest.raises(errors.OutOfRangeError):
            view.render(env=2)
    with pytest.raises(errors.CameraError, match="closed"):
        view.render()


def test_preview_function_and_buffer_limit():
    sim = Sim(XML)
    _open_preview(sim).close()
    image = preview(sim, width=320, height=240, camera="eye")
    assert image.dtype == np.uint8 and image.shape == (240, 320, 3)
    with pytest.raises(errors.CameraError, match="offwidth"):
        Preview(sim, width=4096, height=4096)


def _write(path, frames, **kwargs):
    with VideoWriter(path, **kwargs) as writer:
        for frame in frames:
            writer.add(frame)
    return writer


def test_video_writer_refuses_a_folder_with_numbered_frames(tmp_path):
    """Reusing a PNG folder for a shorter recording used to overwrite only its first frames and leave the old
    trailing ones, a mixed sequence. Now it is refused before anything is written, with the folder named."""
    first = _write(tmp_path / "frames", _frames(3))
    before = {path.name: path.read_bytes() for path in first.path.iterdir()}
    with pytest.raises(errors.CameraError, match=re.escape(str(tmp_path / "frames"))):
        VideoWriter(tmp_path / "frames")
    assert {path.name: path.read_bytes() for path in first.path.iterdir()} == before
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("kept")
    assert _write(tmp_path / "other", _frames(1)).count == 1   # a folder without numbered frames is fine
    assert sorted(path.name for path in (tmp_path / "other").iterdir()) == ["frame_00000.png", "notes.txt"]


def test_video_writer_refuses_a_used_fallback_folder(tmp_path, monkeypatch):
    """The ``<stem>_frames`` folder of a video that falls back to PNG frames is checked the same way."""
    monkeypatch.setitem(sys.modules, "imageio", None)
    with pytest.warns(UserWarning, match="clip_frames"):
        first = _write(tmp_path / "clip.mp4", _frames(3))
    before = {path.name: path.read_bytes() for path in first.path.iterdir()}
    with pytest.raises(errors.CameraError, match=re.escape(str(tmp_path / "clip_frames"))):
        VideoWriter(tmp_path / "clip.mp4")
    assert {path.name: path.read_bytes() for path in first.path.iterdir()} == before
