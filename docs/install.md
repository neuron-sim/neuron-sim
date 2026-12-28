# Installing neuron_sim

neuron_sim runs the same simulation on three devices. You choose one with `device=` when you build a `Sim`:

- `"cpu"` (also `"reference"`): the reference device, the NumPy reference on the host. Needs only NumPy and
  MuJoCo. Runs anywhere Python runs.
- `"simulator"`: the NKI kernels in the NKI simulator, on a CPU. Needs the `nki` package.
- `"trainium"` (also `"trn"`): the NKI kernels on a NeuronCore of a Trainium instance. Needs `nki`,
  `neuronx-cc`, `nrtpy` and the Neuron driver and runtime.

## Where each device runs

| Device | Linux x86_64 | Linux aarch64 | macOS (Apple silicon) | Windows |
|---|---|---|---|---|
| `cpu` | yes | yes | yes | yes |
| `simulator` | yes | yes, with nki 0.8.1 or newer | no: use a Linux container | only inside WSL2 |
| `trainium` | on a Trainium instance | no | no | no |

## Requirements

- Python 3.12 or newer. The `simulator` and `trainium` devices need Python 3.12, 3.13 or 3.14: the Neuron
  toolchain packages are built for these three versions.
- NumPy 2.2 or newer.
- MuJoCo 4.1 (any 4.1.x). MuJoCo compiles the model files.
- For non-convex meshes: SciPy (the `mesh` extra).

## Install from PyPI

```bash
pip install neuron-sim            # the cpu (reference) device
pip install "neuron-sim[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com
pip install "neuron-sim[trn]" --extra-index-url https://pip.repos.neuron.amazonaws.com
```

## Install from a checkout

Run these commands in the root of the source tree (the folder that holds `pyproject.toml`).
A virtual environment keeps the install apart from the rest of the system:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install .            # the cpu (reference) device
pip install -e .         # the same, editable: changes to the source take effect without a reinstall
```

The extras add what the other devices and features need:

| Extra | Adds | For |
|---|---|---|
| `simulator` | `nki>=0.8.0` | `device="simulator"` |
| `trn` | `nki>=0.8.0`, `neuronx-cc>=2.29`, `nrtpy>=2.36` | `device="trainium"` |
| `mesh` | `scipy` | non-convex mesh support |
| `test` | `pytest`, `execnet`, `mujoco==4.1.0`, `scipy` | running the test suite |
| `docs` | `mkdocs`, `mkdocs-material`, `mkdocstrings[python]`, `mkdocstrings-python` | building the documentation site |

Extras combine: `pip install ".[simulator,mesh]"`.

## Optional packages

A few features need a package beyond the base install. Without it, the rest of the engine works:

| Package | Used by | Without it |
|---|---|---|
| `scipy` (the `mesh` extra) | `ns.contact.Options(nonconvex=True)`, which splits non-convex meshes into convex pieces | `ns.Sim(...)` or `scene.build(...)` with that option stops with `ns.errors.DependencyError` that names the `mesh` extra |
| `imageio`, with `imageio-ffmpeg` for MP4 and MOV | `ns.VideoWriter` and `camera.stop_recording` writing `.mp4`, `.mov` or `.gif` files | the frames go to a folder of numbered PNG files, with a warning |
| `trimesh` | `scene.add_deformable(..., mesh=...)` with a surface mesh other than OBJ or STL | `ns.errors.DependencyError` that names the package |
| `tetgen` or `pytetwild` | `scene.add_deformable("fem" or "pbd", ..., tetrahedralizer="tetgen")` or `tetrahedralizer="tetwild"` | `ns.errors.DependencyError` that names the package; the default `tetrahedralizer="voxel"` needs neither |
| an OpenGL library (EGL or OSMesa without a display) | `ns.preview`, MuJoCo's own renderer | `ns.errors.DependencyError` that says to set `MUJOCO_GL` |

`pip install scipy "imageio[ffmpeg]" trimesh` installs the three main Python packages; add `tetgen` or
`pytetwild` for the matching tetrahedralizer. The
[FAQ](faq.md#what-do-the-first-errors-mean) quotes each message.

## The NKI simulator

The toolchain packages come from the AWS Neuron package index, not from PyPI. Add that index to the install:

```bash
pip install ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com
```

Why the extra index is needed:

- PyPI holds placeholder packages with the same names (`nki`, `neuronx-cc`, `nrtpy`). They contain no
  toolchain.
- The extras ask for a minimum version (for example `nki>=0.8.0`). The placeholders are older than these
  minimums, so pip never picks them.
- With `--extra-index-url`, pip looks at both indexes and takes the highest version that fits. That is
  always the real package from the Neuron index.
- Without the extra index, pip finds no version that fits and stops with an error such as
  `No matching distribution found for nki>=0.8.0`. Add the index and run the command again.

## uv

`pyproject.toml` has a `[tool.uv]` section. It tells uv to take `nki`, `neuronx-cc` and `nrtpy` from the
Neuron index only, never from PyPI. In a checkout:

```bash
uv sync --extra simulator      # or: --extra trn, --extra test, --extra mesh
```

`uv pip install` takes the same `--extra-index-url` option as pip. uv searches an extra index before PyPI, so
the three toolchain packages come from the Neuron index:

```bash
uv pip install ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com
```

## A Trainium instance

1. Start the instance from the AWS Neuron Deep Learning AMI. It comes with the Neuron driver, the runtime
   library and the Neuron tools.
2. Create a virtual environment with Python 3.12 or newer, in the root of the source tree:

   ```bash
   python3.12 -m venv .venv
   . .venv/bin/activate
   ```

3. Install the package with the `trn` extra:

   ```bash
   pip install ".[trn]" --extra-index-url https://pip.repos.neuron.amazonaws.com
   ```

4. Check the install (next section) with `--require trainium`.

## Check the install

```bash
python -m neuron_sim.ops.toolchain
```

This prints the versions of Python, NumPy, MuJoCo, SciPy and the toolchain packages. For each toolchain
package it shows the minimum version and any problem. It then says, for each device, `ready` or why not.

Options:

- `--json`: the same facts as JSON, for scripts and bug reports.
- `--require <device>`: exit with status 1 when the device is not ready, and print the reasons and the
  install command that fixes them. `<device>` is `reference`, `simulator` or `trainium`; this command does not
  take the names `cpu` and `trn`.

The report names the cpu device `reference`, so `--require reference` is the check for `device="cpu"`. That
device needs no toolchain package, so the check passes wherever the command runs; it does not check the NumPy
and MuJoCo versions, which the report prints.

```bash
python -m neuron_sim.ops.toolchain --require simulator
python -m neuron_sim.ops.toolchain --require trainium
```

On a Trainium instance, `trainium` is ready only when the toolchain is usable and the device node
`/dev/neuron0` exists.

## Running the tests

The test suite lives in `tests/` of the source tree. Run it from the root of the checkout:

```bash
pip install -e ".[test]"
pytest
```

- The `test` extra pins MuJoCo 4.1.0. The tolerance tables in `tests/assets` were measured with that version.
  With any other MuJoCo installed, the comparisons with MuJoCo are skipped and the skip reason says why.
- Tests marked `simulator` or `compiled` run only when their toolchain is usable. Install it with the extra
  index:

  ```bash
  pip install -e ".[test,simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com
  ```

- Tests marked `chip` run only on a Trainium instance and only with `--chip`:

  ```bash
  pip install -e ".[test,trn]" --extra-index-url https://pip.repos.neuron.amazonaws.com
  pytest --chip -m chip tests
  ```

`tests/README.md` describes the markers, the environment variables and the fixtures.

## Troubleshooting

An error from a first script (an unknown device name, a missing optional package, an array of the wrong
shape): see [What do the first errors mean?](faq.md#what-do-the-first-errors-mean) in the FAQ.

**"WRONG PACKAGE", or a message that a toolchain package is a placeholder.**
pip installed the PyPI placeholder, usually through a plain `pip install nki`. Remove it and install from the
Neuron index:

```bash
pip uninstall -y nki neuronx-cc nrtpy
pip install ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com
```

`python -m neuron_sim.ops.toolchain` names every package that is a placeholder or too old.

**`ToolchainMissing` or `DeviceError` when the Sim is made or at its first step, on the `simulator` or `trainium` device.**
On a machine where the device cannot run, `sim.step()` (on `"simulator"`) or `ns.Sim(...)` and
`scene.build(...)` themselves (on `"trainium"`, which place the state on the device) stop with one of these:

- on `"simulator"`, at the first step, when nki cannot be imported:
  `ToolchainMissing: device="simulator" runs '<segment>' as NKI kernels, and the NKI toolchain cannot be imported on this machine ... Install: pip install ".[simulator]" ...`
- on `"trainium"`, when the machine has no Trainium device:
  `DeviceError: device="trainium" needs a Trainium instance (/dev/neuron0 not found); use device="simulator" or device="cpu" ...`
- on `"trainium"`, when the Neuron runtime package cannot be imported:
  `ToolchainMissing: device="trainium" runs the kernels through the Neuron runtime nrtpy, which cannot be imported ... Install: pip install ".[trn]" ...`
- on `"trainium"`, when the nrtpy installed is the empty placeholder from PyPI:
  `ToolchainMissing: device="trainium" runs the kernels through the Neuron runtime nrtpy, and the nrtpy installed is not the Neuron runtime. nrtpy 0.0.1 is installed, but ... Install: pip install ".[trn]" ...`
- on `"trainium"`, when nrtpy is installed but cannot open a NeuronCore (another process holds the cores, or
  the driver is not loaded): a `RuntimeError` that says so.

`ToolchainMissing` is a subclass of `ModuleNotFoundError` and is importable from `neuron_sim.ops`;
`DeviceError` is in `ns.errors` and is a `ValueError`. Each message names the check to run; it lists every
package that is missing, a placeholder or too old, and the command that installs it:

```bash
python -m neuron_sim.ops.toolchain --require simulator
python -m neuron_sim.ops.toolchain --require trainium
```

`ns.ops.run`, `ns.ops.build` and `ns.ops.launch` raise the same `ToolchainMissing` when the operator's kernel
needs a toolchain package that is missing, a placeholder or too old. The cpu device never raises it.

**nki does not install on Linux aarch64.**
nki 0.8.1 is the oldest release with aarch64 wheels. Make sure pip can see the Neuron index; it then picks
0.8.1 or newer.

**Simulator or compiled tests are all skipped.**
Their toolchain is not usable. The skip reason names the package and the fix. In CI, run
`python -m neuron_sim.ops.toolchain --require simulator` before the tests, so a broken install fails the job
instead of skipping every test.

**`--chip needs: ...`**
`pytest --chip` was run on a machine without a usable toolchain or without `/dev/neuron0`. Chip tests need a
Trainium instance and the `trn` extra.

**Some chip tests are skipped with "NEURON_RT_VISIBLE_CORES".**
These tests need to know which NeuronCores they may use. Set the variable to the core range, for example
`NEURON_RT_VISIBLE_CORES=0-3`, and run them again.

**Some chip tests are skipped with "this test is for trn2".**
These tests were written for trn2. They take the target from the product name of the instance
(`trn2.48xlarge` gives `trn2`). When the product name cannot be read, set `NEURON_SIM_IMAGE` to a JSON file
`{"target": "trn2", "versions": {...}}` (see `tests/README.md`).

**Comparisons with MuJoCo are skipped.**
The installed MuJoCo is not 4.1.0. Install the `test` extra, which pins it.
