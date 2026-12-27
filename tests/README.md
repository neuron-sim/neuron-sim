# Tests

This folder holds the tests of `neuron_sim`. Most of them need only NumPy and MuJoCo. Some need the NKI
toolchain, and some need a Trainium device.

## Installing for each level

Run from the root of the repository.

| Command | Lets you run |
|---|---|
| `pip install -e ".[test]"` | the tests without a marker, on any machine |
| `pip install -e ".[test,simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com` | also the `simulator` tests (Linux) |
| `pip install -e ".[test,trn]" --extra-index-url https://pip.repos.neuron.amazonaws.com` | also the `compiled` tests (Linux) and, on a Trainium instance, the `chip` tests |

The toolchain packages (`nki`, `neuronx-cc`, `nrtpy`) come from the AWS Neuron package index, so the
`--extra-index-url` is needed. `docs/install.md` explains the install in full.
`python -m neuron_sim.ops.toolchain` shows what is installed and what each level still needs.

## How the tests are organised

```
tests/
  README.md                          this file
  conftest.py                        options, skip rules and shared fixtures
  api/                               the public interfaces and the package as a whole
  <topic>/[<family>/]test_<unit>.py  one file per unit, in the same topic and family as the unit
  <topic>/[<family>/]<unit>/         a folder of files for a unit with many tests
  chip/<topic>/test_<unit>.py        tests that run on a Trainium device
  support/                           importable helpers; no test functions
    compiled.py                      compile a kernel for trn2 and run the compiled program without a device
    chip_rerun.py                    a unit's simulator tests run again with every kernel launch on a NeuronCore
    mujoco_reference/                the comparison with MuJoCo: reference states, segment table, checks
    contact/ sensors/ solver/        host forms and slot maps that only tests call (not operators of the package)
  assets/                            the measured tolerance tables (see assets/README.md)
```

- One unit of the package has one test file, or one folder when the unit has many tests.
- Shared code lives in `tests/support`. The test folders are packages, so a test file may also import a
  helper from the test file that defines it (`from tests.rigid.core.test_com_pos import ...`); a helper
  is never copied from one test file into another.
- The model files ship with the package (`neuron_sim/assets/models/`) and are found with
  `neuron_sim.assets`.

## The three markers

A marker says what a test needs beyond NumPy and MuJoCo.

| Marker | The test | Needs |
|---|---|---|
| (none) | checks the NumPy reference, host code or a comparison with MuJoCo | numpy, mujoco 4.1.0 |
| `simulator` | runs a kernel in the NKI simulator | nki 0.8.0 or newer from the Neuron index |
| `compiled` | compiles a kernel for trn2 and runs the compiled program in the compiler's simulation; no device | nki 0.8.0 and neuronx-cc 2.29 or newer from the Neuron index |
| `chip` | runs a kernel or a step on a NeuronCore | nki 0.8.0, neuronx-cc 2.29 and nrtpy 2.36 or newer from the Neuron index, a Trainium instance and `--chip` |

- `simulator` and `compiled` tests run when their toolchain is installed. Otherwise they are skipped,
  and the reason is printed.
- PyPI has placeholder packages named `nki`, `neuronx-cc` and `nrtpy`. A placeholder, or any toolchain
  package older than the version above, counts as not installed: the tests are skipped, and the reason
  names the package and where to get it.
- `chip` tests never run unless `--chip` is given. `--chip` on a machine without `/dev/neuron0` or
  without the toolchain is an error, not a skip.
- Every test under `tests/chip` gets the `chip` marker automatically. Other folders also mark some of
  their tests `chip`; `pytest --chip -m chip tests` and `tools/run_chip_suite.py` run them all.
- The fixtures `level` (simulator, compiled, chip) and `software_level` (simulator, compiled) run one
  test once per level, each run carrying its marker.
- A chip file that runs a unit's simulator tests on a NeuronCore says so in one line,
  `globals().update(rerun('tests.<topic>.<family>.test_<unit>'))`, with `rerun` from
  `tests/support/chip_rerun.py`. The unit's inputs, NumPy reference, checks and tolerances stay as they are; the
  NKI simulator is refused for the whole module, fixtures included, every launch goes to the core, and the
  module must launch a kernel of the unit's operator. A case passes only when a launch reached the core for it;
  compiled-level and reference cases are skipped with the reason, and `exclude=` names a test or a case left
  out, with the reason. A test the chip file adds itself (a check of its own, such as a launch count) puts its
  device work in `launched()`.
- The header of every run says which levels are on and which toolchain versions are installed.

## How to run each level

Run from the root of the repository.

| Command | Runs |
|---|---|
| `pytest -m "not simulator and not compiled"` | the tests without a marker; any machine with numpy and mujoco |
| `pytest -m "not compiled"` | the above plus the simulator tests |
| `pytest` | everything except the device tests |
| `pytest --chip -m chip` | the device tests only, on a Trainium instance |
| `pytest tests/<topic> -k <unit>` | one unit |
| `pytest -ra` | any of the above, with every skip and its reason listed |

## Comparison with MuJoCo

- The helpers are in `tests/support/mujoco_reference`. A test imports them in one line, for example
  `from tests.support.mujoco_reference import mjref, runner`.
- Importing `mjref` wraps every `mujoco.mj_*` function with a guard, so a test can require that the
  engine does not call MuJoCo while a segment runs (`mjref.blocked()`, or the fixture
  `mujoco_blocked`). `conftest.py` imports `mjref` first, before any engine module.
- Tolerances are never written in a test. They are read from `tests/assets` (fixtures `tolerances` and
  `tolerances_extra`, or `metrics.Tolerances.load()`). Set `NEURON_SIM_TEST_ASSETS` to use another
  folder.
- The tables were measured against MuJoCo 4.1.0, and the `test` extra pins that version. The package
  itself accepts any MuJoCo 4.1 release. With another version installed, `conftest.py` skips every test
  that uses the helpers or these fixtures and prints the reason.

## Fixtures in conftest.py

| Fixture | Gives |
|---|---|
| `level`, `software_level` | the execution level of the current run, as a string |
| `artifacts` | a function that returns a fresh empty folder, for compiler output |
| `mujoco_reference` | the reference modules by attribute, imported on first use |
| `mujoco_blocked` | `mjref.blocked`, the context manager that refuses MuJoCo calls |
| `tolerances`, `tolerances_extra` | the two tolerance tables as `metrics.Tolerances` |
| `tolerance_dir`, `models_dir` | the folder of the tolerance tables and the folder of the shipped models |

Tests marked `compiled` or `chip` are given the trn2 target and one logical core through the
environment (`NEURON_PLATFORM_TARGET_OVERRIDE=trn2`, `NEURON_LOGICAL_NC_CONFIG=1`).

## Environment variables

| Variable | What it does |
|---|---|
| `NEURON_SIM_TEST_ASSETS` | a folder to read the tolerance tables from instead of `tests/assets` |
| `NEURON_SIM_IMAGE` | optional: the path of a JSON file `{"target": ..., "versions": {...}}` that chip tests copy into their reports. Without it, the versions of the installed packages are used, and the target is the instance family in the machine's product name (`trn2` on a trn2.48xlarge). A chip test written for trn2 is skipped, with the reason, when the target is unknown or another one. A file that cannot be read skips the test, with the reason. |
| `NEURON_RT_VISIBLE_CORES` | the NeuronCore range a chip test may use. Some chip tests need it and are skipped without it. |
| `<NAME>_REPORT` | a path where one test writes a JSON report of what it measured. Each such test names its variable in its source. |

`tests/support/machine.py` reads `NEURON_SIM_IMAGE` and `NEURON_RT_VISIBLE_CORES` for the chip tests.
