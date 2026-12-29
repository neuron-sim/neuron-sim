# tools/release_run

The first CPU run and the chip day, one command each. Each script writes one results folder (default
`$HOME/neuron_sim-release-runs/<UTC stamp>-cpu` or `-chip`) with a log per step, `steps.tsv`, the JUnit files, a
triage report per test tier and a `summary.md` that is rewritten after every step.

The runbook of the chip day, with the list of items a run must confirm, is
[docs/chip-day.md](../../docs/chip-day.md).

```
bash tools/release_run/cpu_full.sh            # any Linux machine with Python 3.12 or newer
bash tools/release_run/chip_day.sh            # a Trainium instance; read the comment at the top of the script
```

Both scripts take `--results DIR`, `--python PY`, `--jobs N`, `--only a,b`, `--skip a,b`, `--from NAME` and
`--help`; `--help` lists the steps in order. Run every command from the repository root.

The Python tools here need Python 3.12 or newer, like the package. The scripts run them with `$PYTHON` before
the install step and with the virtual environment's Python after it (`rr_python` in `lib.sh`), never with
whatever `python3` the host has. `--from` resumes the steps that run something; the triage, `bench-table` and
`confirm` steps of an earlier run are redone by running the tool by hand on its folder (docs/chip-day.md, "How
to resume").

| File | What it does | Command |
|---|---|---|
| `cpu_full.sh` | Static checks, fresh venv, cpu tier, examples, triage | `bash tools/release_run/cpu_full.sh` |
| `chip_day.sh` | First G=2 test, simulator and chip tiers, speed, path tracer | `bash tools/release_run/chip_day.sh` |
| `lib.sh` | Step runner both scripts source: results folder, logs, steps | `. tools/release_run/lib.sh` |
| `summary.py` | `summary.md` and `summary.json` of a results folder | `python3 -B tools/release_run/summary.py R` |
| `junit.py` | Reads pytest JUnit XML into records with node ids | `from tools.release_run import junit` |
| `triage.py` | Failures by area, exception, `neuron_sim/` frame | `python3 -B tools/release_run/triage.py J.xml --output T.md` |
| `marker_audit.py` | Tests that need a level marker and lack it | `python3 -B tools/release_run/marker_audit.py` |
| `marker_audit_allow/README.md` | Format of the audit allow lists | read it |
| `marker_audit_allow/*.txt` | Reviewed audit findings, each with a reason | read by `marker_audit.py` |
| `nodeids.py` | Checks that a node id names an existing test | `python3 -B tools/release_run/nodeids.py ID` |
| `confirm.py` | Checks, renders and reports the confirm items | `python3 -B tools/release_run/confirm.py check` |
| `confirm/README.md` | Format of the confirm items | read it |
| `confirm/*.json` | Items a run must confirm, with their tests | read by `confirm.py` |
| `chip_suite.py` | Serial chip suite, JUnit per shard | `python -m tools.release_run.chip_suite --journals D` |
| `bench_table.py` | One speed table per scene from bench reports | `python3 -B tools/release_run/bench_table.py ...` |
| `pathtrace_timing.py` | Path tracer frame times and images | `python -m tools.release_run.pathtrace_timing ...` |
| `__init__.py` | Makes the folder a package for `python -m` | - |
| `README.md` | This file | - |

More of each command:

- `cpu_full.sh [--editable] [--with-simulator]`: `--with-simulator` also installs the NKI simulator and the compiler
  and runs the simulator tier (a CPU machine is enough). Knobs: `TEST_TIMEOUT`, `SIM_TIMEOUT`, `NEURON_PINS`.
- `chip_day.sh [--quick]`: `--quick` measures speed at 1024 environments only. Knobs (`CORES`, `G2_NODE`,
  `BENCH_*`, `PT_*`, `PRICE_PER_HOUR`, ...) are listed by `--help`.
- `triage.py JUNIT... --output FILE.md [--json FILE.json] [--failed-list FILE.txt] [--chip-journals DIR]
  [--require-pass]`; rerun the failures with `python -m pytest $(cat failed-cpu.txt)`.
- `confirm.py check`, `confirm.py render --write docs/chip-day.md`, `confirm.py status --junit DIR --output FILE.md`;
  `status` counts a test case only for items of the tier of its JUnit file (see `confirm/README.md`).
- `chip_suite.py --journals DIR -- [pytest args]`: the folder must be new or empty.
- `bench_table.py --baseline cpu.json REPORT... --output table.md [--json table.json]`; missing reports are listed
  under "Not available". The ratio compares the fastest eligible runs (no `BAD_STATE`, no non-finite
  environment) and is withheld, with `ratio_status`, when a side has none or the check did not pass;
  `summary.py` repeats it and never recomputes it.
- `pathtrace_timing.py --device cpu|simulator|trainium [--spp 1,4,16] [--nenv 1,8] [--resident off|on|both]
  [--images DIR] --output FILE.json`.

The tests of this folder are in `tests/tools/release_run/`.
