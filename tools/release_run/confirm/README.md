# Items a run must confirm

Each `*.json` file in this folder holds `{"items": [...]}`. An item names one behaviour, number, tolerance or
assumption that only a run can confirm, and the tests or the command whose run confirms it. The files are read in
name order; `docs/chip-day.md` shows them as tables, one per tier.

```json
{"id": "packed-kernel-outputs",
 "area": "runtime",
 "check": "Kernel outputs of a launch with two environments per partition read back to the right environments.",
 "tier": "chip",
 "nodes": ["tests/chip/contact/test_convex_mesh_pairs.py::test_asset_fields"],
 "command": null,
 "watch": "If it fails, every packed chip test fails with it; look at kernel_contract_checks._outputs first."}
```

| Key | Required | Value |
|---|---|---|
| `id` | yes | kebab-case (`a-z`, `0-9`, words joined by `-`), unique across every file |
| `area` | yes | a `neuron_sim/` folder (`rigid`, ...) or `api`, `speed`, `examples`, `tools`, `docs`, `release` |
| `check` | yes | one plain sentence, on one line: what a run shows when it passes |
| `tier` | yes | `cpu`, `simulator`, `compiled`, `chip` or `manual`; a node under `tests/chip/` needs `chip` |
| `nodes` | no | pytest node ids: `path`, `path::function`, `path::Class::function`; `[param]` if one case matters |
| `command` | no | a shell command for what no test covers (benchmark, example to look at, docs build), else `null` |
| `watch` | no | one sentence: what to look at first when it fails |

Every item has at least one node id or a command; a `manual` item has a command. A `cpu`, `simulator`,
`compiled` or `chip` item has at least one node id: an item confirmed only by its command has tier `manual`.
Text must not hold machine paths, IP addresses, product names or wording the release check refuses
(`tools/check_release.py`).

## Commands

```bash
python3 -B tools/release_run/confirm.py check                  # schema, ids, node ids resolve, wording
python3 -B tools/release_run/confirm.py render --write docs/chip-day.md   # refresh the list in the runbook
python3 -B tools/release_run/confirm.py status --junit RESULTS/junit RESULTS/chip/journals \
    --output RESULTS/confirm-status.md --json RESULTS/confirm-status.json
```

- `check` resolves every node id against the source tree without importing anything
  (`tools/release_run/nodeids.py`). A node id is written as pytest reports it: a path relative to the repository
  root with single `/` and no `./` or surrounding spaces; any other spelling is a problem, because `status` finds
  a node's cases by its literal file part and the chip tier by its `tests/chip/` prefix. A `[param]` whose ids cannot be computed statically prints a
  `PARAM-UNCHECKED` line; that is not a problem. It ends with `CONFIRM-CHECK items=<n> problems=<p>
  unchecked=<u>` and exits 1 when there is a problem.
- `render --check-doc docs/chip-day.md` exits 1 when the list in the runbook is stale.
- `status` marks every item from the JUnit files of a run. A test case belongs to a node id when its id is the
  node id or starts with the node id followed by `[` or `::`; a node id that names a parameter (`test_f[a]`)
  matches only the case with exactly that id, since a later `[` is part of another case's parameter text
  (`test_f[a][b]`). A collection error of the node's file counts as a failure. Only cases from a JUnit file of the item's tier count:

  | JUnit file | Tier of its cases | Confirms items of tier |
  |---|---|---|
  | `cpu.xml`, `examples.xml` | cpu | `cpu` |
  | `simulator.xml` | simulator | `simulator`, `compiled` |
  | `first-g2.xml`, any `.xml` in a `journals/` folder | chip | `chip` |
  | any other name | unknown | every tier (listed in the report) |

  | Status | Meaning |
  |---|---|
  | `failed` | a matching case failed or errored, or the node's file did not collect |
  | `not run` | no JUnit file of the item's tier was read, or no matching case was found |
  | `skipped` | every matching case was skipped |
  | `partial` | some matching cases passed; others were skipped, or a node id had no matching case |
  | `passed` | every node id has matching cases, and every one passed |
  | `manual` | tier `manual`: run the command by hand |
