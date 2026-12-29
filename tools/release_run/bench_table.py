"""Turn ``tools/bench`` JSON reports into one Markdown table per scene, plus an optional JSON copy.

Run from the repository root:

    python3 -B tools/release_run/bench_table.py --baseline results/cpu.json results/default.json \\
        results/fused.json --output results/table.md --json results/table.json
    python3 -B tools/release_run/bench_table.py fused-g2=results/fused-g2.json --output table.md

Each report argument is a path, or ``label=path``; the default label is the file stem. ``--baseline`` takes
a ``mujoco_cpu`` report of ``tools.bench.mujoco_baseline``; its row is labelled ``MuJoCo CPU`` and comes
first, and every other row gets the ratio of its best eligible rate to the baseline's (see below).

Per scene, the rows are the configurations and the columns are the environment counts found in any report
of that scene. A cell is the recorded rate in environment steps per second, ``-`` when the report has no
such run and ``error`` when the run failed; a rate whose run was flagged is marked ``(flagged)``, and one whose
run does not carry its diagnostics ``(unknown)``. After the counts come the peak rate and its environment
count (every run), the best eligible rate and its count, the ratio to the baseline, the check (environments
and steps), the largest position and velocity differences of the check records with whether every state
stayed finite, and the reasons a speed setting was dropped (``route.settings_ignored``). Under the tables: the
environment of each report and every error record.

A run is eligible when its own diagnostics say its state stayed sound: for an engine run, ``flags_set`` was read
and holds no ``BAD_STATE`` and ``nonfinite_envs`` (when recorded) is 0; for a baseline run, ``nonfinite_envs`` is
0. A run without them is ``unknown`` and not eligible. The ratio is the best eligible rate of the row divided by
the best eligible rate of the baseline, and it is given only when ``ratio_status`` is ``ok``: both have an
eligible run and the row's check ran and stayed finite. Otherwise ``vs_baseline`` is null and ``ratio_status``
says why. The check is a separate run of a few environments, not the timed run, so it does not by itself
make a timed run eligible.

A file that is missing or unreadable is listed under "Not available" and skipped. The exit status is 0
when at least one report or the baseline was read, and 2 when nothing was read. Standard library only.
"""

import argparse
import json
import math
from pathlib import Path

__all__ = ["BASELINE_LABEL", "build_parser", "collect", "label_of", "load_report", "main", "render"]

BASELINE_LABEL = "MuJoCo CPU"
# Report kinds the table understands, and the schema version it reads.
KINDS = ("neuron_sim", "mujoco_cpu")
SCHEMA = 1
# Keys of a report's environment copied into the table.
ENVIRONMENT_KEYS = ("utc", "host", "cpu_count", "load_average", "packages")
# Command-line arguments of a report that describe its configuration, with the value that means "default".
SETTING_DEFAULTS = (
    ("fused", False), ("substeps", 1), ("steps_per_call", 1), ("cores", None), ("envs_per_partition", 1),
    ("convergence_exit", False), ("balance_engines", False), ("dense_inertia", False),
    ("matrix_engine_hessian", False), ("threads", None), ("chunk_steps", None), ("hold_steps", 1),
)


def load_report(path):
    """Read one ``tools/bench`` report and return it as a dict.

    Raises OSError when the file cannot be read and ValueError when it is not JSON, not an object, not of
    schema 1, or not of a known kind (``neuron_sim`` or ``mujoco_cpu``).
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        report = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from None
    if not isinstance(report, dict):
        raise ValueError("not a JSON object")
    if report.get("schema") != SCHEMA:
        raise ValueError(f"schema {report.get('schema')!r}, expected {SCHEMA}")
    if report.get("kind") not in KINDS:
        raise ValueError(f"kind {report.get('kind')!r}, expected one of {', '.join(KINDS)}")
    for key in ("runs", "checks"):
        if not isinstance(report.get(key, []), list):
            raise ValueError(f"{key!r} is not a list")
    return report


def label_of(text):
    """Split a report argument into ``(label, path)``.

    ``"fused=results/fused.json"`` gives ``("fused", "results/fused.json")``. Without a label, or when the
    text before the first ``=`` is empty or holds a path separator, the label is the file stem:
    ``"results/fused.json"`` gives ``("fused", "results/fused.json")``.
    """
    text = str(text)
    label, sep, path = text.partition("=")
    if sep and label.strip() and path and "/" not in label and "\\" not in label:
        return label.strip(), path
    return Path(text).stem, text


def _number(value):
    """``value`` as a float when it is a finite number (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _device(report):
    if report["kind"] == "mujoco_cpu":
        return "cpu"
    arguments = report.get("arguments") or {}
    if arguments.get("device"):
        return arguments["device"]
    for record in report.get("runs", []):
        if isinstance(record, dict) and record.get("device"):
            return record["device"]
    return None


def _settings(report):
    """The settings of a report's command line that differ from the default, as short text."""
    arguments = report.get("arguments") or {}
    parts = []
    for key, default in SETTING_DEFAULTS:
        if key not in arguments or arguments[key] == default:
            continue
        value = arguments[key]
        parts.append(key if value is True else f"{key}={value}")
    return ", ".join(parts)


def _ignored(record):
    """The ``route.settings_ignored`` reasons of a run record, as a list of strings."""
    route = record.get("route")
    if not isinstance(route, dict):
        return []
    reasons = route.get("settings_ignored")
    if reasons is None:
        return []
    if isinstance(reasons, (list, tuple)):
        return [str(reason) for reason in reasons if reason is not None]
    if isinstance(reasons, dict):
        return [f"{key}: {value}" for key, value in reasons.items()]
    return [str(reasons)]


def _nenv(record):
    value = record.get("nenv")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# The run states of :func:`run_state`, and the reasons a ratio is withheld (``ratio_status``).
CLEAN, FLAGGED, UNKNOWN = "clean", "flagged", "unknown"
RATIO_OK = "ok"
RATIO_BASELINE = "baseline"
RATIO_NO_BASELINE = "no baseline"
RATIO_BASELINE_NOT_ELIGIBLE = "baseline has no eligible run"
RATIO_NOT_ELIGIBLE = "no eligible run"
RATIO_CHECK_FAILED = "check failed"
RATIO_CHECK_NOT_RUN = "check not run"
RATIO_CHECK_UNKNOWN = "check finite unknown"


def _count(value):
    """``value`` when it is a whole number >= 0 (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def run_state(record, kind):
    """Whether a successful run's own diagnostics say its state stayed sound: ``clean``, ``flagged`` or ``unknown``.

    ``kind`` is the report kind. A ``mujoco_cpu`` run is flagged when ``nonfinite_envs`` > 0. A ``neuron_sim`` run
    is flagged when ``flags_set`` counts ``BAD_STATE`` or ``nonfinite_envs`` > 0; it is unknown when ``flags_set``
    was not read, or when ``nonfinite_envs`` is present but not a count (older reports do not have it, and
    ``BAD_STATE`` covers a non-finite state on the engine). Flagged wins over unknown.
    """
    present = "nonfinite_envs" in record
    nonfinite = _count(record.get("nonfinite_envs"))
    if nonfinite:
        return FLAGGED
    if kind == "mujoco_cpu":
        return CLEAN if nonfinite == 0 else UNKNOWN
    flags = record.get("flags_set")
    bad = _count(flags.get("BAD_STATE", 0)) if isinstance(flags, dict) else None
    if bad:
        return FLAGGED
    if bad is None or (present and nonfinite is None):
        return UNKNOWN
    return CLEAN


def _largest(records, key):
    """The largest ``key`` of the check records; None when a record holds no finite value for it."""
    values = [_number(record.get(key)) for record in records]
    if not values or any(value is None for value in values):
        return None
    return max(values)


def _check(records, failed):
    """Summary of the check records of one scene, or None when there are none.

    ``records`` are the successful ones; ``failed`` is the number that raised. ``finite`` is True when every
    successful record says so, False when one says it is not, and None (unknown) otherwise. ``status`` is
    ``passed`` (every check ran and stayed finite), ``failed`` (one raised or did not stay finite) or ``unknown``.
    ``nenv`` and ``steps`` are the environments and steps of the check, which are not the timed run's.
    """
    if not records and not failed:
        return None
    values = [record.get("finite") for record in records]
    finite = False if False in values else (True if values and all(value is True for value in values) else None)
    status = "failed" if failed or finite is False else ("passed" if finite else "unknown")
    return {
        "nenv": max((_nenv(record) or 0 for record in records), default=None),
        "steps": max((_count(record.get("steps")) or 0 for record in records), default=None),
        "qpos_max_abs_error": _largest(records, "qpos_max_abs_error"),
        "qvel_max_abs_error": _largest(records, "qvel_max_abs_error"),
        "finite": finite,
        "status": status,
    }


def _fastest(measured):
    """``(rate, nenv)`` of the highest rate (the smaller count on a tie), or ``(None, None)``."""
    return max(measured, key=lambda item: (item[0], -item[1])) if measured else (None, None)


def _row(label, report, scene, columns):
    """The table row of one report for one scene."""
    runs = [r for r in report.get("runs", []) if isinstance(r, dict) and r.get("scene") == scene]
    checks = [r for r in report.get("checks", []) if isinstance(r, dict) and r.get("scene") == scene]
    rates = {str(nenv): None for nenv in columns}
    states = {str(nenv): None for nenv in columns}
    eligible = []
    errors = []
    ignored = []
    for record in runs:
        nenv = _nenv(record)
        if "error" in record:
            errors.append({"kind": "run", "nenv": nenv, "error": str(record["error"])})
            continue
        for reason in _ignored(record):
            if reason not in ignored:
                ignored.append(reason)
        rate = _number(record.get("env_steps_per_s"))
        if nenv is None or rate is None:
            continue
        state = run_state(record, report["kind"])
        if state == CLEAN:
            eligible.append((rate, nenv))
        previous = rates.get(str(nenv))
        if previous is None or rate > previous:
            rates[str(nenv)], states[str(nenv)] = rate, state
    for record in checks:
        if "error" in record:
            errors.append({"kind": "check", "nenv": _nenv(record), "error": str(record["error"])})
    best, best_nenv = _fastest([(rate, int(nenv)) for nenv, rate in rates.items() if rate is not None])
    eligible_best, eligible_nenv = _fastest(eligible)
    failed_checks = sum(1 for record in checks if "error" in record)
    return {
        "label": label,
        "rates": rates,
        "states": states,
        "best": best,
        "best_nenv": best_nenv,
        "eligible_best": eligible_best,
        "eligible_nenv": eligible_nenv,
        "vs_baseline": None,
        "ratio_status": None,
        "check": _check([record for record in checks if "error" not in record], failed_checks),
        "ignored": ignored,
        "errors": errors,
    }


def _ratio_status(row, base, is_baseline):
    """Why ``row`` has no ratio to the baseline whose best eligible rate is ``base``; ``ok`` when it has one."""
    if is_baseline:
        return RATIO_BASELINE if row["eligible_best"] is not None else RATIO_NOT_ELIGIBLE
    if base is None:
        return RATIO_BASELINE_NOT_ELIGIBLE
    if row["eligible_best"] is None:
        return RATIO_NOT_ELIGIBLE
    check = row["check"]
    if check is None:
        return RATIO_CHECK_NOT_RUN
    if check["status"] == "failed":
        return RATIO_CHECK_FAILED
    if check["status"] != "passed":
        return RATIO_CHECK_UNKNOWN
    return RATIO_OK


def _scenes(report):
    names = []
    for key in ("runs", "checks"):
        for record in report.get(key, []):
            if isinstance(record, dict) and isinstance(record.get("scene"), str) and record["scene"] not in names:
                names.append(record["scene"])
    return names


def _unique(label, taken):
    if label not in taken:
        return label
    index = 2
    while f"{label} ({index})" in taken:
        index += 1
    return f"{label} ({index})"


def collect(reports, baseline=None):
    """Read the reports and return the table as a dict (the JSON written by ``--json``).

    ``reports`` is a sequence of report arguments (``path`` or ``label=path``); ``baseline`` is the path of a
    ``mujoco_cpu`` report, or None. A file that cannot be read goes into ``missing`` with the reason. Two
    reports with the same label get `` (2)``, `` (3)`` ... appended.

    Keys: ``schema`` (1), ``kind`` (``bench_table``), ``baseline`` (its label, or None), ``configs`` (label,
    path, kind, device, settings, baseline flag, in row order), ``scenes`` (per scene: ``nenv``, the sorted
    environment counts, and ``rows``, each with ``label``, ``rates`` and ``states`` (:func:`run_state` of the
    fastest run at that count) keyed by the count as text, ``best`` and ``best_nenv`` (the peak of every run),
    ``eligible_best`` and ``eligible_nenv`` (the fastest eligible run), ``vs_baseline`` (null unless
    ``ratio_status`` is ``ok`` or ``baseline``), ``ratio_status``, ``check``, ``ignored`` and ``errors``),
    ``environments`` (per label) and ``missing`` (label, path, reason).
    """
    loaded = []
    missing = []
    baseline_label = None
    if baseline is not None:
        try:
            report = load_report(baseline)
            if report["kind"] != "mujoco_cpu":
                raise ValueError(f"the baseline must be a mujoco_cpu report, not {report['kind']}")
        except (OSError, ValueError) as error:
            missing.append({"label": BASELINE_LABEL, "path": str(baseline), "reason": _reason(error)})
        else:
            baseline_label = BASELINE_LABEL
            loaded.append((BASELINE_LABEL, str(baseline), report, True))
    taken = {label for label, *_ in loaded}
    for argument in reports:
        label, path = label_of(argument)
        label = _unique(label, taken | {item["label"] for item in missing})
        try:
            report = load_report(path)
        except (OSError, ValueError) as error:
            missing.append({"label": label, "path": path, "reason": _reason(error)})
            continue
        taken.add(label)
        loaded.append((label, path, report, False))

    scene_names = []
    for _, _, report, _ in loaded:
        for name in _scenes(report):
            if name not in scene_names:
                scene_names.append(name)

    scenes = {}
    for name in scene_names:
        columns = set()
        for _, _, report, _ in loaded:
            for record in report.get("runs", []):
                if isinstance(record, dict) and record.get("scene") == name and _nenv(record) is not None:
                    columns.add(_nenv(record))
        columns = sorted(columns)
        rows = [_row(label, report, name, columns) for label, _, report, _ in loaded if name in _scenes(report)]
        base = next((row["eligible_best"] for row in rows if row["label"] == baseline_label), None)
        base = base if base is not None and base > 0 else None
        for row in rows:
            if baseline_label is None:
                row["ratio_status"] = RATIO_NO_BASELINE
                continue
            row["ratio_status"] = _ratio_status(row, base, row["label"] == baseline_label)
            if row["ratio_status"] in (RATIO_OK, RATIO_BASELINE) and base is not None:
                row["vs_baseline"] = row["eligible_best"] / base
        scenes[name] = {"nenv": columns, "rows": rows}

    configs = [{"label": label, "path": path, "kind": report["kind"], "device": _device(report),
                "settings": _settings(report), "baseline": is_baseline}
               for label, path, report, is_baseline in loaded]
    environments = {}
    for label, _, report, _ in loaded:
        environment = report.get("environment") or {}
        environments[label] = {key: environment.get(key) for key in ENVIRONMENT_KEYS}
    return {"schema": 1, "kind": "bench_table", "baseline": baseline_label, "configs": configs, "scenes": scenes,
            "environments": environments, "missing": missing}


def _reason(error):
    if isinstance(error, FileNotFoundError):
        return "file not found"
    if isinstance(error, OSError):
        return f"cannot read: {error.strerror or error}"
    return str(error)


def _cell(text):
    """Text safe inside a Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _rate(value):
    if value is None:
        return "-"
    return f"{value:,.0f}" if value >= 10 else f"{value:.2f}"


def _error_value(value):
    return "n/a" if value is None else f"{value:.3g}"


def _check_cell(check, row):
    if check is None:
        return "-" if row["ratio_status"] == RATIO_BASELINE else "not run"
    if check["nenv"] is None:
        return "error"
    return f"{check['nenv']} envs x {check['steps']} steps"


def _finite_cell(check):
    if check is None:
        return "-"
    return {True: "yes", False: "no"}.get(check["finite"], "unknown")


def _ratio_cell(row):
    if row["vs_baseline"] is not None:
        return f"{row['vs_baseline']:.3g}x"
    return f"withheld: {row['ratio_status'] or 'unknown'}"


def _table(scene, has_baseline):
    columns = scene["nenv"]
    header = ["Configuration", *(str(nenv) for nenv in columns), "peak", "nenv of peak", "best eligible",
              "nenv of best eligible"]
    if has_baseline:
        header.append(f"vs {BASELINE_LABEL}")
    header += ["check", "qpos max error", "qvel max error", "finite", "settings ignored"]
    align = ["---"] + ["---:"] * (len(header) - 6) + ["---"] * 5
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for row in scene["rows"]:
        failed = {error["nenv"] for error in row["errors"] if error["kind"] == "run"}
        states = row.get("states") or {}
        cells = [_cell(row["label"])]
        for nenv in columns:
            rate = row["rates"].get(str(nenv))
            if rate is None:
                cells.append("error" if nenv in failed else "-")
                continue
            state = states.get(str(nenv))
            cells.append(_rate(rate) + ("" if state == CLEAN else f" ({state or UNKNOWN})"))
        cells += [_rate(row["best"]), "-" if row["best_nenv"] is None else str(row["best_nenv"]),
                  _rate(row["eligible_best"]), "-" if row["eligible_nenv"] is None else str(row["eligible_nenv"])]
        if has_baseline:
            cells.append(_ratio_cell(row))
        check = row["check"]
        cells.append(_check_cell(check, row))
        if check is None:
            cells += ["-", "-"]
        else:
            cells += [_error_value(check["qpos_max_abs_error"]), _error_value(check["qvel_max_abs_error"])]
        cells.append(_finite_cell(check))
        cells.append(_cell("; ".join(row["ignored"])) if row["ignored"] else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _environment_lines(label, environment):
    packages = environment.get("packages") or {}
    installed = ", ".join(f"{name} {version}" for name, version in packages.items() if version is not None)
    load = environment.get("load_average")
    load = "-" if not load else ", ".join(f"{value:.2f}" if _number(value) is not None else "-" for value in load)
    return [
        f"### {label}",
        "",
        f"- utc: {environment.get('utc') or '-'}",
        f"- host: {environment.get('host') or '-'}",
        f"- cpu_count: {environment.get('cpu_count') if environment.get('cpu_count') is not None else '-'}",
        f"- load_average: {load}",
        f"- packages: {installed or '-'}",
        "",
    ]


def render(table):
    """Return the Markdown text of a table made by :func:`collect`."""
    has_baseline = table.get("baseline") is not None
    lines = ["# Benchmark table", ""]
    lines.append("Rates are environment steps per second over the recorded window. `-`: no such run; "
                 "`error`: the run failed (see Errors). `(flagged)`: the run raised `BAD_STATE` or ended with a "
                 "non-finite environment; `(unknown)`: the report does not carry the run's diagnostics.")
    lines.append("")
    lines.append("Peak is the highest rate of any run. Best eligible is the highest rate of a run that is neither "
                 "flagged nor unknown. The check is a separate run of a few environments next to MuJoCo in double "
                 "precision (its environments and steps are given), not the timed run.")
    if has_baseline:
        lines.append("")
        lines.append(f"The ratio column is the best eligible rate of the row divided by the best eligible rate of "
                     f"{BASELINE_LABEL}. It is withheld, with the reason, when either has no eligible run or the "
                     f"row's check failed, did not run or does not say whether its state stayed finite.")
    lines.append("")

    lines += ["## Configurations", ""]
    if table["configs"]:
        lines += ["| Configuration | Kind | Device | Settings | Report |", "|---|---|---|---|---|"]
        for config in table["configs"]:
            lines.append(f"| {_cell(config['label'])} | {config['kind']} | {config['device'] or '-'} | "
                         f"{_cell(config['settings'] or 'default')} | {_cell(config['path'])} |")
    else:
        lines.append("No report was read.")
    lines.append("")

    for name, scene in table["scenes"].items():
        lines += [f"## {name}", ""]
        lines += _table(scene, has_baseline)
        lines.append("")

    lines += ["## Environments", ""]
    if table["environments"]:
        for label, environment in table["environments"].items():
            lines += _environment_lines(label, environment)
    else:
        lines += ["None.", ""]

    lines += ["## Errors", ""]
    errors = [(row["label"], name, error) for name, scene in table["scenes"].items()
              for row in scene["rows"] for error in row["errors"]]
    if errors:
        for label, name, error in errors:
            where = "" if error["nenv"] is None else f" nenv {error['nenv']}"
            lines.append(f"- {label}, {name}{where}, {error['kind']}: {error['error']}")
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Not available", ""]
    if table["missing"]:
        for item in table["missing"]:
            lines.append(f"- {item['label']}: {item['path']} ({item['reason']})")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def build_parser():
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python3 -B tools/release_run/bench_table.py",
        description="Make one Markdown table per scene from tools/bench JSON reports.")
    parser.add_argument("reports", nargs="*", metavar="REPORT",
                        help="a tools/bench JSON report, as PATH or LABEL=PATH (default label: the file stem)")
    parser.add_argument("--baseline", metavar="CPU.json", default=None,
                        help=f"a mujoco_cpu report; its row is labelled {BASELINE_LABEL} and comes first")
    parser.add_argument("--output", required=True, metavar="FILE.md", help="where to write the Markdown table")
    parser.add_argument("--json", metavar="FILE.json", default=None, help="also write the table as JSON")
    return parser


def main(argv=None):
    """Write the table; return 0 when anything was read, else 2."""
    args = build_parser().parse_args(argv)
    table = collect(args.reports, args.baseline)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(table), encoding="utf-8")
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    read = len(table["configs"])
    print(f"bench table: {read} report(s) read, {len(table['missing'])} not available, "
          f"{len(table['scenes'])} scene(s); wrote {output}")
    return 0 if read else 2


if __name__ == "__main__":
    raise SystemExit(main())
