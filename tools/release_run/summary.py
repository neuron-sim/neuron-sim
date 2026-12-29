"""Write summary.md and summary.json for one results folder of cpu_full.sh or chip_day.sh.

    python3 -B tools/release_run/summary.py RESULTS

The step runner (tools/release_run/lib.sh) calls this after every step, so the summary is current even when a
run stops half way. It uses the standard library only and never imports neuron_sim.

It reads, when they exist: run.env, steps.tsv, every triage-<tier>.json, bench/table.json, every pathtrace/*.json
whose kind is ``pathtrace_timing``, confirm-status.json and toolchain.json. Every input is optional. An input that
is missing or cannot be read is listed under "Not available" and never stops the summary.

summary.json holds the same facts as summary.md: ``{"schema": 1, "kind": "summary", ...}``.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

SCHEMA = 1
STEPS_HEADER = ('index', 'name', 'policy', 'status', 'exit', 'start_utc', 'seconds', 'log', 'note')
TOP_CAUSES = 5
# What to send back after a run: the files and folders of the results folder, in this order. The virtual
# environment is left out on purpose; it is large and can be rebuilt.
SEND_BACK = (
    'run.env', 'steps.tsv', 'summary.md', 'summary.json', 'logs', 'junit', 'chip/journals',
    'triage-*.md', 'triage-*.json', 'failed-*.txt', 'toolchain.json', 'pip-freeze.txt', 'neuron-ls.txt',
    'marker-audit.json', 'quickstart', 'bench/*.json', 'bench/table.md', 'pathtrace',
    'confirm-status.md', 'confirm-status.json',
)
TIER_COUNTS = ('tests', 'passed', 'failed', 'error', 'skipped', 'xfailed')


# --- small readers -----------------------------------------------------------------------------------------------

def read_env(path):
    """Return the ``key=value`` lines of ``path`` as a dict.

    Blank lines, lines that start with ``#`` and lines without ``=`` are ignored. When a key appears twice, the
    last line wins (the step runner appends keys such as ``finished_utc``). Raises OSError when the file cannot
    be read and ValueError when it is not text.
    """
    facts = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        facts[key.strip()] = value.strip()
    return facts


def read_steps(path):
    """Return the rows of a steps.tsv file as a list of dicts keyed by :data:`STEPS_HEADER`.

    The first line must be the header row. Short rows are padded with empty strings and extra cells are
    dropped. Raises OSError when the file cannot be read and ValueError when it is not text or its header is not
    the expected one.
    """
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    if not lines or tuple(lines[0].split('\t')) != STEPS_HEADER:
        raise ValueError('the first line is not the steps.tsv header')
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = line.split('\t')
        cells = (cells + [''] * len(STEPS_HEADER))[:len(STEPS_HEADER)]
        rows.append(dict(zip(STEPS_HEADER, cells, strict=True)))
    return rows


def _read_json(path):
    """The JSON object in ``path``. Raises OSError or ValueError (bad text, bad JSON, not an object)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('the file does not hold a JSON object')
    return data


def _reason(error):
    """A short reason for a missing or unreadable input."""
    if isinstance(error, FileNotFoundError):
        return 'missing'
    text = str(error).strip().splitlines()[0] if str(error).strip() else ''
    return f'{type(error).__name__}: {text}' if text else type(error).__name__


def _number(value):
    """``value`` as a finite float, or None (booleans, text and NaN give None)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _count(value):
    """``value`` as a non-negative int, or 0."""
    number = _number(value)
    return int(number) if number is not None and number >= 0 else 0


def _text(value, default=''):
    """``value`` as a one-line string; None gives ``default``."""
    if value is None:
        return default
    return ' '.join(str(value).split())


def _list(value):
    return value if isinstance(value, list) else []


def _dict(value):
    return value if isinstance(value, dict) else {}


# --- facts of each input -----------------------------------------------------------------------------------------

def _run_facts(env):
    dirty = {'0': 'no', '1': 'yes'}.get(env.get('dirty', ''), env.get('dirty') or 'unknown')
    finished = env.get('finished_utc')
    return {
        'kind': env.get('kind', 'unknown'),
        'commit': env.get('commit', 'unknown'),
        'dirty': dirty,
        'host': env.get('host', 'unknown'),
        'python': env.get('python', 'unknown'),
        'root': env.get('root', 'unknown'),
        'started': env.get('started_utc', 'unknown'),
        'finished': finished or datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'state': 'finished' if finished else 'running',
        'load_before_baseline': env.get('load_before_baseline'),
    }


def _stopped_at(steps):
    """The name of the step the run stopped at: the last step that ran, when it failed with policy stop."""
    ran = [row for row in steps if row.get('status') != 'skipped']
    if ran and ran[-1].get('status') == 'failed' and ran[-1].get('policy') == 'stop':
        return ran[-1].get('name')
    return None


def _tier_facts(path, data):
    tier = path.stem[len('triage-'):] or path.stem
    totals = _dict(data.get('totals'))
    causes = []
    for cause in _list(data.get('causes'))[:TOP_CAUSES]:
        cause = _dict(cause)
        causes.append({
            'count': _count(cause.get('count')),
            'type': _text(cause.get('type'), 'Unknown'),
            'frame': _text(cause.get('frame'), '(none)'),
            'message': _text(cause.get('message')),
            'examples': [_text(item) for item in _list(cause.get('examples'))[:3]],
        })
    facts = {'tier': tier, 'file': path.name}
    facts.update({key: _count(totals.get(key)) for key in TIER_COUNTS})
    # Tests of a crashed chip shard or of an unreadable JUnit file are not in the counts: say so next to them.
    facts['crashed_shards'] = len(_list(data.get('crashed_shards')))
    facts['unreadable'] = len(_list(data.get('unreadable')))
    facts['causes'] = causes
    return facts


# ratio_status values of bench_table.py under which a row's vs_baseline is a ratio.
RATIO_GIVEN = ('ok', 'baseline')


def _speed_facts(data):
    """Per scene: the peak and best eligible env-steps/s of each configuration and its ratio to the baseline.

    The ratio is the table's ``vs_baseline``, taken only when its ``ratio_status`` says it was given; it is never
    recomputed here from two rates, since the table withholds it when a run was flagged or the check failed.
    """
    baseline = data.get('baseline')
    baseline = baseline if isinstance(baseline, str) else None
    base_labels = {'MuJoCo CPU', baseline} - {None}
    scenes = []
    for scene, entry in sorted(_dict(data.get('scenes')).items()):
        rows = [row for row in _list(_dict(entry).get('rows')) if isinstance(row, dict)]
        out = []
        for row in rows:
            status = row.get('ratio_status')
            status = status if isinstance(status, str) and status else 'not given by the table'
            ratio = _number(row.get('vs_baseline')) if status in RATIO_GIVEN else None
            check = _dict(row.get('check'))
            out.append({
                'label': _text(row.get('label'), '?'),
                'best': _number(row.get('best')),
                'best_nenv': row.get('best_nenv') if isinstance(row.get('best_nenv'), (int, str)) else None,
                'eligible_best': _number(row.get('eligible_best')),
                'eligible_nenv': row.get('eligible_nenv') if isinstance(row.get('eligible_nenv'), int) else None,
                'vs_baseline': ratio,
                'ratio_status': status,
                'check': (_text(check.get('status'), 'unknown') if row.get('check') is not None
                          else '-' if status == 'baseline' else 'not run'),
                'baseline': row.get('label') in base_labels,
            })
        scenes.append({'scene': str(scene), 'rows': out})
    return {'baseline': baseline, 'scenes': scenes}


def _resident(value):
    """The ``resident`` choice of a path tracer run as text: pathtrace_timing writes a bool (on/off)."""
    if isinstance(value, bool):
        return 'on' if value else 'off'
    return _text(value, '?')


def _pathtrace_runs(path, data):
    runs = []
    for run in _list(data.get('runs')):
        if not isinstance(run, dict):
            continue
        runs.append({
            'file': path.name,
            'device': _text(run.get('device'), '?'),
            'scene': _text(run.get('scene'), '?'),
            'nenv': run.get('nenv') if isinstance(run.get('nenv'), int) else None,
            'spp': run.get('spp') if isinstance(run.get('spp'), int) else None,
            'resident': _resident(run.get('resident')),
            'first_frame_s': _number(run.get('first_frame_s')),
            'mean_frame_s': _number(run.get('mean_frame_s')),
            'samples_per_s': _number(run.get('samples_per_s')),
            'error': _text(run.get('error')) or None,
        })
    return runs


def _confirm_facts(data):
    counts = {str(key): _count(value) for key, value in _dict(data.get('counts')).items()}
    total = counts.pop('total', None)        # confirm.py status adds the total to the per-status counts
    items = [item for item in _list(data.get('items')) if isinstance(item, dict)]
    if not counts:
        for item in items:
            status = _text(item.get('status'), 'unknown')
            counts[status] = counts.get(status, 0) + 1
    failed = [{
        'id': _text(item.get('id'), '?'),
        'tier': _text(item.get('tier'), '?'),
        'failed': [_text(node) for node in _list(item.get('failed'))],
    } for item in items if item.get('status') == 'failed']
    if total is None:
        total = sum(counts.values())
    return {'counts': counts, 'total': total, 'failed': failed}


def _toolchain_facts(data):
    devices = {str(key): _text(value) for key, value in _dict(data.get('devices')).items()}
    if not devices:
        raise ValueError('no "devices" entry')
    return {'python': _text(data.get('python')) or None, 'devices': devices}


def _send_back(root):
    found = []
    for pattern in SEND_BACK:
        for path in sorted(root.glob(pattern)):
            name = path.relative_to(root).as_posix() + ('/' if path.is_dir() else '')
            if name not in found:
                found.append(name)
    for name in ('summary.md', 'summary.json'):          # written right after the facts are collected
        if name not in found:
            found.append(name)
    return found


def collect(results):
    """Read every input of the results folder ``results`` and return the facts of the summary as a dict.

    Never raises for a missing or bad input: each one is listed in ``missing`` as ``{"input", "reason"}``.
    """
    root = Path(results)
    missing = []
    facts = {
        'schema': SCHEMA, 'kind': 'summary', 'results': str(root),
        'run': None, 'steps': [], 'stopped_at': None, 'tiers': [], 'speed': None, 'pathtrace': [],
        'confirm': None, 'toolchain': None, 'send_back': [], 'missing': missing,
    }

    def attempt(name, action):
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - a bad input must never stop the summary
            missing.append({'input': name, 'reason': _reason(error)})
            return None

    env = attempt('run.env', lambda: read_env(root / 'run.env'))
    facts['run'] = _run_facts(env or {})
    steps = attempt('steps.tsv', lambda: read_steps(root / 'steps.tsv'))
    if steps is not None:
        facts['steps'] = steps
        facts['stopped_at'] = _stopped_at(steps)

    triage_files = sorted(root.glob('triage-*.json'))
    for path in triage_files:
        tier = attempt(path.name, lambda path=path: _tier_facts(path, _read_json(path)))
        if tier is not None:
            facts['tiers'].append(tier)
    if not triage_files:
        missing.append({'input': 'triage-*.json', 'reason': 'missing'})

    facts['speed'] = attempt('bench/table.json', lambda: _speed_facts(_read_json(root / 'bench' / 'table.json')))

    timing = 0
    for path in sorted((root / 'pathtrace').glob('*.json')):
        data = attempt(f'pathtrace/{path.name}', lambda path=path: _read_json(path))
        if data is None or data.get('kind') != 'pathtrace_timing':
            continue
        timing += 1
        runs = attempt(f'pathtrace/{path.name}', lambda path=path, data=data: _pathtrace_runs(path, data))
        facts['pathtrace'].extend(runs or [])
    if timing == 0:
        missing.append({'input': 'pathtrace/*.json (kind pathtrace_timing)', 'reason': 'missing'})

    facts['confirm'] = attempt('confirm-status.json', lambda: _confirm_facts(_read_json(root / 'confirm-status.json')))
    facts['toolchain'] = attempt('toolchain.json', lambda: _toolchain_facts(_read_json(root / 'toolchain.json')))
    facts['send_back'] = attempt('results folder listing', lambda: _send_back(root)) or []
    return facts


# --- Markdown ----------------------------------------------------------------------------------------------------

def _cell(value):
    """``value`` as one Markdown table cell: one line, pipes escaped, ``-`` for nothing."""
    text = _text(value)
    return text.replace('|', '\\|') if text else '-'


def _table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    lines += ['| ' + ' | '.join(_cell(value) for value in row) + ' |' for row in rows]
    return lines


def _rate(value):
    value = _number(value)
    return '-' if value is None else f'{value:,.0f}'


def _seconds(value):
    value = _number(value)
    return '-' if value is None else f'{value:.3f}'


def _ratio(value):
    value = _number(value)
    return '-' if value is None else f'{value:.2f}x'


def _section_run(facts):
    run = _dict(facts.get('run'))
    lines = ['## Run', '']
    for key in ('kind', 'commit', 'dirty', 'host', 'python', 'started', 'finished'):
        lines.append(f'- {key}: {_cell(run.get(key))}')
    if run.get('state') == 'running':
        lines.append('- state: running (no finish time recorded yet; "finished" is the time of this summary)')
    if run.get('load_before_baseline') is not None:
        lines.append(f'- load before the CPU baseline: {_cell(run.get("load_before_baseline"))}')
    lines.append(f'- results folder: {_cell(facts.get("results"))}')
    return lines


def _section_steps(facts):
    steps = _list(facts.get('steps'))
    lines = ['## Steps', '']
    if not steps:
        return lines + ['No step recorded.']
    rows = [(row.get('index'), row.get('name'), row.get('status'), row.get('exit'), row.get('seconds'),
             row.get('log'), row.get('note')) for row in map(_dict, steps)]
    lines += _table(('index', 'name', 'status', 'exit', 'seconds', 'log', 'note'), rows)
    if facts.get('stopped_at'):
        lines += ['', f'The run stopped at step {facts["stopped_at"]}.']
    return lines


def _section_tiers(facts):
    tiers = [_dict(tier) for tier in _list(facts.get('tiers'))]
    lines = ['## Tests per tier', '']
    if not tiers:
        return lines + ['No triage report.']
    rows = [(tier.get('tier'), tier.get('tests'), tier.get('passed'), tier.get('failed'), tier.get('error'),
             tier.get('skipped')) for tier in tiers]
    lines += _table(('tier', 'tests', 'passed', 'failed', 'errors', 'skipped'), rows)
    for tier in tiers:
        crashed, unreadable = _count(tier.get('crashed_shards')), _count(tier.get('unreadable'))
        if crashed or unreadable:
            lines += ['', f'{tier.get("tier")} tier: {crashed} crashed shard(s) and {unreadable} unreadable JUnit '
                          f'file(s); their tests are not in the counts above (triage-{tier.get("tier")}.md).']
    for tier in tiers:
        causes = _list(tier.get('causes'))
        if not causes:
            continue
        lines += ['', f'Top causes, {tier.get("tier")} tier (details in triage-{tier.get("tier")}.md):', '']
        rows = [(cause.get('count'), cause.get('type'), cause.get('frame'), cause.get('message'),
                 ', '.join(cause.get('examples') or ())) for cause in map(_dict, causes)]
        lines += _table(('count', 'type', 'first frame', 'message', 'examples'), rows)
    return lines


def _section_speed(facts):
    speed = facts.get('speed')
    lines = ['## Speed', '']
    if not speed:
        return lines + ['No speed table (bench/table.json).']
    scenes = _list(_dict(speed).get('scenes'))
    if not scenes:
        return lines + ['The speed table has no scene.']
    lines.append('Peak and best eligible env-steps/s of each configuration; full table in bench/table.md. A run '
                 'is eligible when its own diagnostics show no BAD_STATE and no non-finite environment; the ratio '
                 'compares best eligible rates and is withheld, with the reason, when a side has no eligible run or '
                 'the check did not pass.')
    for scene in map(_dict, scenes):
        rows = []
        for row in map(_dict, _list(scene.get('rows'))):
            ratio = _number(row.get('vs_baseline'))
            rows.append((_text(row.get('label'), '?') + (' (baseline)' if row.get('baseline') else ''),
                         _rate(row.get('best')), row.get('best_nenv'), _rate(row.get('eligible_best')),
                         row.get('eligible_nenv'),
                         _ratio(ratio) if ratio is not None else f'withheld: {_text(row.get("ratio_status"), "?")}',
                         _text(row.get('check'), 'not run')))
        lines += ['', f'### {scene.get("scene")}', '']
        lines += _table(('configuration', 'peak env-steps/s', 'nenv of peak', 'best eligible env-steps/s',
                         'nenv of best eligible', 'vs baseline', 'check'), rows)
    return lines


def _section_pathtrace(facts):
    runs = [_dict(run) for run in _list(facts.get('pathtrace'))]
    lines = ['## Path tracer', '']
    if not runs:
        return lines + ['No path tracer timing.']
    rows = [(run.get('device'), run.get('scene'), run.get('nenv'), run.get('spp'), run.get('resident'),
             _seconds(run.get('first_frame_s')), _seconds(run.get('mean_frame_s')), _rate(run.get('samples_per_s')),
             run.get('error')) for run in runs]
    lines += _table(('device', 'scene', 'nenv', 'spp', 'resident', 'first frame s', 'mean frame s', 'samples/s',
                     'error'), rows)
    return lines


def _section_confirm(facts):
    confirm = facts.get('confirm')
    lines = ['## Items a run must confirm', '']
    if not confirm:
        return lines + ['No confirm status (confirm-status.json).']
    counts = _dict(_dict(confirm).get('counts'))
    total = _dict(confirm).get('total')
    lines.append('Counts: ' + (', '.join(f'{status} {count}' for status, count in sorted(counts.items())) or 'none')
                 + (f' (total {total})' if total is not None else '') + '. Details in confirm-status.md.')
    failed = _list(_dict(confirm).get('failed'))
    if failed:
        lines += ['', 'Failed items:', '']
        lines += _table(('item', 'tier', 'failing tests'),
                        [(item.get('id'), item.get('tier'), ', '.join(item.get('failed') or ()))
                         for item in map(_dict, failed)])
    return lines


def _section_toolchain(facts):
    toolchain = facts.get('toolchain')
    lines = ['## Toolchain', '']
    if not toolchain:
        return lines + ['No toolchain report (toolchain.json).']
    for device, state in _dict(_dict(toolchain).get('devices')).items():
        lines.append(f'- device {device}: {_cell(state)}')
    return lines


def _section_send_back(facts):
    lines = ['## What to send back', '']
    names = _list(facts.get('send_back'))
    if not names:
        return lines + ['Nothing yet.']
    return lines + [f'- {name}' for name in names]


def _section_missing(facts):
    lines = ['## Not available', '']
    missing = [_dict(item) for item in _list(facts.get('missing'))]
    if not missing:
        return lines + ['Every input was read.']
    return lines + [f'- {_cell(item.get("input"))}: {_cell(item.get("reason"))}' for item in missing]


SECTIONS = (_section_run, _section_steps, _section_tiers, _section_speed, _section_pathtrace, _section_confirm,
            _section_toolchain, _section_send_back, _section_missing)


def render(facts):
    """Return summary.md for the facts of :func:`collect` (a missing or odd entry renders as "none")."""
    facts = _dict(facts)
    run = _dict(facts.get('run'))
    lines = [f'# Run summary: {_text(run.get("kind"), "unknown")}', '']
    for section in SECTIONS:
        try:
            lines += section(facts)
        except Exception as error:  # noqa: BLE001 - one odd entry must not lose the rest of the summary
            lines += [f'(this section could not be written: {type(error).__name__}: {_text(error)})']
        lines.append('')
    return '\n'.join(lines)


# --- command line ------------------------------------------------------------------------------------------------

def _write(path, text):
    """Write ``text`` to ``path`` through a temporary file, so a reader never sees half a file."""
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(text, encoding='utf-8')
    os.replace(temporary, path)


def main(argv=None):
    """Write summary.md and summary.json into the results folder. Returns 0, 1 when writing fails, 2 on usage."""
    parser = argparse.ArgumentParser(prog='python3 -B tools/release_run/summary.py',
                                     description='Write summary.md and summary.json of a results folder.')
    parser.add_argument('results', help='the results folder of cpu_full.sh or chip_day.sh')
    args = parser.parse_args(argv)
    root = Path(args.results)
    if not root.is_dir():
        print(f'summary: not a folder: {root}', file=sys.stderr)
        return 2
    facts = collect(root)
    try:
        _write(root / 'summary.json', json.dumps(facts, indent=2) + '\n')
        _write(root / 'summary.md', render(facts))
    except OSError as error:
        print(f'summary: cannot write into {root}: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
