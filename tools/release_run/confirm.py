"""The list of behaviours a run must confirm: validate it, render it into the runbook, report its status.

Each item lives in ``tools/release_run/confirm/*.json`` (``{"items": [...]}``) and names the tests (pytest node
ids) or the command whose run confirms it. The format is in ``tools/release_run/confirm/README.md``.

Commands::

    python3 -B tools/release_run/confirm.py check [--root DIR] [--file F.json ...]
    python3 -B tools/release_run/confirm.py render [--root DIR] [--write FILE | --check-doc FILE]
    python3 -B tools/release_run/confirm.py status --junit PATH [PATH ...] --output FILE.md [--json FILE.json]
                                                   [--root DIR]

``check`` validates the items (schema, unique kebab-case ids, every node id resolves in the tree, a node under
``tests/chip/`` has tier ``chip``, no wording or paths the release check refuses). It prints one line per problem
and one ``PARAM-UNCHECKED <id> <node>`` line per ``[param]`` whose ids could not be computed statically (not a
problem), then ``CONFIRM-CHECK items=<n> problems=<p> unchecked=<u>``, and exits 1 when there are problems.

``render`` writes the items as Markdown, one table per tier. ``--write FILE`` replaces the text between the lines
``<!-- confirm:begin -->`` and ``<!-- confirm:end -->`` of FILE; ``--check-doc FILE`` exits 1 when that text is
not what a fresh render gives.

``status`` reads pytest JUnit files and gives every item a status: ``failed``, ``not run``, ``skipped``,
``partial``, ``passed`` or ``manual``. Only test cases from a JUnit file of the item's tier count (see
:func:`source_tier`), so a cpu run never confirms a simulator, compiled or chip item. It always exits 0.

Only the standard library is used; nothing here imports the package under test or runs a test.
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    from tools.release_run import nodeids
except ImportError:  # run as a file: put the repository root on the path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.release_run import nodeids

ROOT = Path(__file__).resolve().parents[2]
ITEMS_DIR = Path('tools', 'release_run', 'confirm')
TIERS = ('cpu', 'simulator', 'compiled', 'chip', 'manual')
EXTRA_AREAS = ('api', 'speed', 'examples', 'tools', 'docs', 'release')
PACKAGE = 'neuron_sim'
REQUIRED = ('id', 'area', 'check', 'tier')
OPTIONAL = ('nodes', 'command', 'watch')
CHIP_TESTS = 'tests/chip/'
BEGIN = '<!-- confirm:begin -->'
END = '<!-- confirm:end -->'
STATUSES = ('failed', 'not run', 'skipped', 'partial', 'passed', 'manual')
ID_PATTERN = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$')
AREA_PATTERN = re.compile(r'^[a-z][a-z0-9_]*$')

# Wording and paths that must not reach a repository file. The patterns are spelled with character classes or
# alternations so that this file does not contain the text it refuses.
FORBIDDEN = (
    (re.compile(r'tw[i]n', re.IGNORECASE), 'the old name of the cpu device (write "cpu device")'),
    (re.compile(r'\bfirst[- ]version\b', re.IGNORECASE), 'a phrase the release check refuses'),
    (re.compile(r'\bsecond[- ]version\b', re.IGNORECASE), 'a phrase the release check refuses'),
    (re.compile(r'\b(?:has|have) not been (?:run|executed)\b', re.IGNORECASE), 'a phrase the release check '
     'refuses (write "not run")'),
    (re.compile(r'\bnever been (?:run|executed)\b', re.IGNORECASE), 'a phrase the release check refuses'),
    (re.compile(r'\bnot been r[u]n yet\b', re.IGNORECASE), 'a phrase the release check refuses'),
    (re.compile(r'\bUN[V]ERIFIED\b'), 'an upper-case word the release check refuses (write "not verified")'),
    (re.compile(r'Co-Authored-B[y]:', re.IGNORECASE), 'a commit trailer'),
    (re.compile(r'/h[o]me/[A-Za-z0-9_.-]+/'), 'a home folder'),
    (re.compile(r'/U[s]ers/[A-Za-z0-9_.-]+/'), 'a home folder'),
    (re.compile(r'[A-Za-z]:\\Users\\'), 'a home folder'),
    (re.compile(r'/etc/[\w.-]+\.json'), 'a machine configuration file'),
    (re.compile(r'/(?:srv|mnt|scratch)/'), 'a machine-specific mount'),
    (re.compile(r'\bG[e]nesis\b', re.IGNORECASE), 'a product name'),
    (re.compile(r'\bI[s]aac\b', re.IGNORECASE), 'a product name'),
    (re.compile(r'\bP[h]ysX\b', re.IGNORECASE), 'a product name'),
    (re.compile(r'\bO[m]niverse\b', re.IGNORECASE), 'a product name'),
    (re.compile(r'\bB[r]ax\b', re.IGNORECASE), 'a product name'),
)
# Four dotted numbers; a sentence may end right after them.
FOUR_PART = re.compile(r'(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\w|\.\w)')


@dataclass(frozen=True)
class Entry:
    """One item as read from its file."""

    file: str        # the item file, relative to the root when it lies inside it
    index: int       # position in the file's list
    item: object     # the raw JSON value (a dict when well formed)

    @property
    def label(self):
        identifier = self.item.get('id') if isinstance(self.item, dict) else None
        name = identifier if isinstance(identifier, str) and identifier else f'#{self.index}'
        return f'{self.file}:{name}'


@dataclass
class CheckResult:
    """What ``check`` found."""

    items: int = 0
    problems: list = field(default_factory=list)    # 'PROBLEM <file>:<id> <message>' lines
    unchecked: list = field(default_factory=list)   # 'PARAM-UNCHECKED <id> <node>' lines


# Reading --------------------------------------------------------------------------------------------------------

def item_files(root, files=None):
    """The item files: the given ones, or every ``*.json`` in the item folder sorted by name (none if missing)."""
    root = Path(root)
    if files:
        return [Path(name) if Path(name).is_absolute() else root / name for name in files]
    folder = root / ITEMS_DIR
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.glob('*.json') if path.is_file())


def _display(root, path):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def read_file(path):
    """The item list of one file; raises ValueError naming the file when it cannot be read or is malformed."""
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
    except OSError as error:
        raise ValueError(f'{path}: cannot read: {error.strerror or error}') from None
    except json.JSONDecodeError as error:
        raise ValueError(f'{path}: not valid JSON: {error}') from None
    if not isinstance(data, dict) or not isinstance(data.get('items'), list):
        raise ValueError(f'{path}: expected an object with an "items" list')
    return data['items']


def load(root, files=None):
    """Every item of every item file, in file then list order. Raises ValueError on an unreadable file."""
    return [entry.item for entry in entries(root, files)]


def entries(root, files=None):
    """Like :func:`load`, with the file and position of each item."""
    found = []
    for path in item_files(root, files):
        for index, item in enumerate(read_file(path)):
            found.append(Entry(_display(root, path), index, item))
    return found


# Checking -------------------------------------------------------------------------------------------------------

def forbidden(text):
    """The reasons a text may not appear in a repository file (empty when it is fine)."""
    reasons = []
    for pattern, what in FORBIDDEN:
        match = pattern.search(text)
        if match:
            reasons.append(f'{what}: {match.group(0)!r}')
    for match in FOUR_PART.finditer(text):
        if all(int(part) <= 255 for part in match.groups()):
            reasons.append(f'looks like an IPv4 address: {match.group(0)!r}')
            break
    return reasons


def _areas(root):
    """The allowed areas: the package folders under the root, and the extra names."""
    folder = Path(root, PACKAGE)
    names = set(EXTRA_AREAS)
    if folder.is_dir():
        names.update(path.name for path in folder.iterdir()
                     if path.is_dir() and not path.name.startswith(('_', '.')))
    return names


def _strings(item):
    """``(field, text)`` of every string in an item, for the wording check."""
    for key, value in item.items():
        if isinstance(value, str):
            yield key, value
        elif isinstance(value, list):
            for element in value:
                if isinstance(element, str):
                    yield key, element


def _schema(item, areas):
    """Problems with the shape of one item."""
    if not isinstance(item, dict):
        return ['an item must be a JSON object']
    problems = []
    unknown = sorted(set(item) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        problems.append(f'unknown keys: {", ".join(unknown)} (allowed: {", ".join(REQUIRED + OPTIONAL)})')
    for key in REQUIRED:
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f'"{key}" must be a non-empty string')
    identifier, area, tier = item.get('id'), item.get('area'), item.get('tier')
    if isinstance(identifier, str) and identifier and not ID_PATTERN.match(identifier):
        problems.append(f'id {identifier!r} is not kebab-case (lower-case letters and digits joined by "-")')
    if isinstance(area, str) and area and (not AREA_PATTERN.match(area) or area not in areas):
        problems.append(f'area {area!r} is neither a folder of {PACKAGE}/ nor one of {", ".join(EXTRA_AREAS)}')
    if isinstance(tier, str) and tier and tier not in TIERS:
        problems.append(f'tier {tier!r} is not one of {", ".join(TIERS)}')
    for key in ('check', 'watch'):
        value = item.get(key)
        if isinstance(value, str) and ('\n' in value or '\r' in value):
            problems.append(f'"{key}" must be one line')
    if item.get('watch') is not None and (not isinstance(item['watch'], str) or not item['watch'].strip()):
        problems.append('"watch" must be a non-empty string or null')
    nodes = item.get('nodes', [])
    if nodes is None:
        nodes = []
    if not isinstance(nodes, list) or not all(isinstance(node, str) and node.strip() for node in nodes):
        problems.append('"nodes" must be a list of non-empty strings')
        nodes = []
    elif len(set(nodes)) != len(nodes):
        problems.append('"nodes" lists a node id twice')
    command = item.get('command')
    if command is not None and (not isinstance(command, str) or not command.strip()):
        problems.append('"command" must be a non-empty string or null')
        command = None
    if not nodes and command is None:
        problems.append('an item needs at least one node id or a command')
    if tier == 'manual' and command is None:
        problems.append('a manual item needs a command')
    if isinstance(tier, str) and tier in TIERS and tier != 'manual' and not nodes:
        problems.append(f'a {tier} item needs at least one node id, which the {tier} run reports on; an item '
                        'confirmed only by its command has tier "manual"')
    return problems


def check_entries(root, found):
    """Validate items read with :func:`entries`; returns a :class:`CheckResult`."""
    result = CheckResult(items=len(found))
    areas = _areas(root)
    first = {}
    for entry in found:
        item = entry.item
        problems = _schema(item, areas)
        if isinstance(item, dict):
            identifier = item.get('id')
            if isinstance(identifier, str) and identifier:
                if identifier in first:
                    problems.append(f'duplicate id {identifier!r} (first in {first[identifier]})')
                else:
                    first[identifier] = entry.file
            for key, text in _strings(item):
                problems.extend(f'"{key}": {reason}' for reason in forbidden(text))
            nodes = item.get('nodes') or []
            for node in nodes if isinstance(nodes, list) else []:
                if not isinstance(node, str) or not node.strip():
                    continue
                resolution = nodeids.resolve(root, node)
                if not resolution.ok:
                    problems.append(f'node {node!r} does not resolve: {resolution.problem}')
                    continue
                if resolution.param is not None and not resolution.param_checked:
                    result.unchecked.append(f'PARAM-UNCHECKED {identifier} {node}')
                if resolution.path.startswith(CHIP_TESTS) and item.get('tier') != 'chip':
                    problems.append(f'node {node!r} is a chip test, so the tier must be "chip"')
        result.problems.extend(f'PROBLEM {entry.label} {problem}' for problem in problems)
    return result


def run_check(root, files=None):
    """Read and validate the item files; an unreadable file is a problem, not an exception."""
    found = []
    file_problems = []
    for path in item_files(root, files):
        try:
            items = read_file(path)
        except ValueError as error:
            file_problems.append(f'PROBLEM {_display(root, path)} {error}')
            continue
        found.extend(Entry(_display(root, path), index, item) for index, item in enumerate(items))
    result = check_entries(root, found)
    result.problems[:0] = file_problems
    return result


# Rendering ------------------------------------------------------------------------------------------------------

def _cell(text):
    """Text safe inside a Markdown table cell."""
    return ' '.join(str(text).split()).replace('|', '\\|')


def _code(text):
    """An inline code span that survives backticks in the text."""
    text = ' '.join(str(text).split())
    fence = '``' if '`' in text else '`'
    pad = ' ' if fence == '``' else ''
    return _cell(f'{fence}{pad}{text}{pad}{fence}')


def _order(item):
    return TIERS.index(item['tier']), item['area'], item['id']


def _renderable(items):
    """Raise ValueError when an item lacks what the render needs."""
    for index, item in enumerate(items):
        if not isinstance(item, dict) or any(not isinstance(item.get(key), str) for key in REQUIRED):
            raise ValueError(f'item #{index} is malformed; run "check" first')
        if item['tier'] not in TIERS:
            raise ValueError(f'item {item["id"]!r} has an unknown tier {item["tier"]!r}; run "check" first')


def render(items):
    """The Markdown block of the items (without the marker lines)."""
    _renderable(items)
    lines = ['Generated from `tools/release_run/confirm/*.json` by',
             '`python3 -B tools/release_run/confirm.py render --write docs/chip-day.md`.',
             'Edit the JSON files, not this list.', '']
    if not items:
        lines.append('No items.')
        return '\n'.join(lines)
    counts = {tier: sum(item['tier'] == tier for item in items) for tier in TIERS}
    lines.append(f'{len(items)} items: ' + ', '.join(f'{tier} {counts[tier]}' for tier in TIERS) + '.')
    for tier in TIERS:
        chosen = sorted((item for item in items if item['tier'] == tier), key=_order)
        if not chosen:
            continue
        lines += ['', f'### Tier {tier} ({len(chosen)})', '',
                  '| Item | Area | What the run shows | Confirmed by |', '|---|---|---|---|']
        for item in chosen:
            shows = _cell(item['check'])
            if item.get('watch'):
                shows += '<br>Watch: ' + _cell(item['watch'])
            confirmed = [_code(node) for node in item.get('nodes') or []]
            if item.get('command'):
                confirmed.append('command: ' + _code(item['command']))
            lines.append(f'| {_code(item["id"])} | {_cell(item["area"])} | {shows} | {"<br>".join(confirmed)} |')
    return '\n'.join(lines)


def replace_block(document, block):
    """The document with the text between the marker lines replaced; raises ValueError when they are missing."""
    lines = document.split('\n')
    begins = [index for index, line in enumerate(lines) if line.strip() == BEGIN]
    ends = [index for index, line in enumerate(lines) if line.strip() == END]
    if len(begins) != 1 or len(ends) != 1 or ends[0] < begins[0]:
        raise ValueError(f'expected one line "{BEGIN}" followed by one line "{END}"')
    begin, end = begins[0], ends[0]
    return '\n'.join(lines[:begin + 1] + [''] + block.split('\n') + [''] + lines[end:])


# Status ---------------------------------------------------------------------------------------------------------

FAILED_OUTCOMES = frozenset({'failed', 'error'})
SKIPPED_OUTCOMES = frozenset({'skipped', 'xfailed'})

# The JUnit files the two scripts write, by file name, and the tier of the tests in them. Every file in a folder
# named ``journals`` is a chip shard (``chip/journals/<shard>.xml``).
SOURCE_TIERS = {'cpu.xml': 'cpu', 'examples.xml': 'cpu', 'simulator.xml': 'simulator', 'first-g2.xml': 'chip'}
JOURNALS = 'journals'
# The source tier whose test cases confirm an item of each tier. The simulator run selects simulator and compiled
# tests, so it reports on both.
ITEM_SOURCE = {'cpu': 'cpu', 'simulator': 'simulator', 'compiled': 'simulator', 'chip': 'chip'}


def source_tier(source):
    """The tier of the tests in a JUnit file: ``cpu``, ``simulator`` or ``chip``; None when the name does not tell.

    The cases of a file whose tier cannot be told count for every item, so a file written by hand under another
    name is still read; the status report lists such files.
    """
    path = Path(str(source))
    if path.parent.name == JOURNALS:
        return 'chip'
    return SOURCE_TIERS.get(path.name)


def _file_of(nodeid):
    return nodeid.split('[', 1)[0].split('::', 1)[0]


def matches(case_nodeid, node):
    """True when a test case belongs to a node id: equal, or a parameter or child of it.

    A node id that names a parameter (``test_f[a]``) matches only the case with that id: a ``[`` after it is part
    of another case's parameter text (``test_f[a][b]``), not a child.
    """
    if case_nodeid == node:
        return True
    if '[' in node:
        return False
    return case_nodeid.startswith(node + '[') or case_nodeid.startswith(node + '::')


def item_status(item, by_file, read_tiers=None):
    """``(status, failing node ids)`` of one item.

    ``by_file`` maps a test file to its cases; ``read_tiers`` is the set of source tiers (see :func:`source_tier`,
    None for a file whose tier cannot be told) of the JUnit files that were read, or None to take every case as
    read. Only cases from a file of the item's tier, or of a file whose tier cannot be told, count:

    - ``failed``: a matching case failed or errored, or the node's file did not collect;
    - ``not run``: no file of the item's tier was read, or no matching case was found;
    - ``passed``: every node has a matching case, and every matching case passed;
    - ``partial``: some matching cases passed, but others were skipped or a node had no matching case
      (a whole test file whose other cases sit in another tier, for example, is fine: those are not in the file);
    - ``skipped``: matching cases were found and every one of them was skipped.
    """
    nodes = item.get('nodes') or []
    tier = item.get('tier')
    if not nodes or tier == 'manual':
        return 'manual', []
    wanted = ITEM_SOURCE.get(tier)
    if read_tiers is not None and wanted not in read_tiers and None not in read_tiers:
        return 'not run', []

    def counts(case):
        found = source_tier(getattr(case, 'source', ''))
        return found is None or found == wanted

    failed, per_node = [], []
    for node in nodes:
        passed = skipped = False
        for case in by_file.get(_file_of(node), ()):
            if not counts(case):
                continue
            collect_error = case.phase == 'collect' and case.outcome in FAILED_OUTCOMES
            if not (matches(case.nodeid, node) or collect_error):
                continue
            if case.outcome in FAILED_OUTCOMES:
                if case.nodeid not in failed:
                    failed.append(case.nodeid)
            elif case.outcome == 'passed':
                passed = True
            elif case.outcome in SKIPPED_OUTCOMES:
                skipped = True
        per_node.append((passed, skipped))
    if failed:
        return 'failed', failed
    if all(passed and not skipped for passed, skipped in per_node):
        return 'passed', []
    if any(passed for passed, _ in per_node):
        return 'partial', []
    if any(skipped for _, skipped in per_node):
        return 'skipped', []
    return 'not run', []


def statuses(items, cases, sources=None):
    """One record per item: ``{"id", "tier", "status", "failed", "command"}``, in the status table order.

    ``sources`` are the JUnit files that were read (a file with no test case still counts as read); None takes
    the files the cases came from.
    """
    by_file = {}
    for case in cases:
        by_file.setdefault(case.path or _file_of(case.nodeid), []).append(case)
    if sources is None:
        read_tiers = None
    else:
        read_tiers = {source_tier(source) for source in sources}
    records = []
    for item in items:
        status, failed = item_status(item, by_file, read_tiers)
        records.append({'id': item.get('id'), 'tier': item.get('tier'), 'status': status, 'failed': failed,
                        'command': item.get('command')})
    tiers = {tier: index for index, tier in enumerate(TIERS)}
    records.sort(key=lambda record: (STATUSES.index(record['status']), tiers.get(record['tier'], len(TIERS)),
                                     str(record['id'])))
    return records


def _junit():
    try:
        from tools.release_run import junit
    except ImportError:
        sys.path.insert(0, str(ROOT))
        from tools.release_run import junit
    return junit


def read_cases(paths, root):
    """``(cases, files read, errors)``: every readable case and file; a bad file is an error line, not a stop."""
    junit = _junit()
    cases, read, errors = [], [], []
    for path in junit.files(paths):
        try:
            cases.extend(junit.read([path], root=root))
        except (OSError, ValueError) as error:
            errors.append(str(error))
            continue
        read.append(path)
    return cases, read, errors


def _tier_line(sources):
    """One line: how many JUnit files of each source tier were read, and the files whose tier is unknown."""
    tiers = [source_tier(source) for source in sources]
    parts = [f'{tier} {tiers.count(tier)}' for tier in ('cpu', 'simulator', 'chip')]
    unknown = [Path(str(source)).name for source, tier in zip(sources, tiers, strict=True) if tier is None]
    line = 'JUnit files by tier: ' + ', '.join(parts) + '.'
    if unknown:
        line += (f' Tier unknown, counted for every item: {_cell(", ".join(sorted(set(unknown))))}.')
    return line


def status_report(records, files=0, cases=0, errors=(), sources=None):
    """``(markdown, json object)`` of the status records; ``sources`` are the JUnit files that were read."""
    counts = {status: sum(record['status'] == status for record in records) for status in STATUSES}
    counts['total'] = len(records)
    lines = ['# Confirm items: status', '',
             f'Read {files} JUnit files ({cases} test cases). ' + ', '.join(f'{status} {counts[status]}'
                                                                          for status in STATUSES)
             + f' (total {len(records)}).', '']
    if sources is not None:
        lines += [_tier_line(sources), '',
                  'Only test cases from a JUnit file of the item\'s tier count: cpu.xml and examples.xml for cpu '
                  'items, simulator.xml for simulator and compiled items, first-g2.xml and chip/journals/*.xml '
                  'for chip items. `partial`: some matching cases passed, others were skipped or missing.', '']
    for error in errors:
        lines.append(f'- could not read: {_cell(error)}')
    if errors:
        lines.append('')
    if records:
        lines += ['| Item | Tier | Status | Failing node ids or command |', '|---|---|---|---|']
        for record in records:
            if record['failed']:
                detail = '<br>'.join(_code(nodeid) for nodeid in record['failed'])
            elif record['command']:
                detail = _code(record['command'])
            else:
                detail = ''
            lines.append(f'| {_code(record["id"])} | {_cell(record["tier"])} | {record["status"]} | {detail} |')
    else:
        lines.append('No items.')
    data = {'schema': 1, 'kind': 'confirm_status', 'counts': counts,
            'items': [{key: record[key] for key in ('id', 'tier', 'status', 'failed', 'command')}
                      for record in records]}
    return '\n'.join(lines) + '\n', data


# Command line ---------------------------------------------------------------------------------------------------

def _command_check(arguments):
    result = run_check(arguments.root, arguments.file)
    for line in result.problems:
        print(line)
    for line in result.unchecked:
        print(line)
    print(f'CONFIRM-CHECK items={result.items} problems={len(result.problems)} unchecked={len(result.unchecked)}')
    return 1 if result.problems else 0


def _command_render(arguments):
    try:
        block = render(load(arguments.root))
    except ValueError as error:
        print(f'confirm render: {error}', file=sys.stderr)
        return 2
    target = arguments.write or arguments.check_doc
    if target is None:
        print(block)
        return 0
    path = Path(target)
    try:
        document = path.read_text(encoding='utf-8')
        updated = replace_block(document, block)
    except OSError as error:
        print(f'confirm render: cannot read {target}: {error.strerror or error}', file=sys.stderr)
        return 2
    except ValueError as error:
        print(f'confirm render: {target}: {error}', file=sys.stderr)
        return 2
    if arguments.check_doc:
        if updated != document:
            print(f'{target}: the list of confirm items is stale; run: python3 -B tools/release_run/confirm.py '
                  f'render --write {target}')
            return 1
        print(f'{target}: the list of confirm items is current')
        return 0
    if updated != document:
        path.write_text(updated, encoding='utf-8')
        print(f'wrote {target}')
    else:
        print(f'{target}: already current')
    return 0


def _command_status(arguments):
    errors = []
    try:
        items = load(arguments.root)
    except ValueError as error:
        items, errors = [], [str(error)]
    cases, sources, read_errors = read_cases(arguments.junit, arguments.root)
    records = statuses([item for item in items if isinstance(item, dict)], cases, sources)
    markdown, data = status_report(records, len(sources) + len(read_errors), len(cases), errors + read_errors,
                                   sources)
    Path(arguments.output).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.output).write_text(markdown, encoding='utf-8')
    if arguments.json:
        Path(arguments.json).parent.mkdir(parents=True, exist_ok=True)
        Path(arguments.json).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    counts = data['counts']
    print('CONFIRM-STATUS ' + ' '.join(f'{status.replace(" ", "_")}={counts[status]}' for status in STATUSES)
          + f' total={counts["total"]}')
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog='confirm.py', description=__doc__.split('\n', 1)[0])
    commands = parser.add_subparsers(dest='command', required=True)
    root_help = 'repository root (default: two levels above this file)'

    check = commands.add_parser('check', help='validate the item files and their node ids')
    check.add_argument('--root', default=str(ROOT), help=root_help)
    check.add_argument('--file', nargs='+', metavar='F.json', help='check only these item files')

    render_ = commands.add_parser('render', help='render the items as Markdown')
    render_.add_argument('--root', default=str(ROOT), help=root_help)
    target = render_.add_mutually_exclusive_group()
    target.add_argument('--write', metavar='FILE', help='replace the marked block of FILE')
    target.add_argument('--check-doc', metavar='FILE', help='exit 1 when the marked block of FILE is stale')

    status = commands.add_parser('status', help='status of every item from JUnit files')
    status.add_argument('--junit', nargs='+', required=True, metavar='PATH', help='JUnit files or folders')
    status.add_argument('--output', required=True, metavar='FILE.md', help='Markdown report')
    status.add_argument('--json', metavar='FILE.json', help='JSON report')
    status.add_argument('--root', default=str(ROOT), help=root_help)
    return parser


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    handler = {'check': _command_check, 'render': _command_render, 'status': _command_status}[arguments.command]
    return handler(arguments)


if __name__ == '__main__':
    sys.exit(main())
