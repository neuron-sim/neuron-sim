"""tools/release_run/confirm.py: item schema, node id and wording checks, the runbook block, and the status report.

Most tests build a small fake repository in ``tmp_path``: a ``neuron_sim/`` package folder for the areas, a few
test files for the node ids, and item files in ``tools/release_run/confirm/``. The last tests check the real
item files and the list in ``docs/chip-day.md``.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.release_run import confirm

ROOT = Path(__file__).resolve().parents[3]
DOC = 'docs/chip-day.md'

TEST_A = '''
import pytest


@pytest.mark.parametrize('n', [1, 2])
def test_ok(n):
    pass


def test_bad():
    pass


def test_skip():
    pass


@pytest.fixture(params=['x', 'y'])
def flavour(request):
    return request.param


@pytest.mark.parametrize('n', [1])
def test_flavoured(n, flavour):
    pass
'''

TEST_CHIP = '''
def test_on_chip():
    pass
'''


def _item(identifier='rigid-step', **fields):
    item = {'id': identifier, 'area': 'rigid', 'check': 'A step matches the reference.', 'tier': 'cpu',
            'nodes': ['tests/rigid/test_a.py::test_ok'], 'command': None}
    item.update(fields)
    return item


def _repo(root, *parts):
    """A fake repository with the given item files (lists of items) as part1.json, part2.json, ..."""
    for relative, source in {'tests/rigid/test_a.py': TEST_A, 'tests/chip/rigid/test_c.py': TEST_CHIP,
                             'tests/rigid/test_broken.py': 'def test_x():\n    pass\n'}.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source).lstrip('\n'), encoding='utf-8')
    for name in ('rigid', 'contact', 'render'):
        (root / 'neuron_sim' / name).mkdir(parents=True, exist_ok=True)
    folder = root / 'tools' / 'release_run' / 'confirm'
    folder.mkdir(parents=True, exist_ok=True)
    for index, items in enumerate(parts, 1):
        (folder / f'part{index}.json').write_text(json.dumps({'items': items}, indent=1), encoding='utf-8')
    return root


def _problems(root):
    return confirm.run_check(root).problems


# load -------------------------------------------------------------------------------------------------------------

def test_missing_folder_means_no_items(tmp_path):
    assert confirm.load(tmp_path) == []
    result = confirm.run_check(tmp_path)
    assert (result.items, result.problems, result.unchecked) == (0, [], [])


def test_load_reads_files_in_name_order(tmp_path):
    _repo(tmp_path, [_item('b-item')], [_item('a-item')])
    assert [item['id'] for item in confirm.load(tmp_path)] == ['b-item', 'a-item']
    only = tmp_path / 'tools/release_run/confirm/part2.json'
    assert [item['id'] for item in confirm.load(tmp_path, [str(only)])] == ['a-item']
    assert [item['id'] for item in confirm.load(tmp_path, ['tools/release_run/confirm/part2.json'])] == ['a-item']


def test_load_ignores_the_readme(tmp_path):
    _repo(tmp_path, [_item()])
    (tmp_path / 'tools/release_run/confirm/README.md').write_text('# items\n', encoding='utf-8')
    assert len(confirm.load(tmp_path)) == 1


@pytest.mark.parametrize('text', ['{not json', '[]', '{"items": {}}'])
def test_unreadable_file(tmp_path, text):
    _repo(tmp_path)
    (tmp_path / 'tools/release_run/confirm/part1.json').write_text(text, encoding='utf-8')
    with pytest.raises(ValueError, match='part1.json'):
        confirm.load(tmp_path)
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert problems[0].startswith('PROBLEM tools/release_run/confirm/part1.json ')


# check ------------------------------------------------------------------------------------------------------------

def test_valid_items_have_no_problem(tmp_path):
    _repo(tmp_path, [
        _item(),
        _item('rigid-step-param', nodes=['tests/rigid/test_a.py::test_ok[2]'], watch='Look at the step first.'),
        _item('chip-step', tier='chip', nodes=['tests/chip/rigid/test_c.py']),
        _item('speed-table', area='speed', tier='manual', nodes=[], command='python -m tools.bench.bench --help'),
        _item('docs-build', area='docs', tier='manual', nodes=None, command='mkdocs build --strict'),
    ])
    result = confirm.run_check(tmp_path)
    assert result.problems == []
    assert result.unchecked == []
    assert result.items == 5


@pytest.mark.parametrize('fields, words', [
    ({'id': None}, '"id" must be a non-empty string'),
    ({'check': ''}, '"check" must be a non-empty string'),
    ({'id': 'Rigid_Step'}, 'not kebab-case'),
    ({'id': 'rigid--step'}, 'not kebab-case'),
    ({'tier': 'device'}, "tier 'device' is not one of"),
    ({'area': 'nowhere'}, "area 'nowhere' is neither"),
    ({'owner': 'x'}, 'unknown keys: owner'),
    ({'nodes': [], 'command': None}, 'at least one node id or a command'),
    ({'nodes': [], 'command': 'python -m pytest tests -q'}, 'a cpu item needs at least one node id'),
    ({'tier': 'chip', 'nodes': None, 'command': 'python run.py'}, 'confirmed only by its command has tier "manual"'),
    ({'tier': 'manual', 'nodes': ['tests/rigid/test_a.py::test_ok']}, 'a manual item needs a command'),
    ({'nodes': 'tests/rigid/test_a.py'}, '"nodes" must be a list'),
    ({'nodes': ['tests/rigid/test_a.py', 'tests/rigid/test_a.py']}, 'lists a node id twice'),
    ({'command': ''}, '"command" must be a non-empty string or null'),
    ({'check': 'Two\nlines.'}, '"check" must be one line'),
    ({'watch': ''}, '"watch" must be a non-empty string or null'),
])
def test_schema_problems(tmp_path, fields, words):
    _repo(tmp_path, [_item(**fields)])
    problems = _problems(tmp_path)
    assert any(words in problem for problem in problems), problems


def test_item_that_is_not_an_object(tmp_path):
    _repo(tmp_path, ['rigid-step'])
    assert _problems(tmp_path) == ['PROBLEM tools/release_run/confirm/part1.json:#0 an item must be a JSON object']


def test_duplicate_ids_across_files(tmp_path):
    _repo(tmp_path, [_item('same-id')], [_item('same-id')])
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert problems[0].startswith('PROBLEM tools/release_run/confirm/part2.json:same-id ')
    assert "duplicate id 'same-id' (first in tools/release_run/confirm/part1.json)" in problems[0]


@pytest.mark.parametrize('node, words', [
    ('tests/rigid/test_a.py::test_absent', 'no module-level function test_absent'),
    ('tests/rigid/test_missing.py', 'no such file'),
    ('tests/rigid/test_a.py::test_ok[9]', 'no case [9]; valid ids: 1, 2'),
    ('examples/run.py', 'not under tests/'),
])
def test_bad_node(tmp_path, node, words):
    _repo(tmp_path, [_item(nodes=[node])])
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert 'does not resolve' in problems[0]
    assert words in problems[0]


def test_chip_node_needs_chip_tier(tmp_path):
    _repo(tmp_path, [_item(tier='simulator', nodes=['tests/chip/rigid/test_c.py::test_on_chip'])])
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert 'is a chip test, so the tier must be "chip"' in problems[0]


@pytest.mark.parametrize('prefix', ['./', ' '])
@pytest.mark.parametrize('node', ['tests/rigid/test_a.py::test_ok[1]', 'tests//rigid/test_a.py::test_ok[1]'])
def test_node_not_spelled_as_pytest_reports_it_is_a_problem(tmp_path, prefix, node):
    # The status report looks a node's cases up by its literal file part, so a spelling that resolves on disk but
    # differs from pytest's would pass the check and then never find its cases.
    _repo(tmp_path, [_item(nodes=[prefix + node])])
    problems = _problems(tmp_path)
    assert len(problems) == 1
    assert "is not written the way pytest reports it; write 'tests/rigid/test_a.py::test_ok[1]'" in problems[0]


@pytest.mark.parametrize('spelling', ['tests/chip/rigid/test_c.py', './tests/chip/rigid/test_c.py',
                                      'tests//chip/rigid/test_c.py', 'tests/chip//rigid/test_c.py'])
def test_chip_node_needs_chip_tier_however_spelled(tmp_path, spelling):
    _repo(tmp_path, [_item(tier='cpu', nodes=[spelling + '::test_on_chip'])])
    assert len(_problems(tmp_path)) == 1


def test_unchecked_param_is_not_a_problem(tmp_path):
    _repo(tmp_path, [_item(nodes=['tests/rigid/test_a.py::test_flavoured[1-x]'])])
    result = confirm.run_check(tmp_path)
    assert result.problems == []
    assert result.unchecked == ['PARAM-UNCHECKED rigid-step tests/rigid/test_a.py::test_flavoured[1-x]']


# The refused wording is assembled from pieces so that this file does not contain it.
FORBIDDEN_TEXTS = [
    'Runs on the ' + 'tw' + 'in device.',
    'Runs on the ' + 'TW' + 'IN device.',
    'Same as the ' + 'first' + ' version.',
    'Same as the ' + 'second' + '-version.',
    'This has not ' + 'been run.',
    'They have not ' + 'been run.',
    'It has never ' + 'been run.',
    'Status: not been ' + 'run yet.',
    'Still ' + 'UN' + 'VERIFIED.',
    'Reads /ho' + 'me/someone/data.',
    'Reads /Us' + 'ers/someone/data.',
    'Reads /mn' + 't/data.',
    'Reads /sr' + 'v/data.',
    'Reads /scr' + 'atch/data.',
    'Talks to ' + '.'.join(['10', '0', '0', '12']) + '.',
    'Faster than ' + 'Gen' + 'esis.',
    'Faster than ' + 'Is' + 'aac Gym.',
]


@pytest.mark.parametrize('text', FORBIDDEN_TEXTS)
def test_forbidden_wording(tmp_path, text):
    _repo(tmp_path, [_item(check=text)])
    problems = _problems(tmp_path)
    assert len(problems) == 1, problems
    assert '"check": ' in problems[0]


@pytest.mark.parametrize('field', ['watch', 'command'])
def test_forbidden_wording_in_every_field(tmp_path, field):
    _repo(tmp_path, [_item(**{field: 'Look in /ho' + 'me/someone/logs.'})])
    assert any(f'"{field}": a home folder' in problem for problem in _problems(tmp_path))


@pytest.mark.parametrize('text', ['Not verified yet.', 'Version 1.2.3 of the compiler.',
                                  'Value ' + '.'.join(['300', '1', '2', '3']) + '.',
                                  'Between 0.5 and 1.5.', 'Not run on a chip.'])
def test_allowed_wording(text):
    assert confirm.forbidden(text) == []


def test_check_command_line(tmp_path, capsys):
    _repo(tmp_path, [_item(), _item('second-item', nodes=['tests/rigid/test_a.py::test_flavoured[1-x]']),
                     _item('bad-node', nodes=['tests/rigid/test_a.py::test_absent'])])
    code = confirm.main(['check', '--root', str(tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    assert code == 1
    assert lines[-1] == 'CONFIRM-CHECK items=3 problems=1 unchecked=1'
    assert any(line.startswith('PROBLEM tools/release_run/confirm/part1.json:bad-node ') for line in lines)
    assert 'PARAM-UNCHECKED second-item tests/rigid/test_a.py::test_flavoured[1-x]' in lines


def test_check_command_line_on_chosen_files(tmp_path, capsys):
    _repo(tmp_path, [_item()], [_item('bad-node', nodes=['tests/rigid/test_a.py::test_absent'])])
    code = confirm.main(['check', '--root', str(tmp_path), '--file', 'tools/release_run/confirm/part1.json'])
    assert code == 0
    assert capsys.readouterr().out.splitlines()[-1] == 'CONFIRM-CHECK items=1 problems=0 unchecked=0'


def test_runs_as_a_file(tmp_path):
    _repo(tmp_path, [_item()])
    script = ROOT / 'tools' / 'release_run' / 'confirm.py'
    done = subprocess.run([sys.executable, '-B', str(script), 'check', '--root', str(tmp_path)],
                          capture_output=True, text=True, cwd=tmp_path, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == 'CONFIRM-CHECK items=1 problems=0 unchecked=0'


# render -----------------------------------------------------------------------------------------------------------

def _render_items():
    return [
        _item('z-chip', tier='chip', area='contact', nodes=['tests/chip/rigid/test_c.py']),
        _item('b-cpu', area='rigid'),
        _item('a-cpu', area='render', watch='Look at the image | the log.'),
        _item('m-manual', tier='manual', area='examples', nodes=[], command='python examples/run.py --out x'),
        _item('c-cpu', area='rigid', command='python -m tools.bench.bench --help'),
    ]


def test_render_groups_by_tier_area_and_id():
    text = confirm.render(_render_items())
    assert text.index('### Tier cpu (3)') < text.index('### Tier chip (1)') < text.index('### Tier manual (1)')
    assert '### Tier simulator' not in text
    assert '5 items: cpu 3, simulator 0, compiled 0, chip 1, manual 1.' in text
    rows = [line for line in text.splitlines() if line.startswith('| `')]
    assert [row.split('`')[1] for row in rows] == ['a-cpu', 'b-cpu', 'c-cpu', 'z-chip', 'm-manual']
    assert '| Item | Area | What the run shows | Confirmed by |' in text
    assert 'Watch: Look at the image \\| the log.' in rows[0]
    assert '`tests/rigid/test_a.py::test_ok`<br>command: `python -m tools.bench.bench --help`' in rows[2]
    assert rows[4].endswith('| command: `python examples/run.py --out x` |')


def test_render_of_no_items():
    assert confirm.render([]).splitlines()[-1] == 'No items.'


def test_render_refuses_an_unknown_tier():
    with pytest.raises(ValueError, match='unknown tier'):
        confirm.render([_item(tier='device')])


def test_render_prints_the_block(tmp_path, capsys):
    _repo(tmp_path, _render_items())
    assert confirm.main(['render', '--root', str(tmp_path)]) == 0
    assert capsys.readouterr().out.rstrip('\n') == confirm.render(confirm.load(tmp_path))


def test_write_and_check_doc(tmp_path, capsys):
    _repo(tmp_path, _render_items())
    doc = tmp_path / 'chip-day.md'
    doc.write_text(f'# Chip day\n\nBefore.\n\n{confirm.BEGIN}\nold text\n{confirm.END}\n\nAfter.\n', encoding='utf-8')
    arguments = ['render', '--root', str(tmp_path)]
    assert confirm.main([*arguments, '--check-doc', str(doc)]) == 1
    assert 'stale' in capsys.readouterr().out
    assert confirm.main([*arguments, '--write', str(doc)]) == 0
    text = doc.read_text(encoding='utf-8')
    assert text.startswith('# Chip day\n\nBefore.\n\n' + confirm.BEGIN + '\n')
    assert text.endswith(confirm.END + '\n\nAfter.\n')
    assert 'old text' not in text
    assert confirm.render(confirm.load(tmp_path)) in text
    assert confirm.main([*arguments, '--check-doc', str(doc)]) == 0
    assert confirm.main([*arguments, '--write', str(doc)]) == 0
    assert doc.read_text(encoding='utf-8') == text


@pytest.mark.parametrize('document', ['# Chip day\n', f'{confirm.BEGIN}\nonly the start\n',
                                      f'{confirm.END}\n{confirm.BEGIN}\n',
                                      f'{confirm.BEGIN}\n{confirm.END}\n{confirm.BEGIN}\n{confirm.END}\n'])
def test_markers_are_required(tmp_path, capsys, document):
    _repo(tmp_path, [_item()])
    doc = tmp_path / 'chip-day.md'
    doc.write_text(document, encoding='utf-8')
    assert confirm.main(['render', '--root', str(tmp_path), '--write', str(doc)]) == 2
    assert confirm.main(['render', '--root', str(tmp_path), '--check-doc', str(doc)]) == 2
    assert 'expected one line' in capsys.readouterr().err
    assert doc.read_text(encoding='utf-8') == document


# status -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('case, node, expected', [
    ('tests/a.py::test_f', 'tests/a.py::test_f', True),
    ('tests/a.py::test_f[1-2]', 'tests/a.py::test_f', True),
    ('tests/a.py::TestA::test_f', 'tests/a.py::TestA', True),
    ('tests/a.py::test_f', 'tests/a.py', True),
    ('tests/a.py::test_fast', 'tests/a.py::test_f', False),
    ('tests/ab.py::test_f', 'tests/a', False),
    # A node id with a parameter names one case: "[b]" after "[a]" is part of another case's parameter text.
    ('tests/a.py::test_f[a][b]', 'tests/a.py::test_f[a]', False),
    ('tests/a.py::test_f[a]::x', 'tests/a.py::test_f[a]', False),
    ('tests/a.py::test_f[a][b]', 'tests/a.py::test_f[a][b]', True),
    ('tests/a.py::test_f[a][b]', 'tests/a.py::test_f', True),
    ('tests/a.py::test_f[a][b]', 'tests/a.py', True),
])
def test_matches(case, node, expected):
    assert confirm.matches(case, node) is expected


def _case(nodeid, outcome, phase='call', source='results/junit/cpu.xml'):
    return SimpleNamespace(nodeid=nodeid, path=nodeid.split('::')[0], outcome=outcome, phase=phase, source=source)


def test_statuses_from_cases():
    items = [
        _item('passes', nodes=['tests/rigid/test_a.py::test_ok']),
        _item('fails', nodes=['tests/rigid/test_a.py::test_ok', 'tests/rigid/test_a.py::test_bad']),
        _item('skips', nodes=['tests/rigid/test_a.py::test_skip']),
        _item('xfails', nodes=['tests/rigid/test_a.py::test_known']),
        _item('absent', nodes=['tests/rigid/test_a.py::test_never']),
        _item('by-hand', tier='manual', nodes=[], command='python examples/run.py'),
        _item('broken', nodes=['tests/rigid/test_broken.py::test_x']),
        _item('errors', nodes=['tests/rigid/test_a.py::test_setup']),
    ]
    cases = [
        _case('tests/rigid/test_a.py::test_ok[1]', 'passed'),
        _case('tests/rigid/test_a.py::test_ok[2]', 'passed'),
        _case('tests/rigid/test_a.py::test_bad', 'failed'),
        _case('tests/rigid/test_a.py::test_skip', 'skipped'),
        _case('tests/rigid/test_a.py::test_known', 'xfailed'),
        _case('tests/rigid/test_a.py::test_setup', 'error', 'setup'),
        _case('tests/rigid/test_broken.py', 'error', 'collect'),
    ]
    records = {record['id']: record for record in confirm.statuses(items, cases)}
    assert {key: record['status'] for key, record in records.items()} == {
        'passes': 'passed', 'fails': 'failed', 'skips': 'skipped', 'xfails': 'skipped', 'absent': 'not run',
        'by-hand': 'manual', 'broken': 'failed', 'errors': 'failed'}
    assert records['fails']['failed'] == ['tests/rigid/test_a.py::test_bad']
    assert records['broken']['failed'] == ['tests/rigid/test_broken.py']
    assert records['by-hand']['command'] == 'python examples/run.py'
    order = [record['status'] for record in confirm.statuses(items, cases)]
    assert order == sorted(order, key=confirm.STATUSES.index)


PICK = '''
import pytest


@pytest.mark.parametrize('x', [1, 2], ids=['a', 'a][b'])
def test_pick(x):
    pass
'''


def test_parameter_node_is_not_confirmed_by_another_case_of_real_junit(tmp_path):
    # Two cases, "a" and "a][b"; only the second runs. Its JUnit id test_pick[a][b] must not confirm test_pick[a].
    from tools.release_run import junit, nodeids

    path = 'tests/test_probe.py'
    (tmp_path / 'tests').mkdir()
    (tmp_path / path).write_text(PICK, encoding='utf-8')
    base = path + '::test_pick'
    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', base + '[a][b]',
                    '--junitxml=cpu.xml'], cwd=tmp_path, check=True, capture_output=True)
    cases = junit.read(tmp_path / 'cpu.xml', root=tmp_path)
    assert [case.nodeid for case in cases] == [base + '[a][b]']
    assert nodeids.resolve(tmp_path, base + '[a]').param_checked  # both cases exist, so the check accepts both
    assert nodeids.resolve(tmp_path, base + '[a][b]').param_checked

    def status(node):
        item = {'id': 'probe', 'area': 'api', 'check': 'c', 'tier': 'cpu', 'nodes': [node]}
        return confirm.statuses([item], cases)[0]['status']

    assert status(base + '[a]') == 'not run'
    assert status(base + '[a][b]') == 'passed'
    assert status(base) == 'passed'
    assert status(path) == 'passed'


@pytest.mark.parametrize('source, tier', [
    ('results/junit/cpu.xml', 'cpu'),
    ('results/junit/examples.xml', 'cpu'),
    ('results/junit/simulator.xml', 'simulator'),
    ('results/junit/first-g2.xml', 'chip'),
    ('results/chip/journals/rigid-01.xml', 'chip'),
    ('results/chip/journals/simulator.xml', 'chip'),
    ('results/junit/mine.xml', None),
    ('', None),
])
def test_source_tier(source, tier):
    assert confirm.source_tier(source) == tier


SIM = 'results/junit/simulator.xml'
CPU = 'results/junit/cpu.xml'


def test_cpu_pass_does_not_confirm_a_simulator_item():
    # A whole-file node of a simulator item: the file also holds plain cpu tests, which pass in the cpu run.
    items = [_item('on-sim', tier='simulator', nodes=['tests/rigid/test_a.py']),
             _item('on-compiled', tier='compiled', nodes=['tests/rigid/test_a.py']),
             _item('on-chip', tier='chip', nodes=['tests/rigid/test_a.py']),
             _item('on-cpu', nodes=['tests/rigid/test_a.py'])]
    cases = [_case('tests/rigid/test_a.py::test_ok[1]', 'passed', source=CPU)]
    for sources in ([CPU], None):
        records = {record['id']: record['status'] for record in confirm.statuses(items, cases, sources)}
        assert records == {'on-sim': 'not run', 'on-compiled': 'not run', 'on-chip': 'not run', 'on-cpu': 'passed'}


def test_failure_in_another_tier_does_not_fail_the_item():
    items = [_item('on-sim', tier='simulator', nodes=['tests/rigid/test_a.py'])]
    cases = [_case('tests/rigid/test_a.py::test_bad', 'failed', source=CPU),
             _case('tests/rigid/test_a.py', 'error', 'collect', source=CPU),
             _case('tests/rigid/test_a.py::test_ok[1]', 'passed', source=SIM)]
    assert confirm.statuses(items, cases, [CPU, SIM])[0]['status'] == 'passed'


def test_simulator_run_confirms_simulator_and_compiled_items():
    items = [_item('on-sim', tier='simulator', nodes=['tests/rigid/test_a.py::test_ok']),
             _item('on-compiled', tier='compiled', nodes=['tests/rigid/test_a.py::test_ok'])]
    cases = [_case('tests/rigid/test_a.py::test_ok[1]', 'passed', source=SIM),
             _case('tests/rigid/test_a.py::test_ok[2]', 'passed', source=SIM)]
    records = {record['id']: record['status'] for record in confirm.statuses(items, cases, [SIM])}
    assert records == {'on-sim': 'passed', 'on-compiled': 'passed'}


def test_chip_item_reads_the_shard_files_and_the_first_test():
    items = [_item('on-chip', tier='chip', nodes=['tests/chip/rigid/test_c.py::test_on_chip',
                                                  'tests/rigid/test_a.py::test_ok'])]
    cases = [_case('tests/chip/rigid/test_c.py::test_on_chip', 'passed', source='r/chip/journals/rigid-01.xml'),
             _case('tests/rigid/test_a.py::test_ok[1]', 'passed', source='r/junit/first-g2.xml')]
    assert confirm.statuses(items, cases, ['r/chip/journals/rigid-01.xml', 'r/junit/first-g2.xml'])[0]['status'] \
        == 'passed'


def test_tier_file_read_but_empty_means_not_run():
    items = [_item('on-sim', tier='simulator', nodes=['tests/rigid/test_a.py'])]
    assert confirm.statuses(items, [], [SIM])[0]['status'] == 'not run'


def test_partial_when_some_cases_skip_or_a_node_has_no_case():
    items = [_item('some-skip', tier='simulator', nodes=['tests/rigid/test_a.py']),
             _item('node-missing', tier='simulator', nodes=['tests/rigid/test_a.py::test_ok',
                                                           'tests/rigid/test_a.py::test_flavoured']),
             _item('all-skip', tier='simulator', nodes=['tests/rigid/test_a.py::test_skip'])]
    cases = [_case('tests/rigid/test_a.py::test_ok[1]', 'passed', source=SIM),
             _case('tests/rigid/test_a.py::test_skip', 'skipped', source=SIM)]
    records = {record['id']: record['status'] for record in confirm.statuses(items, cases, [SIM])}
    assert records == {'some-skip': 'partial', 'node-missing': 'partial', 'all-skip': 'skipped'}


def test_file_of_unknown_tier_counts_for_every_item():
    items = [_item('on-sim', tier='simulator', nodes=['tests/rigid/test_a.py::test_ok']),
             _item('on-cpu', nodes=['tests/rigid/test_a.py::test_ok'])]
    mine = 'results/mine.xml'
    cases = [_case('tests/rigid/test_a.py::test_ok[1]', 'passed', source=mine)]
    records = {record['id']: record['status'] for record in confirm.statuses(items, cases, [mine])}
    assert records == {'on-sim': 'passed', 'on-cpu': 'passed'}
    markdown, _ = confirm.status_report(confirm.statuses(items, cases, [mine]), 1, 1, (), [mine])
    assert 'JUnit files by tier: cpu 0, simulator 0, chip 0. Tier unknown, counted for every item: mine.xml.' \
        in markdown


JUNIT = '''<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="1" failures="1" skipped="1" tests="5" time="1.0">
<testcase classname="tests.rigid.test_a" name="test_ok[1]" file="tests/rigid/test_a.py" line="4" time="0.1" />
<testcase classname="tests.rigid.test_a" name="test_ok[2]" file="tests/rigid/test_a.py" line="4" time="0.1" />
<testcase classname="tests.rigid.test_a" name="test_bad" file="tests/rigid/test_a.py" line="9" time="0.1">
<failure message="assert 0">E   assert 0</failure></testcase>
<testcase classname="tests.rigid.test_a" name="test_skip" file="tests/rigid/test_a.py" line="13" time="0.0">
<skipped type="pytest.skip" message="needs a chip">needs a chip</skipped></testcase>
<testcase classname="" name="tests.rigid.test_broken" time="0.0">
<error message="collection failure">E   ImportError: no module</error></testcase>
</testsuite></testsuites>
'''


def test_status_command_line(tmp_path, capsys):
    _repo(tmp_path, [
        _item('passes', nodes=['tests/rigid/test_a.py::test_ok']),
        _item('fails', nodes=['tests/rigid/test_a.py']),
        _item('skips', nodes=['tests/rigid/test_a.py::test_skip']),
        _item('absent', nodes=['tests/rigid/test_a.py::test_flavoured']),
        _item('by-hand', tier='manual', nodes=[], command='python examples/run.py'),
        _item('broken', nodes=['tests/rigid/test_broken.py::test_x']),
    ])
    results = tmp_path / 'results'
    (results / 'junit').mkdir(parents=True)
    (results / 'junit' / 'cpu.xml').write_text(JUNIT, encoding='utf-8')
    (results / 'junit' / 'bad.xml').write_text('<testsuites>', encoding='utf-8')
    output, data_file = results / 'confirm-status.md', results / 'confirm-status.json'
    code = confirm.main(['status', '--junit', str(results / 'junit'), str(results / 'missing'), '--output',
                         str(output), '--json', str(data_file), '--root', str(tmp_path)])
    assert code == 0
    assert capsys.readouterr().out.startswith('CONFIRM-STATUS failed=2 not_run=1 skipped=1 partial=0 passed=1 '
                                              'manual=1')
    data = json.loads(data_file.read_text(encoding='utf-8'))
    assert (data['schema'], data['kind']) == (1, 'confirm_status')
    assert data['counts'] == {'failed': 2, 'not run': 1, 'skipped': 1, 'partial': 0, 'passed': 1, 'manual': 1,
                              'total': 6}
    by_id = {item['id']: item for item in data['items']}
    assert set(by_id['fails']) == {'id', 'tier', 'status', 'failed', 'command'}
    assert by_id['fails']['failed'] == ['tests/rigid/test_a.py::test_bad']
    assert by_id['broken']['failed'] == ['tests/rigid/test_broken.py']
    assert by_id['absent']['status'] == 'not run'
    markdown = output.read_text(encoding='utf-8')
    assert 'Read 2 JUnit files (5 test cases).' in markdown
    assert 'could not read:' in markdown and 'bad.xml' in markdown
    assert 'JUnit files by tier: cpu 1, simulator 0, chip 0.' in markdown
    assert '| `fails` | cpu | failed | `tests/rigid/test_a.py::test_bad` |' in markdown
    assert '| `by-hand` | manual | manual | `python examples/run.py` |' in markdown


def test_status_without_junit_files(tmp_path):
    _repo(tmp_path, [_item()])
    output = tmp_path / 'out' / 'status.md'
    assert confirm.main(['status', '--junit', str(tmp_path / 'none'), '--output', str(output),
                         '--root', str(tmp_path)]) == 0
    assert '| `rigid-step` | cpu | not run |' in output.read_text(encoding='utf-8')


def test_status_command_line_keeps_tiers_apart(tmp_path, capsys):
    # A plain cpu run: the cpu item passes, the simulator item on the same file is not run.
    _repo(tmp_path, [_item('on-cpu', nodes=['tests/rigid/test_a.py::test_ok']),
                     _item('on-sim', tier='simulator', nodes=['tests/rigid/test_a.py'])])
    junit = tmp_path / 'results' / 'junit'
    junit.mkdir(parents=True)
    (junit / 'cpu.xml').write_text(JUNIT, encoding='utf-8')
    data_file = tmp_path / 'results' / 'status.json'
    assert confirm.main(['status', '--junit', str(junit), '--output', str(tmp_path / 'results' / 'status.md'),
                         '--json', str(data_file), '--root', str(tmp_path)]) == 0
    capsys.readouterr()
    by_id = {item['id']: item['status'] for item in json.loads(data_file.read_text(encoding='utf-8'))['items']}
    assert by_id == {'on-cpu': 'passed', 'on-sim': 'not run'}


# The real item files and runbook ----------------------------------------------------------------------------------

def test_real_items_have_no_problem():
    result = confirm.run_check(ROOT)
    assert result.problems == []
    assert result.items > 0


def test_real_runbook_list_is_current():
    assert confirm.main(['render', '--root', str(ROOT), '--check-doc', str(ROOT / DOC)]) == 0
