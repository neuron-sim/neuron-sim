"""tools/release_run/summary.py: summary.md and summary.json of a results folder.

The results folders are built in tmp_path from small hand-written inputs in the shapes the other tools write:
triage JSON, the bench table JSON, path tracer timing JSON, confirm status JSON and the toolchain report.
"""

import json

import pytest

from tools.release_run import summary

HEADER = 'index\tname\tpolicy\tstatus\texit\tstart_utc\tseconds\tlog\tnote'
ALL_INPUTS = ('run.env', 'steps.tsv', 'triage-*.json', 'bench/table.json', 'pathtrace/*.json (kind pathtrace_timing)',
              'confirm-status.json', 'toolchain.json')


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


def _json(path, data):
    return _write(path, json.dumps(data))


def _steps(results, *rows):
    _write(results / 'steps.tsv', '\n'.join([HEADER, *('\t'.join(row) for row in rows)]) + '\n')


def _missing(facts):
    return {item['input']: item['reason'] for item in facts['missing']}


def _triage(tests, passed, failed, error=0, skipped=0, causes=()):
    return {
        'schema': 1, 'kind': 'triage', 'title': 'tier', 'inputs': ['junit/x.xml'],
        'totals': {'tests': tests, 'passed': passed, 'failed': failed, 'error': error, 'skipped': skipped,
                   'xfailed': 0, 'seconds': 12.5},
        'causes': list(causes),
    }


def _cause(rank, count, kind, frame, message, examples):
    return {'rank': rank, 'count': count, 'type': kind, 'frame': frame, 'last_frame': frame, 'message': message,
            'examples': list(examples)}


@pytest.fixture
def full(tmp_path):
    """A results folder with every input the summary reads."""
    results = tmp_path / 'R'
    _write(results / 'run.env', '\n'.join([
        'kind=chip', 'root=/src/tree', 'commit=abc123', 'dirty=0', 'started_utc=2026-01-02T03:04:05Z',
        'host=box', 'python=3.12.3', 'venv=/src/R/venv', 'load_before_baseline=0.42',
        'finished_utc=2026-01-02T09:00:00Z', '',
    ]))
    _steps(results,
           ('01', 'preflight', 'stop', 'passed', '0', '2026-01-02T03:04:06Z', '1', 'logs/01-preflight.log', ''),
           ('02', 'static', 'continue', 'failed', '1', '2026-01-02T03:04:07Z', '3', 'logs/02-static.log', ''),
           ('03', 'simulator', '-', 'skipped', '-', '-', '-', '-', 'ran on a CPU machine'),
           ('04', 'bench-fused', 'continue', 'passed', '0', '2026-01-02T04:00:00Z', '600', 'logs/04-bench-fused.log',
            'bench/fused.json'))
    _write(results / 'logs' / '01-preflight.log', 'ok\n')
    _write(results / 'junit' / 'cpu.xml', '<testsuites/>\n')
    _write(results / 'venv' / 'bin' / 'python', '')
    causes = [_cause(rank, 10 - rank, 'ValueError', f'neuron_sim/rigid/a{rank}.py:step', f'bad value {rank}',
                     [f'tests/rigid/test_a.py::test_{rank}', 'tests/rigid/test_b.py::test_x[1|2]'])
              for rank in range(1, 8)]
    _json(results / 'triage-cpu.json', _triage(100, 90, 7, error=1, skipped=2, causes=causes))
    _json(results / 'triage-first-g2.json', _triage(1, 1, 0))
    _write(results / 'triage-cpu.md', '# cpu\n')
    _json(results / 'bench' / 'table.json', {
        'schema': 1, 'kind': 'bench_table', 'baseline': 'MuJoCo CPU', 'configs': ['MuJoCo CPU', 'fused', 'g2'],
        'scenes': {
            'boxstack': {'nenv': [1024, 4096], 'rows': [
                {'label': 'MuJoCo CPU', 'rates': {'1024': 50000.0}, 'best': 50000.0, 'best_nenv': 1024,
                 'eligible_best': 50000.0, 'eligible_nenv': 1024, 'vs_baseline': 1.0, 'ratio_status': 'baseline',
                 'check': None, 'ignored': [], 'errors': []},
                {'label': 'fused', 'rates': {'1024': 100000.0, '4096': 250000.0}, 'best': 250000.0,
                 'best_nenv': 4096, 'eligible_best': 250000.0, 'eligible_nenv': 4096, 'vs_baseline': 5.0,
                 'ratio_status': 'ok', 'check': {'status': 'passed'}, 'ignored': [], 'errors': []},
                {'label': 'g2', 'rates': {'1024': 75000.0}, 'best': 75000.0, 'best_nenv': 1024,
                 'check': None, 'ignored': [], 'errors': []},
            ]},
        },
        'environments': {}, 'missing': [],
    })
    _json(results / 'bench' / 'fused.json', {'schema': 1, 'kind': 'neuron_sim'})
    _json(results / 'pathtrace' / 'trainium.json', {
        'schema': 1, 'kind': 'pathtrace_timing', 'environment': {}, 'arguments': {},
        'runs': [
            {'scene': 'pathtrace_room.xml', 'device': 'trainium', 'nenv': 8, 'spp': 4, 'bounces': 2,
             'resident': True, 'first_frame_s': 41.25, 'mean_frame_s': 0.125, 'samples_per_s': 1234567.0},
            {'scene': 'pathtrace_room.xml', 'device': 'trainium', 'nenv': 8, 'spp': 16, 'resident': True,
             'error': 'CapacityError: too many samples'},
        ],
    })
    _json(results / 'pathtrace' / 'notes.json', {'kind': 'something_else'})
    _json(results / 'confirm-status.json', {
        'schema': 1, 'kind': 'confirm_status', 'counts': {'passed': 3, 'failed': 1, 'not run': 2, 'total': 6},
        'items': [
            {'id': 'packed-kernel-outputs', 'tier': 'chip', 'status': 'failed',
             'failed': ['tests/chip/contact/test_convex_mesh_pairs.py::test_asset_fields[x]'], 'command': None},
            {'id': 'mesh-import', 'tier': 'cpu', 'status': 'passed', 'failed': [], 'command': None},
        ],
    })
    _json(results / 'toolchain.json', {
        'python': '3.12.3', 'numpy': '2.1.0',
        'devices': {'reference': 'ready', 'simulator': 'ready', 'trainium': 'no Trainium device'},
    })
    return results


def test_empty_folder(tmp_path):
    facts = summary.collect(tmp_path)
    assert facts['schema'] == 1 and facts['kind'] == 'summary'
    assert set(_missing(facts)) == set(ALL_INPUTS)
    assert set(_missing(facts).values()) == {'missing'}
    assert facts['steps'] == [] and facts['tiers'] == [] and facts['pathtrace'] == []
    assert facts['speed'] is None and facts['confirm'] is None and facts['toolchain'] is None
    assert facts['run']['kind'] == 'unknown' and facts['run']['state'] == 'running'
    assert facts['send_back'] == ['summary.md', 'summary.json']

    assert summary.main([str(tmp_path)]) == 0
    data = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))
    assert (data['schema'], data['kind']) == (1, 'summary')
    text = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert text.startswith('# Run summary: unknown')
    assert '## Not available' in text
    assert '- bench/table.json: missing' in text
    assert 'No step recorded.' in text
    assert not list(tmp_path.glob('.*.tmp'))


def test_folder_with_every_input(full):
    facts = summary.collect(full)
    assert facts['missing'] == []

    run = facts['run']
    assert (run['kind'], run['commit'], run['dirty'], run['host'], run['python']) == ('chip', 'abc123', 'no', 'box',
                                                                                     '3.12.3')
    assert (run['started'], run['finished'], run['state']) == ('2026-01-02T03:04:05Z', '2026-01-02T09:00:00Z',
                                                               'finished')
    assert [row['name'] for row in facts['steps']] == ['preflight', 'static', 'simulator', 'bench-fused']
    assert facts['stopped_at'] is None                          # the failed step had policy continue

    cpu, first = facts['tiers']
    assert (cpu['tier'], cpu['tests'], cpu['passed'], cpu['failed'], cpu['error'], cpu['skipped']) == (
        'cpu', 100, 90, 7, 1, 2)
    assert len(cpu['causes']) == summary.TOP_CAUSES
    assert cpu['causes'][0]['message'] == 'bad value 1'
    assert first['tier'] == 'first-g2' and first['causes'] == []

    scene, = facts['speed']['scenes']
    assert scene['scene'] == 'boxstack'
    rows = {row['label']: row for row in scene['rows']}
    assert rows['MuJoCo CPU']['baseline'] is True
    assert rows['fused']['vs_baseline'] == 5.0
    # A row without a ratio status (a table from before eligibility) gets no ratio: it is never recomputed.
    assert rows['g2']['vs_baseline'] is None and rows['g2']['ratio_status'] == 'not given by the table'
    assert rows['fused']['best_nenv'] == 4096

    ok, failed = facts['pathtrace']                              # notes.json is not a timing report
    assert (ok['device'], ok['nenv'], ok['spp'], ok['resident'], ok['mean_frame_s']) == ('trainium', 8, 4, 'on',
                                                                                         0.125)
    assert ok['error'] is None
    assert failed['error'] == 'CapacityError: too many samples' and failed['mean_frame_s'] is None

    assert facts['confirm']['counts'] == {'passed': 3, 'failed': 1, 'not run': 2}   # the total is kept apart
    assert facts['confirm']['total'] == 6
    assert [item['id'] for item in facts['confirm']['failed']] == ['packed-kernel-outputs']
    assert facts['toolchain']['devices']['trainium'] == 'no Trainium device'

    send = facts['send_back']
    for name in ('run.env', 'steps.tsv', 'logs/', 'junit/', 'triage-cpu.md', 'triage-cpu.json', 'toolchain.json',
                 'bench/table.json', 'bench/fused.json', 'pathtrace/', 'confirm-status.json', 'summary.md'):
        assert name in send
    assert 'venv/' not in send
    assert len(send) == len(set(send))


def test_markdown_of_every_input(full):
    assert summary.main([str(full)]) == 0
    text = (full / 'summary.md').read_text(encoding='utf-8')
    for heading in ('# Run summary: chip', '## Run', '## Steps', '## Tests per tier', '## Speed', '### boxstack',
                    '## Path tracer', '## Items a run must confirm', '## Toolchain', '## What to send back',
                    '## Not available'):
        assert heading in text
    assert '- commit: abc123' in text
    assert '| 04 | bench-fused | passed | 0 | 600 | logs/04-bench-fused.log | bench/fused.json |' in text
    assert '| 03 | simulator | skipped | - | - | - | ran on a CPU machine |' in text
    assert '| cpu | 100 | 90 | 7 | 1 | 2 |' in text
    assert 'tests/rigid/test_b.py::test_x[1\\|2]' in text        # pipes inside a cell are escaped
    assert 'bad value 5' in text and 'bad value 6' not in text  # five causes per tier
    assert '| fused | 250,000 | 4096 | 250,000 | 4096 | 5.00x | passed |' in text
    assert '| MuJoCo CPU (baseline) | 50,000 | 1024 | 50,000 | 1024 | 1.00x | - |' in text
    assert '| g2 | 75,000 | 1024 | - | - | withheld: not given by the table | not run |' in text
    assert '| trainium | pathtrace_room.xml | 8 | 4 | on | 41.250 | 0.125 | 1,234,567 | - |' in text
    assert 'CapacityError: too many samples' in text
    assert 'Counts: failed 1, not run 2, passed 3 (total 6).' in text
    assert 'packed-kernel-outputs' in text
    assert '- device trainium: no Trainium device' in text
    assert 'Every input was read.' in text
    assert 'The run stopped' not in text
    data = json.loads((full / 'summary.json').read_text(encoding='utf-8'))
    assert (data['schema'], data['kind'], data['missing'], data['stopped_at']) == (1, 'summary', [], None)
    assert [tier['tier'] for tier in data['tiers']] == ['cpu', 'first-g2']
    assert data['speed']['baseline'] == 'MuJoCo CPU'
    assert data['confirm']['failed'][0]['id'] == 'packed-kernel-outputs'


def test_stopped_run(tmp_path):
    _write(tmp_path / 'run.env', 'kind=cpu\ndirty=1\n')
    _steps(tmp_path,
           ('01', 'preflight', 'stop', 'passed', '0', '2026-01-02T03:04:06Z', '1', 'logs/01-preflight.log', ''),
           ('02', 'install', 'stop', 'failed', '1', '2026-01-02T03:04:07Z', '30', 'logs/02-install.log', ''))
    facts = summary.collect(tmp_path)
    assert facts['stopped_at'] == 'install'
    assert facts['run']['dirty'] == 'yes'
    assert facts['run']['state'] == 'running'
    text = summary.render(facts)
    assert 'The run stopped at step install.' in text
    assert 'state: running' in text


def test_failed_stop_step_followed_by_skips_still_stopped(tmp_path):
    _steps(tmp_path,
           ('01', 'first-g2', 'stop', 'failed', '1', '2026-01-02T03:04:06Z', '5', 'logs/01-first-g2.log', ''),
           ('02', 'chip', 'continue', 'skipped', '-', '-', '-', '-', 'not selected'))
    assert summary.collect(tmp_path)['stopped_at'] == 'first-g2'


def test_failed_continue_step_is_not_a_stop(tmp_path):
    _steps(tmp_path,
           ('01', 'cpu', 'continue', 'failed', '1', '2026-01-02T03:04:06Z', '5', 'logs/01-cpu.log', ''),
           ('02', 'examples', 'continue', 'passed', '0', '2026-01-02T03:05:06Z', '5', 'logs/02-examples.log', ''))
    assert summary.collect(tmp_path)['stopped_at'] is None


def test_bad_inputs_are_listed_and_never_raise(tmp_path):
    _write(tmp_path / 'steps.tsv', 'not\ta\theader\n')
    _write(tmp_path / 'triage-cpu.json', '{"totals": ')
    _json(tmp_path / 'triage-examples.json', {'totals': {'tests': 'many', 'passed': -3}, 'causes': 'none'})
    _json(tmp_path / 'toolchain.json', ['not', 'an', 'object'])
    _json(tmp_path / 'confirm-status.json', {'counts': 'odd', 'items': [{'id': 'x', 'status': 'failed'}, 7]})
    _json(tmp_path / 'bench' / 'table.json', {'scenes': {'boxstack': {'rows': [{'best': 'fast'}, 3]}}})
    _write(tmp_path / 'pathtrace' / 'trainium.json', b'\xff\xfe'.decode('latin-1'))
    (tmp_path / 'run.env').mkdir()                               # a folder where a file should be

    facts = summary.collect(tmp_path)
    missing = _missing(facts)
    assert missing['steps.tsv'].startswith('ValueError')
    assert missing['triage-cpu.json'].startswith('JSONDecodeError')
    assert missing['toolchain.json'].startswith('ValueError')
    assert 'run.env' in missing
    assert 'pathtrace/trainium.json' in missing
    examples, = facts['tiers']                                   # odd values become zero, odd causes are dropped
    assert (examples['tier'], examples['tests'], examples['passed'], examples['causes']) == ('examples', 0, 0, [])
    assert facts['confirm']['counts'] == {'failed': 1}            # counted from the items when no counts are given
    assert facts['speed']['scenes'][0]['rows'][0]['best'] is None

    assert summary.main([str(tmp_path)]) == 0
    text = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert '- steps.tsv: ValueError' in text
    assert '- triage-cpu.json: JSONDecodeError' in text


def test_render_never_raises_on_odd_facts():
    assert summary.render({}).startswith('# Run summary: unknown')
    text = summary.render({'run': 'odd', 'steps': 'odd', 'tiers': [1, {'tier': 'cpu', 'causes': [2]}],
                           'speed': {'scenes': [{'scene': 's', 'rows': 'odd'}]}, 'pathtrace': [None],
                           'confirm': {'counts': [], 'failed': [3]}, 'toolchain': {'devices': 'odd'},
                           'send_back': 'odd', 'missing': [5]})
    assert '## Not available' in text
    assert summary.render(None).startswith('# Run summary')


def test_read_env(tmp_path):
    path = _write(tmp_path / 'run.env', '# comment\n\nkind=cpu\nnote=a=b\nnot a pair\nkind=chip\n root = /x \n')
    assert summary.read_env(path) == {'kind': 'chip', 'note': 'a=b', 'root': '/x'}
    with pytest.raises(OSError):
        summary.read_env(tmp_path / 'absent.env')


def test_read_steps_pads_and_cuts_rows(tmp_path):
    rows = '\n01\tone\tstop\tpassed\n\n02\ttwo\t-\tskipped\t-\t-\t-\t-\tn\textra\n'
    path = _write(tmp_path / 'steps.tsv', HEADER + rows)
    one, two = summary.read_steps(path)
    assert one['name'] == 'one' and one['note'] == '' and one['log'] == ''
    assert two['note'] == 'n'
    assert list(two) == list(summary.STEPS_HEADER)
    with pytest.raises(ValueError):
        summary.read_steps(_write(tmp_path / 'bad.tsv', 'index\tname\n'))


def test_main_refuses_a_missing_folder(tmp_path, capsys):
    assert summary.main([str(tmp_path / 'absent')]) == 2
    assert 'not a folder' in capsys.readouterr().err


# The speed facts follow the table's eligibility; a flagged run or a failed check never gives a ratio -----------------

def _bench_results(tmp_path, cpu_nonfinite=0, finite=True):
    """A results folder whose bench/table.json bench_table.py made from a flagged fast run (the review's case)."""
    from tools.release_run import bench_table

    results = tmp_path / 'R'
    cpu = _json(tmp_path / 'cpu.json', {'schema': 1, 'kind': 'mujoco_cpu', 'runs': [
        {'scene': 'arm', 'nenv': 128, 'env_steps_per_s': 100, 'nonfinite_envs': cpu_nonfinite}]})
    sim = _json(tmp_path / 'sim.json', {'schema': 1, 'kind': 'neuron_sim', 'runs': [
        {'scene': 'arm', 'nenv': 128, 'env_steps_per_s': 200, 'flags_nonzero': 0, 'flags_set': {}},
        {'scene': 'arm', 'nenv': 8192, 'env_steps_per_s': 500, 'flags_nonzero': 1, 'flags_set': {'BAD_STATE': 1}}],
        'checks': [{'scene': 'arm', 'nenv': 4, 'steps': 50, 'finite': finite, 'qpos_max_abs_error': 0.0001,
                    'qvel_max_abs_error': 0.002}]})
    table = bench_table.collect([str(sim)], str(cpu))
    _json(results / 'bench' / 'table.json', table)
    return results


def _speed_rows(results):
    scene, = summary.collect(results)['speed']['scenes']
    return {row['label']: row for row in scene['rows']}


def test_speed_ratio_excludes_a_flagged_run(tmp_path):
    results = _bench_results(tmp_path)
    row = _speed_rows(results)['sim']
    assert (row['best'], row['best_nenv']) == (500.0, 8192)
    assert (row['eligible_best'], row['eligible_nenv']) == (200.0, 128)
    assert row['vs_baseline'] == pytest.approx(2.0) and row['ratio_status'] == 'ok'
    summary.main([str(results)])
    assert '| sim | 500 | 8192 | 200 | 128 | 2.00x | passed |' in (results / 'summary.md').read_text(encoding='utf-8')


@pytest.mark.parametrize('cpu_nonfinite, finite, status', [(3, True, 'baseline has no eligible run'),
                                                            (0, False, 'check failed')])
def test_speed_ratio_is_withheld_in_both_outputs(tmp_path, cpu_nonfinite, finite, status):
    results = _bench_results(tmp_path, cpu_nonfinite, finite)
    table = json.loads((results / 'bench' / 'table.json').read_text(encoding='utf-8'))
    table_row = table['scenes']['arm']['rows'][1]
    assert table_row['vs_baseline'] is None and table_row['ratio_status'] == status
    row = _speed_rows(results)['sim']
    assert row['vs_baseline'] is None and row['ratio_status'] == status
    summary.main([str(results)])
    text = (results / 'summary.md').read_text(encoding='utf-8')
    assert f'| sim | 500 | 8192 | 200 | 128 | withheld: {status} |' in text
    assert '5.00x' not in text and '2.00x' not in text
    assert json.loads((results / 'summary.json').read_text(encoding='utf-8'))['speed']['scenes'][0]['rows'][1][
        'vs_baseline'] is None
