"""The manifest's ``wired`` field follows the by-name wiring the Sim uses, and only that.

Each test writes a tiny package under tmp_path and runs ``tools/build_manifest.py`` on it. The tool only
reads source, so the trees are never imported.
"""

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'tools' / 'build_manifest.py'


@pytest.fixture(scope='module')
def tool():
    """The generator, loaded from its file. A broken generator fails these tests, not the collection."""
    spec = importlib.util.spec_from_file_location('build_manifest_wired', TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _write(root, files):
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip('\n'))


def _unit(name):
    return f'''
        from neuron_sim.ops.operator import Operator

        OPERATOR = Operator(name="{name}", summary="{name}.", host=("{name}_value",))


        def {name}_value():
            return 1
        '''


def _wired(tool, tmp_path, files, names):
    """``{name: wired}`` for the units ``names`` (each written as a single module under ``neuron_sim/topic/``)."""
    tree = {'neuron_sim/__init__.py': '', 'neuron_sim/sim.py': 'from neuron_sim.topic import solver\n',
            'neuron_sim/topic/__init__.py': ''}
    tree.update({f'neuron_sim/topic/{name}.py': _unit(name) for name in names})
    tree.update(files)
    _write(tmp_path, tree)
    tool._TREES.clear()
    tool._NESTED_IMPORT.clear()
    units, rows, problems = tool.collect(str(tmp_path))
    assert not problems and all(not unit.problems for unit in units), problems
    return {name: rows[name]['wired'] for name in names}


def test_literal_names_constants_and_forwarding_helpers_are_followed(tool, tmp_path):
    solver = '''
        from neuron_sim import ops

        NAME = "by_constant"


        def _call(model, name, *values):
            return ops.reference(name)(*values)


        def step(model):
            ops.run("by_literal", model)
            ops.locate(NAME, "host")
            _call(model, "by_helper")
            ops.get("only_read")
            ops.label("only_labelled", "kernel")
        '''
    wired = _wired(tool, tmp_path, {'neuron_sim/topic/solver.py': solver},
                   ('by_literal', 'by_constant', 'by_helper', 'only_read', 'only_labelled', 'never_named'))
    assert wired == {'by_literal': True, 'by_constant': True, 'by_helper': True, 'only_read': False,
                     'only_labelled': False, 'never_named': False}


def test_binding_segments_and_segment_constants_are_followed(tool, tmp_path):
    solver = '''
        from neuron_sim.types import Binding

        SEGMENT = "by_segment"
        EXTRA = Binding("by_binding", ("a",), ("b",))
        '''
    wired = _wired(tool, tmp_path, {'neuron_sim/topic/solver.py': solver}, ('by_segment', 'by_binding', 'other'))
    assert wired == {'by_segment': True, 'by_binding': True, 'other': False}


def test_table_rows_run_by_name_are_followed_and_entry_or_standalone_rows_are_not(tool, tmp_path):
    solver = '''
        from neuron_sim.runtime.attach import Stage


        def _host(**kw):
            return kw


        OPERATORS = {
            "term_row": Stage("after"),
            "tool_row": Stage("tool", reads={"sim": "sim"}),
            "query_row": Stage(mode="query"),
            "entry_row": Stage("tool", reads={"sim": "sim"}, entry=_host),
            "step_row": Stage("step", option="flag"),
            "standalone_row": Stage("standalone", reason="called by name only"),
        }
        '''
    names = ('term_row', 'tool_row', 'query_row', 'entry_row', 'step_row', 'standalone_row')
    wired = _wired(tool, tmp_path, {'neuron_sim/topic/solver.py': solver}, names)
    assert wired == {'term_row': True, 'tool_row': True, 'query_row': True, 'entry_row': False,
                     'step_row': False, 'standalone_row': False}


def test_by_name_edges_count_only_from_modules_the_sim_reaches(tool, tmp_path):
    files = {
        'neuron_sim/topic/solver.py': 'VALUE = 1\n',
        'neuron_sim/topic/wiring/__init__.py': '',
        'neuron_sim/topic/wiring/unused.py': 'from neuron_sim import ops\n\n\ndef f():\n    ops.run("named")\n',
    }
    assert _wired(tool, tmp_path, files, ('named',)) == {'named': False}


def test_a_unit_reached_by_name_passes_the_reach_on_to_what_it_imports(tool, tmp_path):
    outer = textwrap.dedent(_unit('outer')) + '\n\nfrom neuron_sim.topic import inner  # noqa: E402\n'
    files = {
        'neuron_sim/topic/solver.py': 'from neuron_sim import ops\n\n\ndef f():\n    ops.run("outer")\n',
        'neuron_sim/topic/outer.py': outer,
    }
    assert _wired(tool, tmp_path, files, ('inner',)) == {'inner': True}


def test_standalone_is_written_for_an_unreached_unit_and_refused_on_a_reached_one(tool, tmp_path):
    def unit(name):
        return _unit(name).replace(f'host=("{name}_value",))', f'host=("{name}_value",), standalone=True)')

    tree = {'neuron_sim/__init__.py': '', 'neuron_sim/topic/__init__.py': '',
            'neuron_sim/sim.py': 'from neuron_sim import ops\n\n\ndef f():\n    ops.run("reached")\n',
            'neuron_sim/topic/alone.py': unit('alone'), 'neuron_sim/topic/reached.py': unit('reached')}
    _write(tmp_path, tree)
    tool._TREES.clear()
    tool._NESTED_IMPORT.clear()
    _, rows, problems = tool.collect(str(tmp_path))
    assert rows['alone']['standalone'] is True and rows['alone']['wired'] is False
    assert 'reached' not in rows
    assert [message for _, _, message in problems] == [
        'reached is declared standalone=True but the Sim reaches it; drop standalone']
