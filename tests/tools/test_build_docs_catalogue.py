"""The docs catalogue generator reads operator tables statically and writes examples that attach.

The small tests write source trees under tmp_path and read them with the generator's own functions; nothing in
those trees is imported. The last tests read the real repository: the generator imports nothing from the package,
so they need neither NumPy nor a device.
"""

import ast
import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'tools' / 'build_docs_catalogue.py'
PBD_SOLVER = ROOT / 'neuron_sim' / 'pbd' / 'solver.py'
DYNAMIC_TOPOLOGY = ROOT / 'neuron_sim' / 'pbd' / 'wiring' / 'pbd_dynamic_topology.py'
MULTIRATE = ROOT / 'neuron_sim' / 'pbd' / 'wiring' / 'pbd_multirate.py'
PACKAGE = 'neuron_sim.topic'


@pytest.fixture(scope='module')
def tool():
    """The generator, loaded from its file. A broken generator fails these tests, not the collection."""
    spec = importlib.util.spec_from_file_location('build_docs_catalogue', TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    bytecode = sys.dont_write_bytecode             # the generator switches bytecode writing off when loaded
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)
        sys.dont_write_bytecode = bytecode


def _source(text):
    """Source text as written to disk: dedented, with the leading blank lines removed."""
    return textwrap.dedent(text).lstrip('\n')


def write(root, files):
    """Write a source tree under `root`; empty package files are added unless given."""
    files = {'neuron_sim/__init__.py': '', 'neuron_sim/topic/__init__.py': '', **files}
    for relpath, text in files.items():
        path = Path(root) / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_source(text))
    return Path(root)


def parse(root, relpath):
    return ast.parse((Path(root) / relpath).read_text(), filename=relpath)


def expression(text):
    """The syntax node of one Python expression."""
    return ast.parse(text, mode='eval').body


def source_constant(path, name):
    """The literal value of a top-level ``name = ...`` of a source file, read independently of the generator."""
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f'{path} has no top-level {name}')


PARTS = """
    EDGES = ('edge_a', 'edge_b')
    HISTORY = ('history_a',)
    CHAINED = (*EDGES, 'chained')
    COUNT = 3
    """

NESTED = """
    from neuron_sim.topic import parts

    DEEPER = parts.HISTORY + ('deeper',)
    """

SOLVER = """
    from types import MappingProxyType

    from neuron_sim.topic import nested, parts
    from neuron_sim.topic.parts import HISTORY
    from .parts import EDGES as SHAPES

    LOCAL = ('local_a', 'local_b')
    PAIR = LOCAL + ('local_c',)

    _CARRIED = MappingProxyType({
        'literal': ('one', 'two'),
        'added': LOCAL + ('three',),
        'starred': ('first', *LOCAL),
        'named': PAIR,
        'module': parts.EDGES + parts.HISTORY,
        'module_starred': ('tick', *parts.HISTORY),
        'chained': parts.CHAINED,
        'through_two': nested.DEEPER,
        'from_import': HISTORY,
        'relative_alias': SHAPES,
        'not_strings': parts.COUNT,
        'missing': parts.NOWHERE,
        'unknown_module': elsewhere.EDGES,
        'call': tuple(LOCAL),
        **{'spread': ('ignored',)},
    })
    """


@pytest.fixture
def tree_root(tmp_path):
    return write(tmp_path, {'neuron_sim/topic/parts.py': PARTS, 'neuron_sim/topic/nested.py': NESTED,
                            'neuron_sim/topic/solver.py': SOLVER})


def resolver(tool, root, tree):
    return (root, tool.module_imports(tree, PACKAGE), PACKAGE, {})


# ----------------------------------------------------------------------------------------------- string_tuple


def test_string_tuple_reads_literals_sums_and_starred_names(tool, tree_root):
    tree = parse(tree_root, 'neuron_sim/topic/solver.py')
    assert tool.string_tuple(expression("('a', 'b')"), tree) == ('a', 'b')
    assert tool.string_tuple(expression("['a']"), tree) == ('a',)
    assert tool.string_tuple(expression("LOCAL + ('c',)"), tree) == ('local_a', 'local_b', 'c')
    assert tool.string_tuple(expression("('x', *LOCAL)"), tree) == ('x', 'local_a', 'local_b')
    assert tool.string_tuple(expression('PAIR'), tree) == ('local_a', 'local_b', 'local_c')
    assert tool.string_tuple(expression("('a', 1)"), tree) is None
    assert tool.string_tuple(expression('tuple(LOCAL)'), tree) is None
    assert tool.string_tuple(None, tree) is None


def test_string_tuple_follows_module_names_only_with_a_resolver(tool, tree_root):
    tree = parse(tree_root, 'neuron_sim/topic/solver.py')
    resolve = resolver(tool, tree_root, tree)
    assert tool.string_tuple(expression('parts.EDGES'), tree) is None
    assert tool.string_tuple(expression('parts.EDGES'), tree, resolve=resolve) == ('edge_a', 'edge_b')
    assert tool.string_tuple(expression('parts.EDGES + parts.HISTORY'), tree, resolve=resolve) == (
        'edge_a', 'edge_b', 'history_a')
    assert tool.string_tuple(expression("('tick', *parts.HISTORY)"), tree, resolve=resolve) == (
        'tick', 'history_a')
    assert tool.string_tuple(expression('parts.CHAINED'), tree, resolve=resolve) == ('edge_a', 'edge_b', 'chained')
    assert tool.string_tuple(expression('nested.DEEPER'), tree, resolve=resolve) == ('history_a', 'deeper')
    assert tool.string_tuple(expression('HISTORY'), tree, resolve=resolve) == ('history_a',)
    assert tool.string_tuple(expression('SHAPES'), tree, resolve=resolve) == ('edge_a', 'edge_b')
    assert tool.string_tuple(expression('parts.COUNT'), tree, resolve=resolve) is None
    assert tool.string_tuple(expression('parts.NOWHERE'), tree, resolve=resolve) is None
    assert tool.string_tuple(expression('elsewhere.EDGES'), tree, resolve=resolve) is None


def test_string_tuple_stops_at_the_depth_limit(tool, tmp_path):
    steps = tool.MAX_DEPTH + 3
    chain = ''.join(f'NAME_{index} = NAME_{index + 1}\n' for index in range(steps)) + f"NAME_{steps} = ('end',)\n"
    root = write(tmp_path, {'neuron_sim/topic/solver.py': chain})
    tree = parse(root, 'neuron_sim/topic/solver.py')
    assert tool.string_tuple(expression(f'NAME_{steps - 1}'), tree) == ('end',)
    assert tool.string_tuple(expression('NAME_0'), tree) is None


def test_string_tuple_survives_modules_that_name_each_other(tool, tmp_path):
    root = write(tmp_path, {
        'neuron_sim/topic/one.py': 'from neuron_sim.topic import two\n\nLOOP = two.LOOP\n',
        'neuron_sim/topic/two.py': 'from neuron_sim.topic import one\n\nLOOP = one.LOOP\n',
        'neuron_sim/topic/solver.py': 'from neuron_sim.topic import one\n',
    })
    tree = parse(root, 'neuron_sim/topic/solver.py')
    assert tool.string_tuple(expression('one.LOOP'), tree, resolve=resolver(tool, root, tree)) is None


# ----------------------------------------------------------------------------------------------- name_table


def test_name_table_reads_every_value_form(tool, tree_root):
    tree = parse(tree_root, 'neuron_sim/topic/solver.py')
    table = tool.name_table(tree, '_CARRIED', resolver(tool, tree_root, tree))
    assert table == {
        'literal': ('one', 'two'),
        'added': ('local_a', 'local_b', 'three'),
        'starred': ('first', 'local_a', 'local_b'),
        'named': ('local_a', 'local_b', 'local_c'),
        'module': ('edge_a', 'edge_b', 'history_a'),
        'module_starred': ('tick', 'history_a'),
        'chained': ('edge_a', 'edge_b', 'chained'),
        'through_two': ('history_a', 'deeper'),
        'from_import': ('history_a',),
        'relative_alias': ('edge_a', 'edge_b'),
        'not_strings': None,
        'missing': None,
        'unknown_module': None,
        'call': None,
    }


def test_name_table_without_a_resolver_leaves_module_names_unread(tool, tree_root):
    tree = parse(tree_root, 'neuron_sim/topic/solver.py')
    table = tool.name_table(tree, '_CARRIED')
    assert table['literal'] == ('one', 'two')
    assert table['added'] == ('local_a', 'local_b', 'three')
    assert table['module'] is None
    assert table['from_import'] is None
    assert tool.name_table(tree, 'ABSENT') == {}


def test_variant_inputs_reads_the_third_element(tool, tmp_path):
    solver = """
        from neuron_sim.topic import parts

        _VARIANTS = {
            'plain': (step, ('mixed',), ('colors', 'iterations'), ()),
            'spread': (step, ('mixed',), ('iterations', *parts.EDGES), ('tolerance',)),
            'none': (step, ('mixed',), (), ()),
            'opaque': (step, ('mixed',), make(), ()),
            'short': (('cloth', 'rigid'), ()),
        }
        """
    root = write(tmp_path, {'neuron_sim/topic/parts.py': PARTS, 'neuron_sim/topic/solver.py': solver})
    tree = parse(root, 'neuron_sim/topic/solver.py')
    assert tool.variant_inputs(tree, '_VARIANTS', resolver(tool, root, tree)) == {
        'plain': ('colors', 'iterations'), 'spread': ('iterations', 'edge_a', 'edge_b'), 'none': (),
        'opaque': None}


# ----------------------------------------------------------------------------------------------- required_constants


REQUIRED_SOLVER = """
    from neuron_sim.topic import helpers


    def entry(sim, alpha, beta=1.0, *, gamma, delta=None):
        return sim
    """

HELPERS = """
    def apply(sim, alpha=0.5, beta=None):
        return sim
    """

REFERENCE = """
    def run(positions, alpha, beta=2.0):
        return positions
    """


@pytest.fixture
def required_root(tmp_path):
    return write(tmp_path, {'neuron_sim/topic/solver.py': REQUIRED_SOLVER, 'neuron_sim/topic/helpers.py': HELPERS,
                            'neuron_sim/topic/op/__init__.py': '', 'neuron_sim/topic/op/reference.py': REFERENCE})


def required(tool, root, constants, entry, reads=None, operator=None):
    tree = parse(root, 'neuron_sim/topic/solver.py')
    row = tool.Row('after', None, None, '', 1, constants, reads, None if entry is None else expression(entry))
    return tool.required_constants(root, row, operator, tool.module_imports(tree, PACKAGE), PACKAGE, {})


def test_required_constants_names_only_constants_without_a_default(tool, required_root):
    assert required(tool, required_root, ('alpha', 'beta', 'gamma', 'delta'), 'entry') == ('alpha', 'gamma')
    assert required(tool, required_root, ('alpha', 'beta'), 'helpers.apply') == ()
    assert required(tool, required_root, ('one',), 'entry', reads={'alpha': 'const.one'}) == ('one',)
    assert required(tool, required_root, ('one',), 'entry', reads={'beta': 'const.one'}) == ()


def test_required_constants_reads_the_reference_when_the_entry_forwards(tool, required_root):
    operator = tool.Operator('op', {'module': 'neuron_sim.topic.op', 'shape': 'package', 'reference': ('run',)},
                             tool.Vocabulary())
    assert required(tool, required_root, ('alpha', 'beta'), None, operator=operator) == ('alpha',)
    assert required(tool, required_root, ('alpha',), None, operator=None) is None


def test_required_constants_of_unreadable_rows(tool, required_root):
    assert required(tool, required_root, None, 'entry') is None
    assert required(tool, required_root, (), 'entry') == ()
    assert required(tool, required_root, ('alpha',), 'helpers.missing') is None
    assert required(tool, required_root, ('alpha',), 'factory()') is None


# ----------------------------------------------------------------------------------------------- reach_text


def vocabulary(tool):
    words = tool.Vocabulary()
    words.modes = ('step', 'before', 'after', 'reset', 'query', 'tool', 'standalone')
    words.terms = ('before', 'after', 'reset')
    return words


def operator(tool, name, topic='topic'):
    return tool.Operator(name, {'topic': topic}, tool.Vocabulary())


def test_reach_text_of_a_term_row(tool):
    row = tool.Row('after', None, None, '', 1, ('alpha', 'beta'))
    row.uses, row.fields, row.carried = ('alpha',), ('gain',), ('history', 'count')
    tables = {'topic': ('neuron_sim/topic/solver.py', {'op': row}, None)}
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        'term, after the step: `Options(gain=..., terms=[ns.ops.Use("op", alpha=...)], '
        'carried={"history": ..., "count": ...})`')
    row.uses, row.fields, row.carried = (), (), None
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        'term, after the step: `Options(terms=["op"], carried={...})`')


def test_reach_text_of_a_step_row_with_carried_fields_and_inputs(tool):
    row = tool.Row('step', 'advance', "'op'", '', 1, advance='op')
    row.inputs, row.carried = ('colors', 'iterations'), ('edge_id', 'edge_valid')
    tables = {'topic': ('neuron_sim/topic/solver.py', {'op': row}, None)}
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        'in the step: `Options(advance=\'op\', advance_inputs={"colors": ..., "iterations": ...}, '
        'carried={"edge_id": ..., "edge_valid": ...})`')
    row.inputs, row.carried = None, None
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        "in the step: `Options(advance='op', advance_inputs={...}, carried={...})`")
    row.inputs, row.carried = (), ()
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == "in the step: `Options(advance='op')`"


def test_reach_text_of_step_rows_without_a_value(tool):
    tables = {'topic': ('neuron_sim/topic/solver.py', {'plain': tool.Row('step', None, None, '', 1),
                                                       'switch': tool.Row('step', 'plan', None, '', 2)}, None)}
    assert tool.reach_text(operator(tool, 'plain'), tables, vocabulary(tool)) == 'in the step'
    assert tool.reach_text(operator(tool, 'switch'), tables, vocabulary(tool)) == (
        'in the step when `Options(plan=...)` is set')


def test_reach_text_of_a_valueless_step_row_names_the_fields_it_needs(tool):
    row = tool.Row('step', 'conveyor', None, '', 1)
    row.fields = ('noslip_iterations',)
    tables = {'topic': ('neuron_sim/topic/solver.py', {'op': row}, None)}
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        'in the step: `Options(conveyor=..., noslip_iterations=...)`')


def test_reach_text_of_a_term_prints_nested_fields_as_a_call(tool):
    row = tool.Row('after', None, None, '', 1)
    row.fields = ('sleep.contacts', 'method', 'sleep.targets')
    tables = {'topic': ('neuron_sim/topic/solver.py', {'op': row}, None)}
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        'term, after the step: `Options(sleep=Sleep(..., contacts=..., targets=...), method=..., terms=["op"])`')


def test_status_word_of_host_code_without_a_kernel(tool):
    words = vocabulary(tool)
    words.verified, words.host_code = {'reference': 'reference only', 'chip': 'verified on Trainium'}, 'host code'
    host = tool.Operator('h', {'topic': 'topic', 'status': 'reference'}, words)
    chip = tool.Operator('c', {'topic': 'topic', 'status': 'chip'}, words)
    kernel = tool.Operator('k', {'topic': 'topic', 'status': 'reference', 'kernel': ('build',),
                                 'reference': ('k',)}, words)
    assert tool.status_word(host, words) == 'host code'
    assert tool.status_word(chip, words) == 'verified on Trainium'
    assert tool.status_word(kernel, words) == 'reference only'


def test_status_word_of_a_kernel_without_a_reference(tool):
    words = vocabulary(tool)
    words.verified, words.kernel_only = {'reference': 'reference only'}, 'kernel not verified, no reference'
    lone = tool.Operator('k', {'topic': 'topic', 'status': 'reference', 'kernel': ('build',)}, words)
    both = tool.Operator('b', {'topic': 'topic', 'status': 'reference', 'kernel': ('build',), 'reference': ('b',)},
                         words)
    assert tool.status_word(lone, words) == 'kernel not verified, no reference'
    assert tool.status_word(both, words) == 'reference only'


def test_reach_text_prints_a_field_with_its_value_as_written(tool):
    row = tool.Row('step', 'pgs_contact', "'anisotropic'", '', 1)
    row.fields = ("method='pgs'",)
    tables = {'topic': ('neuron_sim/topic/solver.py', {'op': row}, None)}
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        "in the step: `Options(pgs_contact='anisotropic', method='pgs')`")
    assert tool.field_parts(('noslip_iterations', 'sleep=Sleep(..., bodies=...)')) == [
        'noslip_iterations=...', 'sleep=Sleep(..., bodies=...)']


def test_reach_text_of_a_step_row_the_plan_adds(tool):
    row = tool.Row('step', None, None, 'the step plan adds it only with a force sensor', 1)
    tables = {'topic': ('neuron_sim/topic/solver.py', {'op': row}, None)}
    assert tool.reach_text(operator(tool, 'op'), tables, vocabulary(tool)) == (
        'in the step; the step plan adds it only with a force sensor.')


def test_reach_text_of_query_and_tool_rows_names_required_constants(tool):
    query, action = tool.Row('query', None, None, '', 1), tool.Row('tool', None, None, '', 2)
    query.uses, action.uses = ('axes', 'max_substeps'), ()
    tables = {'topic': ('neuron_sim/topic/solver.py', {'q': query, 't': action}, None)}
    assert tool.reach_text(operator(tool, 'q'), tables, vocabulary(tool)) == (
        '`sim.query("q", axes=..., max_substeps=...)`')
    assert tool.reach_text(operator(tool, 't'), tables, vocabulary(tool)) == '`sim.tool("t")`'
    query.arguments = ('axes', 'radius')
    assert tool.reach_text(operator(tool, 'q'), tables, vocabulary(tool)) == (
        '`sim.query("q", axes=..., radius=..., max_substeps=...)`')
    query.arguments = None
    assert tool.reach_text(operator(tool, 'q'), tables, vocabulary(tool)) == (
        '`sim.query("q", axes=..., max_substeps=..., ...)`')


def test_reach_text_of_standalone_rows_follows_the_invocation(tool):
    rows = {name: tool.Row('standalone', None, None, 'no step runs it', line)
            for line, name in enumerate(('host', 'ports', 'ported', 'emitted', 'entry'), 1)}
    tables = {'topic': ('neuron_sim/topic/solver.py', rows, None)}
    manifest = {'host': {'host': ('describe',)}, 'ports': {'kernel': ('build',)}, 'ported': {'kernel': ('build',), 'reference': ('run',)},
                'emitted': {'kernel': ('emit',)}, 'entry': {'kernel': ('build',), 'device_entry': 'run',
                                                            'reference': ('run',)}}
    text = {name: tool.reach_text(tool.Operator(name, {'topic': 'topic', **fields}, tool.Vocabulary()), tables,
                                  vocabulary(tool)) for name, fields in manifest.items()}
    assert text['host'] == 'by name: `ns.ops.locate("host", "host")` holds `describe`. no step runs it'
    assert text['ports'] == ('by name: `kernel = ns.ops.build("ports", ...)`, then '
                             '`ns.ops.launch(kernel, device=..., **ports)`. no step runs it')
    assert text['ported'].startswith('by name: `ns.ops.run("ported", ...)` on cpu; '
                                     'on a device `kernel = ns.ops.build("ported", ...)`')
    assert text['emitted'].startswith('by name: `ns.ops.locate("emitted", "kernel")`')
    assert text['entry'] == 'by name: `ns.ops.run("entry", ...)`. no step runs it'


def test_step_rows_take_the_carried_fields_and_inputs_of_the_advance_they_select(tool, tmp_path):
    solver = """
        from types import MappingProxyType

        from neuron_sim.runtime.attach import Stage
        from neuron_sim.topic import parts

        _CARRIED = MappingProxyType({
            'graph': parts.EDGES + parts.HISTORY,
            'rates': ('tick', *parts.HISTORY),
            'term': ('kept',),
        })
        _VARIANTS = MappingProxyType({
            'graph': (step, ('distance',), ('budget',), ()),
            'rates': (step, ('mixed',), ('iterations', *parts.EDGES), ('tolerance',)),
            'plain': (step, ('mixed',), (), ()),
        })

        OPERATORS = {
            'graph': Stage('step', option='advance', value='graph'),
            'alias': Stage('step', option='advance', value='rates'),
            'plain': Stage('step', option='advance', value='plain'),
            'term': Stage('after', constants=(), entry=None),
            'base': Stage('step', option='plan', value="Plan(mode='batch')"),
        }
        """
    root = write(tmp_path, {'neuron_sim/topic/parts.py': PARTS, 'neuron_sim/topic/solver.py': solver})
    words = vocabulary(tool)
    findings = tool.Findings()
    tables = tool.read_tables(root, words, findings)
    assert not findings, findings.items
    tool.term_examples(root, {}, tables)
    rows = tables['topic'][1]
    assert rows['graph'].advance == 'graph'
    assert rows['graph'].carried == ('edge_a', 'edge_b', 'history_a')
    assert rows['graph'].inputs == ('budget',)
    assert rows['alias'].carried == ('tick', 'history_a')
    assert rows['alias'].inputs == ('iterations', 'edge_a', 'edge_b')
    assert rows['plain'].carried == () and rows['plain'].inputs == ()
    assert rows['term'].carried == ('kept',)
    assert rows['base'].advance is None and rows['base'].carried == () and rows['base'].inputs == ()
    assert tool.reach_text(operator(tool, 'alias'), tables, words) == (
        'in the step: `Options(advance=\'rates\', advance_inputs={"iterations": ..., "edge_a": ..., "edge_b": ...}, '
        'carried={"tick": ..., "history_a": ...})`')
    assert tool.reach_text(operator(tool, 'plain'), tables, words) == "in the step: `Options(advance='plain')`"
    assert tool.reach_text(operator(tool, 'base'), tables, words) == (
        'in the step: `Options(plan=Plan(mode=\'batch\'))`')


def test_reach_text_of_coupling_links_sequences_and_term_settings(tool):
    link = tool.Row('step', 'links', "('cable', 'rigid')", '', 1)
    sequence = tool.Row('step', 'force_terms', "('op',)", '', 2)
    sequence.selected = ('onset', 'rate')
    variant = tool.Row('step', 'variant', "'wet'", '', 3)
    variant.selected, variant.fields = ('alpha',), ('moisture',)
    term = tool.Row('after', None, None, '', 4)
    term.variant = ('support', 'particle')
    coupling = {'coupling': ('neuron_sim/coupling/solver.py', {'link': link, 'wet': variant}, None),
                'topic': ('neuron_sim/topic/solver.py', {'op': sequence, 'term': term}, None)}
    words = vocabulary(tool)
    assert tool.reach_text(operator(tool, 'link', 'coupling'), coupling, words) == (
        'in the step: `Options(ns.coupling.Link("cable", "rigid", ...))`')
    assert tool.reach_text(operator(tool, 'wet', 'coupling'), coupling, words) == (
        'in the step: `Options(variant=ns.ops.Use("wet", alpha=...), moisture=...)`')
    assert tool.reach_text(operator(tool, 'op'), coupling, words) == (
        'in the step: `Options(force_terms=(ns.ops.Use("op", onset=..., rate=...),))`')
    assert tool.reach_text(operator(tool, 'term'), coupling, words) == (
        'term, after the step: `Options(support="particle", terms=["term"])`')


def test_repository_reach_texts_name_links_sequences_and_settings(tool, repository):
    words, operators, tables = repository
    assert tool.reach_text(operators['cable_rigid_step'], tables, words) == (
        'in the step: `Options(ns.coupling.Link("cable", "rigid", ...))`')
    wet = tool.reach_text(operators['cloth_wet_anchor'], tables, words)
    assert 'variant=ns.ops.Use("cloth_wet_anchor", ' in wet and 'moisture=...' in wet
    for name, row in tables['mpm'][1].items():
        if row.mode == 'step' and row.selected:
            text = tool.reach_text(operators[name], tables, words)
            assert f'ns.ops.Use("{name}", ' in text
            if row.value.startswith('('):
                assert f'=(ns.ops.Use("{name}", ' in text
    assert 'support="particle"' in tool.reach_text(operators['sph_adaptive_support'], tables, words)
    assert 'advance="periodic"' in tool.reach_text(operators['sph_periodic_transport'], tables, words)


def test_repository_coupling_rows_name_their_link(tool, repository):
    words, operators, tables = repository
    rows = tables['coupling'][1]
    for name, row in rows.items():
        if row.mode in words.terms or row.option == 'variant':
            assert row.links, name
            text = tool.reach_text(operators[name], tables, words)
            assert 'ns.coupling.Link(' in text, (name, text)
            if not row.stepped:
                assert ' attached' in text and all(f'ns.{topic}.Options(...)' in text
                                                   for pair in row.links for topic in pair), (name, text)
    assert tool.reach_text(operators['pbd_cable_anchor'], tables, words) == (
        "in the step: `Options(ns.coupling.Link(\"cable\", \"pbd\", ...), variant='pbd_cable_anchor')`")
    assert rows['fem_cloth_heat'].stepped and 'temperature=...' in tool.reach_text(
        operators['fem_cloth_heat'], tables, words)
    assert not rows['fem_pbd_binding'].stepped
    assert rows['sph_cloth_cable_step'].links == (('sph', 'cloth'), ('cloth', 'cable'))
    wet = tool.reach_text(operators['cloth_wet_anchor'], tables, words)
    assert wet.startswith('in the step: `Options(ns.coupling.Link("cloth", "rigid", ...), variant=ns.ops.Use(')


def test_repository_calls_name_their_needed_keywords(tool, repository):
    words, operators, tables = repository
    assert tool.reach_text(operators['mpm_fiber_remesh'], tables, words).endswith('split=...)`')
    assert 'points=...' in tool.reach_text(operators['camera_lens'], tables, words)
    visibility = tool.reach_text(operators['render_visibility'], tables, words)
    assert all(f'{keyword}=...' in visibility for keyword in ('instances', 'near', 'far'))


# ----------------------------------------------------------------------------------------------- queries, tools, by name


CALLS = """
    from neuron_sim.runtime.attach import Stage
    from neuron_sim.topic import wiring


    def _state(*names):
        return {name: f'state.{name}' for name in names}


    def _frame(*names):
        return {'sim': 'sim', **_state(*names)}


    TERM_SWITCH = {'frames': ('pathtrace', 'ns.render.PathTrace(every=N)')}
    TERM_STATE = {'clip': ('lighting',)}
    CALL_ARGUMENTS = {'helper': ('scale',)}
    TOOL_CALL = {'restart': ('action', 'other')}
    CALL_STATE = {'probe': ('lighting',), 'layout': ('texture',)}
    CALL_DEVICE = {'restart': 'simulator'}


    class Options:
        lighting: bool = False
        texture: object = None

    OPERATORS = {
        'probe': Stage('query', reads={'sim': 'sim', 'start': 'const.begin'}, entry=wiring.probe),
        'layout': Stage('tool', reads={'sim': 'sim'}, entry=wiring.layout),
        'helper': Stage('query', reads={**_frame('mass', 'weight'), 'flag': 'const.flag'}, entry=wiring.helper),
        'restart': Stage('tool', reads={'sim': 'sim'}, entry=wiring.restart),
        'opaque': Stage('tool', reads={'sim': 'sim'}, entry=factory()),
        'frames': Stage('after', reads={'sim': 'sim'}, entry=wiring.frames),
        'plain': Stage('after', reads={'sim': 'sim'}, entry=wiring.frames),
        'clip': Stage('step', option='clip', reason='host only on cpu; trainium refuses it'),
    }
    """

WIRING = """
    def probe(sim, start, radius=1.0):
        return sim


    def layout(sim, groups, *, size, extra=None):
        return sim


    def helper(sim, mass, weight, flag, scale=2.0):
        return sim


    def restart(sim, action='checkpoint'):
        return sim


    def frames(sim):
        return sim
    """


@pytest.fixture
def calls(tool, tmp_path):
    root = write(tmp_path, {'neuron_sim/topic/solver.py': CALLS, 'neuron_sim/topic/wiring.py': WIRING})
    words = vocabulary(tool)
    findings = tool.Findings()
    tables = tool.read_tables(root, words, findings)
    assert not findings, findings.items
    tool.term_examples(root, {}, tables)
    return words, tables


def test_query_and_tool_rows_name_their_required_keywords(tool, calls):
    words, tables = calls
    rows = tables['topic'][1]
    assert rows['probe'].arguments == ('begin',)
    assert rows['layout'].arguments == ('groups', 'size')
    assert rows['helper'].arguments == ('flag', 'scale')        # CALL_ARGUMENTS adds a needed None-default keyword
    assert rows['restart'].arguments == ('action',)             # TOOL_CALL: the first of the exclusive keywords
    assert rows['opaque'].arguments is None
    assert tool.reach_text(operator(tool, 'opaque'), tables, words) == '`sim.tool("opaque", ...)`'


def test_query_and_tool_rows_name_the_options_and_device_they_need(tool, calls):
    words, tables = calls
    rows = tables['topic'][1]
    assert rows['probe'].state == (('lighting', 'True'),)       # CALL_STATE: a False default is shown as True
    assert rows['layout'].state == (('texture', '...'),)
    assert rows['restart'].device == 'simulator'                # CALL_DEVICE
    assert rows['helper'].state == () and rows['helper'].device is None
    assert tool.reach_text(operator(tool, 'probe'), tables, words) == (
        '`ns.topic.Options(lighting=True)` attached, then `sim.query("probe", begin=...)`')
    assert tool.reach_text(operator(tool, 'layout'), tables, words) == (
        '`ns.topic.Options(texture=...)` attached, then `sim.tool("layout", groups=..., size=...)`')
    assert tool.reach_text(operator(tool, 'restart'), tables, words) == (
        '`sim.tool("restart", action=...)` on device "simulator"')


def test_string_pairs_reads_dict_helpers(tool, tmp_path):
    root = write(tmp_path, {'neuron_sim/topic/solver.py': CALLS, 'neuron_sim/topic/wiring.py': WIRING})
    tree = parse(root, 'neuron_sim/topic/solver.py')
    assert tool.string_pairs(expression("{**_frame('mass', 'weight'), 'flag': 'const.flag'}"), tree) == {
        'sim': 'sim', 'mass': 'state.mass', 'weight': 'state.weight', 'flag': 'const.flag'}
    assert tool.string_pairs(expression("{**_state(name)}"), tree) == {}
    assert tool.string_pairs(expression("{**missing('a')}"), tree) == {}


def test_a_switched_term_shows_its_field_and_a_step_row_its_reason(tool, calls):
    words, tables = calls
    rows = tables['topic'][1]
    assert rows['frames'].switch == ('pathtrace', 'ns.render.PathTrace(every=N)')
    assert tool.reach_text(operator(tool, 'frames'), tables, words) == (
        'term, after the step: `Options(pathtrace=ns.render.PathTrace(every=N))`')
    assert tool.reach_text(operator(tool, 'plain'), tables, words) == 'term, after the step: `Options(terms=["plain"])`'
    assert tool.reach_text(operator(tool, 'clip'), tables, words) == (
        'in the step: `Options(clip=..., lighting=...)`; host only on cpu; trainium refuses it.')


def test_constraint_maximal_rows_name_the_rigid_call(tool):
    rows = {'joint': tool.Row('step', 'maximal', "Joint('point_line')", '', 1),
            'sweep': tool.Row('step', 'maximal', "Sweep(method='wake')", '', 2),
            'limits': tool.Row('step', 'maximal', "Joint('universal', params={'limits': ...})", '', 3)}
    tables = {'constraint': ('neuron_sim/constraint/solver.py', rows, None)}
    words = vocabulary(tool)

    def unit(name, **row):
        return tool.Operator(name, {'topic': 'constraint', 'status': 'reference', **row}, tool.Vocabulary())

    assert tool.reach_text(unit('joint'), tables, words) == (
        "in the step: `ns.rigid.Options(maximal=ns.rigid.MaximalBodies(..., "
        "joints=(ns.constraint.Joint('point_line', ...),)))` (device \"cpu\" only)")
    assert tool.reach_text(unit('sweep'), tables, words) == (
        "in the step: `ns.rigid.Options(maximal=ns.rigid.MaximalBodies(..., "
        "joints=ns.constraint.Sweep(joints, method='wake')))` (device \"cpu\" only)")
    assert "joints=(ns.constraint.Joint('universal', params={'limits': ...}),)" in tool.reach_text(
        unit('limits'), tables, words)
    # a unit with a kernel: the kernel's by-name call follows the cpu-only step call, whatever its status
    for status in ('simulator', 'reference'):
        simulated = unit('limits', status=status, kernel=('build', 'run'), device_entry='run')
        assert tool.reach_text(simulated, tables, words).endswith(
            '(device "cpu" only); kernel by name: `ns.ops.run("limits", ..., device="simulator")`')


@pytest.mark.parametrize('row,expected', [
    ({'host': ('save', 'restore')}, 'by name: `ns.ops.locate("op", "host")` holds `save`, `restore`'),
    ({'kernel': ('build', 'emit')}, 'by name: `kernel = ns.ops.build("op", ...)`, '
                                    'then `ns.ops.launch(kernel, device=..., **ports)`'),
    ({'kernel': ('build',), 'reference': ('run',)},
     'by name: `ns.ops.run("op", ...)` on cpu; on a device `kernel = ns.ops.build("op", ...)`, '
     'then `ns.ops.launch(kernel, device=..., **ports)`'),
    ({'kernel': ('build',), 'pattern': 'resident'}, 'by name: `ns.ops.run("op", model, data, ..., device="trainium")`'),
    ({'kernel': ('build',), 'reference': ('run',), 'pattern': 'segment'}, 'by name: `ns.ops.run("op", ...)`'),
    ({'reference': ('run',)}, 'by name: `ns.ops.run("op", ...)`'),
    ({'kernel': ('build', 'run'), 'reference': ('run',), 'device_entry': 'run'}, 'by name: `ns.ops.run("op", ...)`'),
    ({'kernel': ('build', 'run'), 'device_entry': 'run'}, 'by name: `ns.ops.run("op", ..., device="simulator")`'),
    ({'host': ('assign',), 'wired': True}, 'by name: `ns.ops.locate("op", "host")` holds `assign`'),
    ({'kernel': ('build', 'emit'), 'wired': True}, 'used by the engine or a public function'),
])
def test_by_name_follows_the_invocation_pattern(tool, row, expected):
    unit = tool.Operator('op', {'topic': 'elsewhere', **row}, tool.Vocabulary())
    # an operator of a topic without a table that the Sim does not reach and that is not standalone says so first
    prefix = '' if row.get('wired') else f'{tool.NOT_REACHED}; '
    assert tool.reach_text(unit, {}, vocabulary(tool)) == prefix + expected


# ----------------------------------------------------------------------------------------------- the repository


@pytest.fixture(scope='module')
def repository(tool):
    """``(vocabulary, operators, tables)`` of the real repository, as :func:`build` reads them."""
    findings = tool.Findings()
    words = tool.read_vocabulary(ROOT, findings)
    operators = tool.read_manifest(ROOT, words, findings)
    tables = tool.read_tables(ROOT, words, findings)
    tool.term_examples(ROOT, operators, tables)
    assert not findings, findings.items
    return words, operators, tables


def test_pbd_dynamic_coloring_names_the_dynamic_topology_fields(tool, repository):
    words, operators, tables = repository
    fields = source_constant(DYNAMIC_TOPOLOGY, 'EDGES') + source_constant(DYNAMIC_TOPOLOGY, 'HISTORY')
    for name in ('pbd_dynamic_coloring', 'pbd_dynamic_topology'):
        row = tables['pbd'][1][name]
        assert row.carried == fields
        text = tool.reach_text(operators[name], tables, words)
        assert 'carried={' in text and 'carried={...}' not in text
        assert all(f'"{field}": ...' in text for field in fields)


def test_pbd_dynamic_coloring_names_its_required_inputs(tool, repository):
    words, operators, tables = repository
    solver = ast.parse(PBD_SOLVER.read_text(), filename=str(PBD_SOLVER))
    table = next(node.value for node in solver.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == '_VARIANTS' for t in node.targets))
    mapping = table.args[0] if isinstance(table, ast.Call) else table          # MappingProxyType({...}) or {...}
    rows = {ast.literal_eval(key): value for key, value in zip(mapping.keys, mapping.values, strict=True)
            if key is not None}
    required = ast.literal_eval(rows['pbd_dynamic_coloring'].elts[2])           # (step, modes, required, optional)
    assert tables['pbd'][1]['pbd_dynamic_coloring'].inputs == required
    text = tool.reach_text(operators['pbd_dynamic_coloring'], tables, words)
    assert 'advance_inputs={' + ', '.join(f'"{name}": ...' for name in required) + '}' in text


def test_pbd_multirate_follows_its_starred_history(tool, repository):
    _, _, tables = repository
    row = tables['pbd'][1]['pbd_multirate']
    assert row.carried is not None
    assert row.carried[-len(source_constant(MULTIRATE, 'HISTORY')):] == source_constant(MULTIRATE, 'HISTORY')


def test_generated_pages_are_current(tool):
    # This fails until the pages are regenerated (python3 -B tools/build_docs_catalogue.py) after a change to
    # neuron_sim/ops/_manifest.py, a topic's OPERATORS / _CARRIED / _VARIANTS table, or this generator.
    # Only pages are compared: the marker blocks of README.md are rewritten with the README itself.
    findings = tool.Findings()
    catalogue = tool.build(ROOT, findings)
    assert not findings, findings.items
    assert catalogue.pages
    stale = [relative for relative, text in sorted(catalogue.pages.items())
             if not (ROOT / relative).is_file() or (ROOT / relative).read_text(encoding='utf-8') != text]
    assert not stale, f'not current: {stale}; run python3 -B tools/build_docs_catalogue.py'


def test_reach_text_says_standalone_and_not_reached(tool):
    host = {'topic': 'free', 'host': ('read',)}
    alone = tool.Operator('alone', {**host, 'standalone': True}, tool.Vocabulary())
    unreached = tool.Operator('gap', host, tool.Vocabulary())
    wired = tool.Operator('used', {'topic': 'free', 'reference': ('run',), 'wired': True}, tool.Vocabulary())
    assert tool.reach_text(alone, {}, vocabulary(tool)) == (
        'standalone utility, no Sim path runs it; by name: `ns.ops.locate("alone", "host")` holds `read`')
    assert tool.reach_text(unreached, {}, vocabulary(tool)) == (
        'not reachable from a Sim yet; by name: `ns.ops.locate("gap", "host")` holds `read`')
    assert tool.reach_text(wired, {}, vocabulary(tool)) == tool.WIRED
