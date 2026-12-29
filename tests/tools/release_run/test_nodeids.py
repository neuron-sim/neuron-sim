"""tools/release_run/nodeids.py: node id parsing, file/class/function resolution and static parameter ids.

Every tree except the last tests is a small fake repository written into ``tmp_path``. The last tests resolve
the G=2 node id that the chip day runs first against the real test tree.
"""

import textwrap
from pathlib import Path

import pytest

from tools.release_run import nodeids

ROOT = Path(__file__).resolve().parents[3]
G2_NODE = 'tests/chip/contact/test_convex_mesh_pairs.py::test_asset_fields[narrowphase_plane_convex-convex-256-2]'


def _tree(root, files):
    """Write ``{relative path: source}`` under ``root`` (sources are dedented) and return ``root``."""
    for relative, source in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source).lstrip('\n'), encoding='utf-8')
    return root


def _ids(root, source, function='test_it', cls=None, extra=None):
    """param_ids of ``function`` in ``tests/test_m.py`` holding ``source``."""
    _tree(root, {'tests/test_m.py': source, **(extra or {})})
    return nodeids.param_ids(root, 'tests/test_m.py', cls, function)


# split ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('nodeid, expected', [
    ('tests/a/test_x.py', ('tests/a/test_x.py', [], None)),
    ('tests/a/test_x.py::test_f', ('tests/a/test_x.py', ['test_f'], None)),
    ('tests/a/test_x.py::TestA::test_f', ('tests/a/test_x.py', ['TestA', 'test_f'], None)),
    ('tests/a/test_x.py::test_f[1-2]', ('tests/a/test_x.py', ['test_f'], '1-2')),
    ('tests/a/test_x.py::TestA::test_f[a::b/c]', ('tests/a/test_x.py', ['TestA', 'test_f'], 'a::b/c')),
    ('tests/a/test_x.py::test_f[x[0]]', ('tests/a/test_x.py', ['test_f'], 'x[0]')),
    ('tests/a/test_x.py::test_f[]', ('tests/a/test_x.py', ['test_f'], '')),
    ('  tests/a/test_x.py::test_f  ', ('tests/a/test_x.py', ['test_f'], None)),
])
def test_split(nodeid, expected):
    assert nodeids.split(nodeid) == expected


@pytest.mark.parametrize('nodeid', ['', '   ', 'tests/test_x.py::test_f[1', 'tests/test_x.py::::test_f',
                                    '::test_f'])
def test_split_refuses_malformed_ids(nodeid):
    with pytest.raises(ValueError):
        nodeids.split(nodeid)


# Files, classes, functions ------------------------------------------------------------------------------------

MODULE = '''
import pytest


class TestBase:
    def test_inherited(self):
        pass


class TestChild(TestBase):
    def test_own(self):
        pass


class Helper:
    def test_hidden(self):
        pass


def test_plain():
    pass


def helper():
    pass
'''


@pytest.mark.parametrize('nodeid', [
    'tests/sub/test_m.py',
    'tests/sub/test_m.py::test_plain',
    'tests/sub/test_m.py::TestChild',
    'tests/sub/test_m.py::TestChild::test_own',
    'tests/sub/test_m.py::TestChild::test_inherited',
    'tests/sub/test_m.py::TestBase::test_inherited',
])
def test_existing_ids_resolve(tmp_path, nodeid):
    _tree(tmp_path, {'tests/sub/test_m.py': MODULE})
    resolution = nodeids.resolve(tmp_path, nodeid)
    assert resolution.ok, resolution.problem
    assert resolution.problem is None
    assert resolution.path == 'tests/sub/test_m.py'
    assert resolution.param is None
    assert resolution.param_checked


def test_resolution_fields(tmp_path):
    _tree(tmp_path, {'tests/sub/test_m.py': MODULE})
    method = nodeids.resolve(tmp_path, 'tests/sub/test_m.py::TestChild::test_own')
    assert (method.cls, method.function) == ('TestChild', 'test_own')
    function = nodeids.resolve(tmp_path, 'tests/sub/test_m.py::test_plain')
    assert (function.cls, function.function) == (None, 'test_plain')
    cls = nodeids.resolve(tmp_path, 'tests/sub/test_m.py::TestChild')
    assert (cls.cls, cls.function) == ('TestChild', None)


@pytest.mark.parametrize('nodeid, words', [
    ('tests/sub/test_missing.py::test_plain', 'no such file'),
    ('other/test_m.py', 'not under tests/'),
    ('tests/sub/data.txt', 'not a Python file'),
    ('/tests/sub/test_m.py', 'not a relative path'),
    ('tests/../tests/sub/test_m.py', 'not a relative path'),
    ('tests/sub/test_m.py::test_absent', 'no module-level function test_absent'),
    ('tests/sub/test_m.py::TestChild::test_absent', 'no method test_absent in class TestChild'),
    ('tests/sub/test_m.py::TestAbsent::test_own', 'no module-level class TestAbsent'),
    ('tests/sub/test_m.py::TestChild::Inner::test_own', 'nested classes'),
    ('tests/sub/test_m.py::helper', 'pytest does not collect helper'),
    ('tests/sub/test_m.py::Helper::test_hidden', 'pytest does not collect class Helper'),
    ('tests/sub/test_m.py::TestChild[1]', 'a parameter needs a function'),
    ('tests/sub/test_m.py::test_plain[1]', 'is not parametrized'),
    ('tests/sub/test_m.py::test_plain[1', 'closing'),
])
def test_bad_ids_explain_why(tmp_path, nodeid, words):
    _tree(tmp_path, {'tests/sub/test_m.py': MODULE, 'tests/sub/data.txt': 'text\n', 'other/test_m.py': MODULE})
    resolution = nodeids.resolve(tmp_path, nodeid)
    assert not resolution.ok
    assert not resolution.param_checked
    assert words in resolution.problem


def test_syntax_error_is_a_problem(tmp_path):
    _tree(tmp_path, {'tests/test_m.py': 'def test_it(:\n'})
    resolution = nodeids.resolve(tmp_path, 'tests/test_m.py::test_it')
    assert not resolution.ok
    assert 'cannot parse' in resolution.problem


# Parameter ids ----------------------------------------------------------------------------------------------------

def test_not_parametrized_gives_no_ids(tmp_path):
    assert _ids(tmp_path, 'def test_it():\n    pass\n') == []


def test_literal_values(tmp_path):
    source = '''
    import pytest

    @pytest.mark.parametrize('value', [1, -2, 0.5, 1e-05, True, None, 'plain text', (1, 2), [3], {'k': 1}])
    def test_it(value):
        pass
    '''
    assert _ids(tmp_path, source) == ['1', '-2', '0.5', '1e-05', 'True', 'None', 'plain text', 'value7',
                                      'value8', 'value9']


def test_several_argnames(tmp_path):
    source = '''
    import pytest

    @pytest.mark.parametrize('a, b', [(1, 'x'), (2, 'y')])
    def test_it(a, b):
        pass

    @pytest.mark.parametrize(('a', 'b'), ([1.5, None], [False, (0,)]))
    def test_tuple_names(a, b):
        pass
    '''
    assert _ids(tmp_path, source) == ['1-x', '2-y']
    assert nodeids.param_ids(tmp_path, 'tests/test_m.py', None, 'test_tuple_names') == ['1.5-None', 'False-b1']


ONE_NAME = '''
import pytest

@pytest.mark.parametrize(('x',), [(7,), [8]])
def test_tuple_one(x):
    pass

@pytest.mark.parametrize(['x'], [(7,)])
def test_list_one(x):
    pass

@pytest.mark.parametrize('x', [(7,), 8])
def test_string_one(x):
    pass

'''

TRAILING_COMMA = '''
import pytest

@pytest.mark.parametrize('x,', [(7,)])
def test_it(x):
    pass
'''


def test_one_name_as_tuple_unpacks_each_row(tmp_path):
    # pytest takes a value whole only when the one name is a string; ("x",) and ["x"] unpack the row, so
    # parametrize(("x",), [(7,)]) runs test_tuple_one[7], not [x0].
    _tree(tmp_path, {'tests/test_m.py': ONE_NAME})
    ids = {name: nodeids.param_ids(tmp_path, 'tests/test_m.py', None, name)
           for name in ('test_tuple_one', 'test_list_one', 'test_string_one')}
    assert ids == {'test_tuple_one': ['7', '8'], 'test_list_one': ['7'], 'test_string_one': ['x0', '8']}
    assert nodeids.resolve(tmp_path, 'tests/test_m.py::test_tuple_one[7]').param_checked
    assert not nodeids.resolve(tmp_path, 'tests/test_m.py::test_tuple_one[x0]').ok


def test_one_name_ids_agree_with_pytest(tmp_path):
    import subprocess
    import sys

    _tree(tmp_path, {'tests/test_m.py': ONE_NAME})
    listed = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--collect-only', '-p', 'no:cacheprovider',
                             'tests/test_m.py'], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    collected = sorted(line for line in listed.splitlines() if line.startswith('tests/test_m.py::'))
    computed = sorted(f'tests/test_m.py::{name}[{case}]'
                      for name in ('test_tuple_one', 'test_list_one', 'test_string_one')
                      for case in nodeids.param_ids(tmp_path, 'tests/test_m.py', None, name))
    assert computed == collected


def test_one_name_with_trailing_comma_is_not_computed(tmp_path):
    # pytest 9.2 reads "x," as ("x",) and runs test_it[7]; older releases took the value whole (test_it[x0]).
    assert _ids(tmp_path, TRAILING_COMMA) is None
    resolution = nodeids.resolve(tmp_path, 'tests/test_m.py::test_it[7]')
    assert resolution.ok and not resolution.param_checked


@pytest.mark.parametrize('nodeid', ['./tests/sub/test_m.py::test_plain', 'tests//sub/test_m.py::test_plain',
                                    'tests/./sub/test_m.py::test_plain', ' tests/sub/test_m.py::test_plain',
                                    'tests/sub/test_m.py::test_plain '])
def test_spelling_other_than_pytests_is_refused(tmp_path, nodeid):
    _tree(tmp_path, {'tests/sub/test_m.py': MODULE})
    resolution = nodeids.resolve(tmp_path, nodeid)
    assert not resolution.ok
    assert "write 'tests/sub/test_m.py::test_plain'" in resolution.problem


def test_module_constants(tmp_path):
    source = '''
    import pytest

    PLANE = 'plane'
    BOX = 'box'
    SIZES = (128, 2 * 128)
    SHAPES = [PLANE, BOX] + ['sphere']
    MORE = [*SHAPES, 'capsule']

    @pytest.mark.parametrize('size', SIZES)
    def test_sizes(size):
        pass

    @pytest.mark.parametrize('shape', MORE)
    def test_shapes(shape):
        pass

    @pytest.mark.parametrize('shape', [PLANE, BOX])
    def test_names_inside(shape):
        pass
    '''
    _tree(tmp_path, {'tests/test_m.py': source})
    assert nodeids.param_ids(tmp_path, 'tests/test_m.py', None, 'test_sizes') == ['128', '256']
    assert nodeids.param_ids(tmp_path, 'tests/test_m.py', None, 'test_shapes') == ['plane', 'box', 'sphere',
                                                                                    'capsule']
    assert nodeids.param_ids(tmp_path, 'tests/test_m.py', None, 'test_names_inside') == ['plane', 'box']


def test_stacked_decorators_closest_first(tmp_path):
    source = '''
    import pytest

    GROUPS = [(128, 1), (256, 2)]
    ASSETS = [('plane', 'convex'), ('plane', 'boxstack')]

    @pytest.mark.parametrize('nenv,group', GROUPS)
    @pytest.mark.parametrize('segment,name', ASSETS)
    def test_it(segment, name, nenv, group):
        pass
    '''
    assert _ids(tmp_path, source) == ['plane-convex-128-1', 'plane-convex-256-2', 'plane-boxstack-128-1',
                                      'plane-boxstack-256-2']


def test_mark_alias_and_module_pytestmark(tmp_path):
    source = '''
    import pytest

    DTYPES = pytest.mark.parametrize('dtype', ['f32', 'f64'])
    pytestmark = [pytest.mark.parametrize('packet', [128, 129]), pytest.mark.chip]

    @DTYPES
    @pytest.mark.parametrize('n', [1, 7])
    def test_it(n, dtype, packet):
        pass
    '''
    ids = _ids(tmp_path, source)
    assert ids[:3] == ['1-f32-128', '1-f32-129', '1-f64-128']
    assert len(ids) == 8


def test_pytest_param_ids_and_ids_list(tmp_path):
    source = '''
    import pytest

    @pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                       pytest.param(True, id='device', marks=pytest.mark.compiled)])
    def test_param(level):
        pass

    @pytest.mark.parametrize('compiled', [False, pytest.param(True, id='own'), 3], ids=['nki', 'trn2', None])
    def test_ids(compiled):
        pass
    '''
    _tree(tmp_path, {'tests/test_m.py': source})
    assert nodeids.param_ids(tmp_path, 'tests/test_m.py', None, 'test_param') == ['nki', 'device']
    assert nodeids.param_ids(tmp_path, 'tests/test_m.py', None, 'test_ids') == ['nki', 'own', '3']


def test_method_of_a_class(tmp_path):
    source = '''
    import pytest

    class TestA:
        @pytest.mark.parametrize('x', [1, 2])
        def test_it(self, x):
            pass
    '''
    assert _ids(tmp_path, source, cls='TestA') == ['1', '2']


def test_indirect_parametrize_overrides_fixture_params(tmp_path):
    source = '''
    import pytest

    @pytest.fixture(params=[1, 2, 3])
    def packet(request):
        return request.param

    @pytest.mark.parametrize('packet', [128, 129], indirect=True)
    def test_it(packet):
        pass
    '''
    assert _ids(tmp_path, source) == ['128', '129']


def test_direct_parametrize_hides_a_fixture_of_that_name(tmp_path):
    source = '''
    import pytest

    @pytest.mark.parametrize('level', ['a', 'b'])
    def test_it(level):
        pass
    '''
    conftest = '''
    import pytest

    @pytest.fixture(params=['simulator', 'compiled'])
    def level(request):
        return request.param
    '''
    assert _ids(tmp_path, source, extra={'tests/conftest.py': conftest}) == ['a', 'b']


def test_fixture_override_without_params(tmp_path):
    source = '''
    import pytest

    @pytest.fixture
    def dtype():
        return 'f32'

    @pytest.mark.parametrize('n', [1])
    def test_it(n, dtype, tmp_path):
        pass
    '''
    conftest = '''
    import pytest

    @pytest.fixture(params=['f32', 'f64'])
    def dtype(request):
        return request.param
    '''
    assert _ids(tmp_path, source, extra={'tests/conftest.py': conftest}) == ['1']


CONFTEST_LEVELS = '''
import pytest

_PARAM = {'simulator': 'nki', 'compiled': 'trn2'}


@pytest.fixture(params=[_PARAM['simulator'], _PARAM['compiled']])
def software_level(request):
    return request.param


@pytest.fixture
def kernel(software_level):
    return software_level
'''


@pytest.mark.parametrize('source', [
    # the class carries parametrize
    '''
    import pytest

    @pytest.mark.parametrize('x', [1, 2])
    class TestA:
        @pytest.mark.parametrize('y', [3])
        def test_it(self, x, y):
            pass
    ''',
    '''
    import pytest

    class TestA:
        pytestmark = pytest.mark.parametrize('x', [1, 2])

        @pytest.mark.parametrize('y', [3])
        def test_it(self, x, y):
            pass
    ''',
])
def test_class_parametrize_gives_up(tmp_path, source):
    assert _ids(tmp_path, source, cls='TestA') is None


@pytest.mark.parametrize('source', [
    # a fixture with params in the same file
    '''
    import pytest

    @pytest.fixture(params=[1, 2])
    def dtype(request):
        return request.param

    @pytest.mark.parametrize('n', [1])
    def test_it(n, dtype):
        pass
    ''',
    # a fixture with params in tests/conftest.py, requested directly or through another fixture
    '''
    import pytest

    @pytest.mark.parametrize('n', [1])
    def test_it(n, software_level):
        pass
    ''',
    '''
    import pytest

    @pytest.mark.parametrize('n', [1])
    def test_it(n, kernel):
        pass
    ''',
    '''
    import pytest

    @pytest.mark.usefixtures('kernel')
    @pytest.mark.parametrize('n', [1])
    def test_it(n):
        pass
    ''',
    # an autouse fixture with params
    '''
    import pytest

    @pytest.fixture(autouse=True, params=['a', 'b'])
    def every(request):
        return request.param

    @pytest.mark.parametrize('n', [1])
    def test_it(n):
        pass
    ''',
    # a fixture imported from another test module
    '''
    import pytest

    from tests.helpers import dtype

    @pytest.mark.parametrize('n', [1])
    def test_it(n, dtype):
        pass
    ''',
    # a non-literal ids argument
    '''
    import pytest

    @pytest.mark.parametrize('n', [1, 2], ids=str)
    def test_it(n):
        pass
    ''',
    # duplicated ids
    '''
    import pytest

    @pytest.mark.parametrize('n', [[1], [2], 'n0'])
    def test_it(n):
        pass
    ''',
    '''
    import pytest

    @pytest.mark.parametrize('n', [1, 1])
    def test_it(n):
        pass
    ''',
    # values that cannot be evaluated
    '''
    import numpy as np
    import pytest

    @pytest.mark.parametrize('dtype', [np.float32, np.float64])
    def test_it(dtype):
        pass
    ''',
    '''
    import pytest

    @pytest.mark.parametrize('n', list(range(3)))
    def test_it(n):
        pass
    ''',
    '''
    import pytest

    SIZES = [1, 2]
    SIZES.append(3)
    SIZES = SIZES + [4]

    @pytest.mark.parametrize('n', SIZES)
    def test_it(n):
        pass
    ''',
    '''
    import pytest

    @pytest.mark.parametrize('text', ['caf\\u00e9'])
    def test_it(text):
        pass
    ''',
    # a decorator that is not a pytest mark, and a hook that adds parameters
    '''
    import pytest

    from tests.helpers import sweep

    @sweep
    @pytest.mark.parametrize('n', [1])
    def test_it(n):
        pass
    ''',
    '''
    import pytest

    def pytest_generate_tests(metafunc):
        pass

    @pytest.mark.parametrize('n', [1])
    def test_it(n):
        pass
    ''',
])
def test_gives_up(tmp_path, source):
    helpers = '''
    import pytest

    @pytest.fixture(params=['f32', 'f64'])
    def dtype(request):
        return request.param

    def sweep(function):
        return function
    '''
    extra = {'tests/conftest.py': CONFTEST_LEVELS, 'tests/__init__.py': '', 'tests/helpers.py': helpers}
    assert _ids(tmp_path, source, extra=extra) is None


def test_plain_fixtures_do_not_give_up(tmp_path):
    source = '''
    import pytest

    @pytest.mark.parametrize('n', [1, 2])
    def test_it(n, tmp_path, monkeypatch, request):
        pass
    '''
    assert _ids(tmp_path, source, extra={'tests/conftest.py': CONFTEST_LEVELS}) == ['1', '2']


# resolve with a parameter -----------------------------------------------------------------------------------------

PARAMETRIZED = '''
import pytest


@pytest.fixture(params=['a', 'b'])
def flavour(request):
    return request.param


@pytest.mark.parametrize('n', [1, 2, 3, 4, 5, 6, 7])
def test_counted(n):
    pass


@pytest.mark.parametrize('n', [1, 2])
def test_flavoured(n, flavour):
    pass
'''


def test_param_in_the_ids_is_checked(tmp_path):
    _tree(tmp_path, {'tests/test_m.py': PARAMETRIZED})
    resolution = nodeids.resolve(tmp_path, 'tests/test_m.py::test_counted[3]')
    assert resolution.ok
    assert resolution.param == '3'
    assert resolution.param_checked


def test_param_missing_from_the_ids_lists_five(tmp_path):
    _tree(tmp_path, {'tests/test_m.py': PARAMETRIZED})
    resolution = nodeids.resolve(tmp_path, 'tests/test_m.py::test_counted[9]')
    assert not resolution.ok
    assert not resolution.param_checked
    assert 'no case [9]' in resolution.problem
    assert '1, 2, 3, 4, 5 (and 2 more)' in resolution.problem


def test_param_that_cannot_be_computed_is_unchecked(tmp_path):
    _tree(tmp_path, {'tests/test_m.py': PARAMETRIZED})
    resolution = nodeids.resolve(tmp_path, 'tests/test_m.py::test_flavoured[1-a]')
    assert resolution.ok
    assert resolution.problem is None
    assert not resolution.param_checked
    assert 'flavour' in nodeids.explain(tmp_path, 'tests/test_m.py::test_flavoured[1-a]')


def test_command_line(tmp_path, capsys):
    _tree(tmp_path, {'tests/test_m.py': PARAMETRIZED})
    code = nodeids.main(['--root', str(tmp_path), '--ids', 'tests/test_m.py::test_counted[2]',
                         'tests/test_m.py::test_flavoured[1-a]'])
    out = capsys.readouterr().out
    assert code == 0
    assert 'OK tests/test_m.py::test_counted[2]' in out
    assert 'UNCHECKED tests/test_m.py::test_flavoured[1-a]' in out
    assert 'ids (7): 1, 2, 3, 4, 5, 6, 7' in out
    assert nodeids.main(['--root', str(tmp_path), 'tests/test_m.py::test_counted[0]']) == 1
    assert 'BAD tests/test_m.py::test_counted[0]' in capsys.readouterr().out


# The real tree ----------------------------------------------------------------------------------------------------

def test_first_g2_node_of_the_chip_day_resolves():
    resolution = nodeids.resolve(ROOT, G2_NODE)
    assert resolution.ok, resolution.problem
    assert resolution.param_checked
    assert resolution.function == 'test_asset_fields'
    assert resolution.param == 'narrowphase_plane_convex-convex-256-2'


def test_first_g2_node_ids_put_the_closest_decorator_first():
    ids = nodeids.param_ids(ROOT, 'tests/chip/contact/test_convex_mesh_pairs.py', None, 'test_asset_fields')
    assert ids is not None
    assert 'narrowphase_plane_convex-convex-128-1' in ids
    assert 'narrowphase_plane_convex-convex-256-2' in ids
    assert '256-2-narrowphase_plane_convex-convex' not in ids
