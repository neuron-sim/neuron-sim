"""Resolve pytest node ids against the source tree, statically.

A node id is ``path``, ``path::function`` or ``path::Class::function``, optionally with ``[param]`` on the last
part, for example ``tests/chip/contact/test_convex_mesh_pairs.py::test_asset_fields[narrowphase_plane_convex-
convex-256-2]``. This module reads the test files with :mod:`ast` and tells whether such an id names something
pytest would collect. It imports nothing from the package under test and runs no test code.

For a ``[param]`` it computes pytest's parameter ids when every ``@pytest.mark.parametrize`` on the function has
literal values:

- the values are a list or tuple literal, or a module-level name bound to one by a plain assignment; names
  inside the values are resolved the same way, then evaluated like ``ast.literal_eval`` (plus simple
  arithmetic and sequence concatenation);
- per value: ``pytest.param(..., id='x')`` gives ``x``; a ``str`` gives itself (printable ASCII only); ``int``,
  ``float``, ``complex``, ``bool`` and ``None`` give ``str(value)``; anything else gives ``<argname><index>``;
- several argnames: the ids of one parameter set are joined by ``-``; a literal ``ids=[...]`` replaces the
  computed ids (``None`` entries keep them);
- stacked decorators: the decorator closest to the function gives the leftmost part, then the decorators above
  it, then the module's ``pytestmark``; the ids are the product in that order, joined by ``-``.

It gives up (returns None, which leaves the parameter unchecked but not wrong) when: the class carries
``parametrize``; the function requests a fixture with ``params`` (directly or through other fixtures, defined in
the file, a ``conftest.py`` above it, a ``pytest_plugins`` module or an imported test module; ``level`` and
``software_level`` in ``tests/conftest.py`` are such fixtures); a ``pytest_generate_tests`` hook is in reach; a
decorator or mark cannot be read; ids are duplicated; or any value, ``ids`` or ``indirect`` argument cannot be
evaluated.

Command line::

    python3 -B tools/release_run/nodeids.py [--root DIR] [--ids] NODEID [NODEID ...]

prints ``OK``, ``UNCHECKED`` (the function exists, its parameter ids could not be computed) or ``BAD`` with the
reason for each node id, and exits 1 when any is ``BAD``. ``--ids`` also prints the computed ids.
"""

import argparse
import ast
import functools
import sys
from dataclasses import dataclass
from pathlib import Path

TESTS = 'tests'
LISTED_IDS = 5
FUNCTION_PREFIX = 'test'   # pytest's default python_functions
CLASS_PREFIX = 'Test'      # pytest's default python_classes
FIXTURE_DECORATORS = frozenset({'pytest.fixture', 'fixture'})
MARK_PREFIXES = ('pytest.mark.', 'mark.')
_MAX_DEPTH = 32
_MAX_SEQUENCE = 10000
_MAX_IDS = 100000


class GiveUp(Exception):
    """The parameter ids of a function cannot be computed statically."""


@dataclass(frozen=True)
class Resolution:
    """What a node id names in the source tree."""

    nodeid: str
    ok: bool
    problem: str | None       # why it does not resolve
    path: str                 # 'tests/...py'
    cls: str | None
    function: str | None
    param: str | None         # the text inside [...]
    param_checked: bool       # True when the ids could be computed and param is one of them (or no param)


# Node id text ---------------------------------------------------------------------------------------------------

def split(nodeid):
    """Split a node id into ``(path, names, param)``.

    ``names`` holds the class and function names after the path (zero, one or two of them); ``param`` is the
    text inside a trailing ``[...]`` or None. Raises ValueError on an empty id or an unclosed bracket.
    """
    text = nodeid.strip()
    if not text:
        raise ValueError('empty node id')
    param = None
    opening = text.find('[')
    if opening >= 0:
        if not text.endswith(']'):
            raise ValueError(f'a "[" without a closing "]" at the end: {nodeid!r}')
        param = text[opening + 1:-1]
        text = text[:opening]
    parts = text.split('::')
    path, names = parts[0], parts[1:]
    if not path or any(not name for name in names):
        raise ValueError(f'empty part in node id {nodeid!r}')
    return path, names, param


# Parsed files ---------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1024)
def _module_cached(path, mtime_ns, size):
    with open(path, encoding='utf-8') as handle:
        return _Module(ast.parse(handle.read(), filename=path))


def _module(path):
    """The parsed module of a file (cached while the file is unchanged); raises OSError, SyntaxError, ValueError."""
    stat = Path(path).stat()
    return _module_cached(str(path), stat.st_mtime_ns, stat.st_size)


def _top_statements(body):
    """Statements of a body, also those nested in module-level if/try/with blocks."""
    for statement in body:
        yield statement
        if isinstance(statement, ast.If):
            yield from _top_statements(statement.body)
            yield from _top_statements(statement.orelse)
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            for block in (statement.body, statement.orelse, statement.finalbody):
                yield from _top_statements(block)
            for handler in statement.handlers:
                yield from _top_statements(handler.body)
        elif isinstance(statement, ast.With):
            yield from _top_statements(statement.body)


def _stored_names(target):
    return [node.id for node in ast.walk(target) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]


class _Module:
    """Module-level definitions and bindings of one parsed file."""

    def __init__(self, tree):
        self.tree = tree
        self.definitions = {}   # name -> last FunctionDef, AsyncFunctionDef or ClassDef
        self.bindings = {}      # name -> every statement that binds it at module level
        self.imports = {}       # name -> (module, attribute or None)
        self.star_imports = []  # modules of 'from module import *'
        for statement in _top_statements(tree.body):
            for name in self._bound(statement):
                self.bindings.setdefault(name, []).append(statement)

    def _bound(self, statement):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.definitions[statement.name] = statement
            return [statement.name]
        if isinstance(statement, ast.Assign):
            return [name for target in statement.targets for name in _stored_names(target)]
        if isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
            return _stored_names(statement.target)
        if isinstance(statement, (ast.For, ast.AsyncFor)):
            return _stored_names(statement.target)
        if isinstance(statement, ast.With):
            return [name for item in statement.items if item.optional_vars is not None
                    for name in _stored_names(item.optional_vars)]
        if isinstance(statement, ast.Import):
            names = []
            for alias in statement.names:
                if alias.asname:
                    self.imports[alias.asname] = (alias.name, None)
                    names.append(alias.asname)
                else:
                    top = alias.name.split('.')[0]
                    self.imports[top] = (top, None)
                    names.append(top)
            return names
        if isinstance(statement, ast.ImportFrom):
            names = []
            for alias in statement.names:
                module = '.' * statement.level + (statement.module or '')
                if alias.name == '*':
                    self.star_imports.append(module)
                    continue
                name = alias.asname or alias.name
                self.imports[name] = (module, alias.name)
                names.append(name)
            return names
        return []

    def constant(self, name):
        """The value node of a name bound exactly once, by a plain assignment to names only; else None."""
        statements = self.bindings.get(name, [])
        if len(statements) != 1:
            return None
        statement = statements[0]
        if isinstance(statement, ast.Assign) and all(isinstance(target, ast.Name) for target in statement.targets):
            return statement.value
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.value:
            return statement.value
        return None

    def has(self, name):
        return name in self.bindings


def _module_file(root, dotted):
    """The file of a dotted module under ``root`` (``a/b.py`` or ``a/b/__init__.py``), or None."""
    if not dotted or dotted.startswith('.'):
        return None
    base = Path(root, *dotted.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate
    return None


# Values -----------------------------------------------------------------------------------------------------------

def _evaluate(node, module, depth=0):
    """Evaluate a literal expression; module-level constants are followed by name. Raises GiveUp."""
    if depth > _MAX_DEPTH:
        raise GiveUp('names nest too deeply')
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                inner = _evaluate(element.value, module, depth + 1)
                if not isinstance(inner, (list, tuple)):
                    raise GiveUp(f'cannot unpack {ast.unparse(element)!r}')
                items.extend(inner)
            else:
                items.append(_evaluate(element, module, depth + 1))
        if isinstance(node, ast.Tuple):
            return tuple(items)
        if isinstance(node, ast.List):
            return items
        try:
            return set(items)
        except TypeError:
            raise GiveUp(f'unhashable set member in {ast.unparse(node)!r}') from None
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            raise GiveUp(f'cannot evaluate {ast.unparse(node)!r}')
        try:
            return {_evaluate(key, module, depth + 1): _evaluate(value, module, depth + 1)
                    for key, value in zip(node.keys, node.values, strict=True)}
        except TypeError:
            raise GiveUp(f'unhashable key in {ast.unparse(node)!r}') from None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _evaluate(node.operand, module, depth + 1)
        if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
            raise GiveUp(f'cannot evaluate {ast.unparse(node)!r}')
        return -value if isinstance(node.op, ast.USub) else +value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, module, depth + 1)
        right = _evaluate(node.right, module, depth + 1)
        return _binary(node, left, right)
    if isinstance(node, ast.Name):
        value = module.constant(node.id)
        if value is None:
            raise GiveUp(f'{node.id} is not a module-level constant')
        return _evaluate(value, module, depth + 1)
    raise GiveUp(f'cannot evaluate {ast.unparse(node)!r}')


def _number(value):
    return isinstance(value, (int, float, complex)) and not isinstance(value, bool)


def _binary(node, left, right):
    """Arithmetic on numbers, concatenation and small repetition of sequences."""
    op = node.op
    try:
        if _number(left) and _number(right):
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Div):
                return left / right
            if isinstance(op, ast.FloorDiv):
                return left // right
            if isinstance(op, ast.Mod):
                return left % right
            if isinstance(op, ast.Pow) and isinstance(right, int) and abs(right) <= 64:
                return left ** right
        sequences = (str, list, tuple)
        if isinstance(op, ast.Add) and isinstance(left, sequences) and type(left) is type(right):
            return left + right
        if isinstance(op, ast.Mult):
            sequence, count = (left, right) if isinstance(right, int) else (right, left)
            if (isinstance(sequence, sequences) and isinstance(count, int) and not isinstance(count, bool)
                    and len(sequence) * max(count, 0) <= _MAX_SEQUENCE):
                return sequence * count
    except (ArithmeticError, ValueError):
        pass
    raise GiveUp(f'cannot evaluate {ast.unparse(node)!r}')


def _printable(text):
    return all(32 <= ord(character) < 127 for character in text)


def _id_of_value(value, argname, index):
    """pytest's id of one parameter value."""
    if isinstance(value, str):
        if not _printable(value):
            raise GiveUp(f'{argname} value {value!r} is not printable ASCII')
        return value
    if value is None or isinstance(value, (bool, int, float, complex)):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        raise GiveUp(f'{argname} value {value!r} is bytes')
    return f'{argname}{index}'


# Marks ------------------------------------------------------------------------------------------------------------

def _dotted(node):
    """'pytest.mark.parametrize' for an attribute chain on a name; None for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return '.'.join(reversed(parts))


def _is_param_call(node):
    """True for ``pytest.param(...)`` or ``param(...)``."""
    return isinstance(node, ast.Call) and _dotted(node.func) in ('pytest.param', 'param')


@dataclass(frozen=True)
class _Mark:
    name: str            # 'parametrize', 'usefixtures' or another mark name
    call: ast.Call | None


def _mark(node, module, depth=0):
    """Read a decorator or a ``pytestmark`` entry as a mark; raises GiveUp for anything else."""
    if isinstance(node, ast.Name) and depth < _MAX_DEPTH:
        value = module.constant(node.id)
        if value is None:
            raise GiveUp(f'decorator {node.id} cannot be read')
        return _mark(value, module, depth + 1)
    call = node if isinstance(node, ast.Call) else None
    dotted = _dotted(call.func if call is not None else node)
    if dotted is not None:
        for prefix in MARK_PREFIXES:
            if dotted.startswith(prefix) and dotted.count('.') == prefix.count('.'):
                return _Mark(dotted[len(prefix):], call)
    raise GiveUp(f'decorator {ast.unparse(node)!r} cannot be read')


def _mark_list(node, module):
    """The marks of a ``pytestmark`` value: one mark, or a list or tuple of them."""
    if isinstance(node, ast.Name):
        value = module.constant(node.id)
        if value is not None and isinstance(value, (ast.List, ast.Tuple)):
            node = value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_mark(element, module) for element in node.elts]
    return [_mark(node, module)]


def _pytestmark(body, module):
    """The marks of a ``pytestmark = ...`` assignment in a module or class body (the last one wins)."""
    value = None
    for statement in body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'pytestmark'
                                                     for target in statement.targets):
            value = statement.value
        elif (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
              and statement.target.id == 'pytestmark' and statement.value is not None):
            value = statement.value
    return [] if value is None else _mark_list(value, module)


def _usefixtures(marks, module):
    names = []
    for mark in marks:
        if mark.name == 'usefixtures' and mark.call is not None:
            for argument in mark.call.args:
                value = _evaluate(argument, module)
                if not isinstance(value, str):
                    raise GiveUp('usefixtures with a non-literal name')
                names.append(value)
    return names


@dataclass(frozen=True)
class _Parametrize:
    argnames: tuple
    ids: tuple
    indirect: frozenset


def _call_arguments(call, positional, *keywords):
    """Map a call's arguments to names; raises GiveUp on ``*args`` or ``**kwargs``."""
    if any(isinstance(argument, ast.Starred) for argument in call.args) or any(
            keyword.arg is None for keyword in call.keywords):
        raise GiveUp('parametrize with unpacked arguments')
    named = dict(zip(positional, call.args, strict=False))
    named.update({keyword.arg: keyword.value for keyword in call.keywords if keyword.arg in keywords})
    return named


def _elements(node, module, depth=0):
    """The element nodes of a parameter value list: literal lists, constants, ``*`` unpacking and ``+``."""
    if depth > _MAX_DEPTH:
        raise GiveUp('names nest too deeply')
    if isinstance(node, (ast.List, ast.Tuple)):
        elements = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                elements.extend(_elements(element.value, module, depth + 1))
            else:
                elements.append(element)
        return elements
    if isinstance(node, ast.Name):
        value = module.constant(node.id)
        if value is None:
            raise GiveUp(f'{node.id} is not a module-level constant')
        return _elements(value, module, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _elements(node.left, module, depth + 1) + _elements(node.right, module, depth + 1)
    raise GiveUp(f'parameter values {ast.unparse(node)!r} are not a literal list')


def _parametrize(call, module):
    """Argnames, ids and indirect names of one ``parametrize`` call; raises GiveUp."""
    arguments = _call_arguments(call, ('argnames', 'argvalues'), 'argnames', 'argvalues', 'ids', 'indirect')
    if 'argnames' not in arguments or 'argvalues' not in arguments:
        raise GiveUp('parametrize without argnames or argvalues')
    names = _evaluate(arguments['argnames'], module)
    # pytest takes each value whole only for one name written as a string ("x"); names given as a list or tuple,
    # even ("x",), unpack every value as a row. "x," unpacks in recent pytest (9.2 reads it as ("x",)) and was
    # taken whole in older releases, so its ids depend on the pytest that runs: not computed.
    if isinstance(names, str):
        argnames = tuple(name.strip() for name in names.split(',') if name.strip())
        if len(argnames) == 1 and names.rstrip().endswith(','):
            raise GiveUp('one argname with a trailing comma: pytest releases differ on its ids')
    elif isinstance(names, (list, tuple)) and all(isinstance(name, str) for name in names):
        argnames = tuple(name.strip() for name in names)
    else:
        raise GiveUp('argnames are not names')
    if not argnames:
        raise GiveUp('empty argnames')
    elements = _elements(arguments['argvalues'], module)
    if not elements:
        raise GiveUp('empty parameter values')
    given = None
    if 'ids' in arguments and not (isinstance(arguments['ids'], ast.Constant) and arguments['ids'].value is None):
        try:
            given = _evaluate(arguments['ids'], module)
        except GiveUp:
            raise GiveUp('ids are not a literal list') from None
        if not isinstance(given, (list, tuple)) or not all(entry is None or isinstance(entry, str)
                                                           for entry in given):
            raise GiveUp('ids are not a literal list of strings')
        if len(given) != len(elements):
            raise GiveUp('ids and parameter values differ in number')
    indirect = frozenset()
    if 'indirect' in arguments:
        value = _evaluate(arguments['indirect'], module)
        if value is True:
            indirect = frozenset(argnames)
        elif isinstance(value, (list, tuple)) and all(isinstance(name, str) for name in value):
            indirect = frozenset(value)
        elif value is not False:
            raise GiveUp('indirect is not a literal')
    scalar = isinstance(names, str) and len(argnames) == 1
    ids = []
    for index, element in enumerate(elements):
        ids.append(_element_id(element, index, argnames, scalar, given, module))
    if len(set(ids)) != len(ids):
        raise GiveUp('duplicate ids in one parametrize')
    return _Parametrize(argnames, tuple(ids), indirect)


def _element_id(element, index, argnames, scalar, given, module):
    """The id of one parameter set; ``scalar`` when each value is the one argument (one name given as a string)."""
    values = None
    if _is_param_call(element):
        explicit = next((keyword.value for keyword in element.keywords if keyword.arg == 'id'), None)
        if explicit is not None and not (isinstance(explicit, ast.Constant) and explicit.value is None):
            if not (isinstance(explicit, ast.Constant) and isinstance(explicit.value, str)):
                raise GiveUp('pytest.param id is not a literal string')
            if not _printable(explicit.value):
                raise GiveUp(f'id {explicit.value!r} is not printable ASCII')
            return explicit.value
        if any(isinstance(argument, ast.Starred) for argument in element.args):
            raise GiveUp('pytest.param with unpacked values')
        values = element.args
    if given is not None and given[index] is not None:
        if not _printable(given[index]):
            raise GiveUp(f'id {given[index]!r} is not printable ASCII')
        return given[index]
    if values is not None:
        evaluated = tuple(_evaluate(value, module) for value in values)
    elif scalar:
        evaluated = (_evaluate(element, module),)
    else:
        whole = _evaluate(element, module)
        if not isinstance(whole, (list, tuple)):
            raise GiveUp(f'parameter set {ast.unparse(element)!r} is not a sequence')
        evaluated = tuple(whole)
    if len(evaluated) != len(argnames):
        raise GiveUp(f'parameter set {ast.unparse(element)!r} does not match {",".join(argnames)}')
    return '-'.join(_id_of_value(value, name, index) for name, value in zip(argnames, evaluated, strict=True))


# Fixtures ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Fixture:
    name: str
    params: bool
    autouse: bool
    deps: tuple


_NOT_FIXTURE = _Fixture('', False, False, ())


def _required_arguments(function, method):
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    required = positional[:len(positional) - len(arguments.defaults)]
    names = [argument.arg for argument in required]
    staticmethod_ = any(_dotted(decorator) == 'staticmethod' for decorator in function.decorator_list)
    if method and names and not staticmethod_:
        names = names[1:]
    names += [argument.arg for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
              if default is None]
    return tuple(names)


def _fixture_of(function, method):
    """The fixture a function definition declares, or None."""
    for decorator in function.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        if _dotted(call.func if call is not None else decorator) not in FIXTURE_DECORATORS:
            continue
        keywords = {keyword.arg: keyword.value for keyword in (call.keywords if call is not None else ())}
        name = function.name
        if isinstance(keywords.get('name'), ast.Constant) and isinstance(keywords['name'].value, str):
            name = keywords['name'].value
        params = 'params' in keywords and not (isinstance(keywords['params'], ast.Constant)
                                               and keywords['params'].value is None)
        autouse = 'autouse' in keywords and not (isinstance(keywords['autouse'], ast.Constant)
                                                 and not keywords['autouse'].value)
        return _Fixture(name, params, autouse, _required_arguments(function, method))
    return None


def _fixtures(body, method=False):
    """Fixtures declared in a module or class body, by name (the last definition wins)."""
    found = {}
    statements = _top_statements(body) if not method else body
    for statement in statements:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fixture = _fixture_of(statement, method)
            if fixture is not None:
                found[fixture.name] = fixture
    return found


def _has_hook(module):
    return 'pytest_generate_tests' in module.definitions


def _plugins(module, root):
    """The files of a module's ``pytest_plugins``; raises GiveUp when one cannot be found."""
    value = module.constant('pytest_plugins')
    if value is None:
        if module.has('pytest_plugins'):
            raise GiveUp('pytest_plugins cannot be read')
        return []
    names = _evaluate(value, module)
    if isinstance(names, str):
        names = [names]
    files = []
    for name in names:
        path = _module_file(root, name) if isinstance(name, str) else None
        if path is None:
            raise GiveUp(f'pytest_plugins module {name!r} is not in the tree')
        files.append(path)
    return files


def _imported_fixture(root, module, name, depth=0):
    """What a module-level name bound by an import or an attribute assignment is.

    Returns a fixture, ``_NOT_FIXTURE``, or None when it cannot be told.
    """
    if depth > 4:
        return None
    target = None
    if name in module.definitions:
        return _NOT_FIXTURE                         # a plain function or class, not a fixture
    if name in module.imports:
        target = module.imports[name]
    else:
        value = module.constant(name)
        if value is None:
            return None
        if isinstance(value, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Lambda)):
            return _NOT_FIXTURE
        if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id in module.imports):
            source, attribute = module.imports[value.value.id]
            target = (source if attribute is None else f'{source}.{attribute}', value.attr)
        else:
            return None
    source, attribute = target
    if attribute is None:
        return _NOT_FIXTURE                         # a module object
    if source.startswith('.'):
        return None
    if source.split('.')[0] != TESTS and _module_file(root, source) is None:
        return _NOT_FIXTURE                         # a third-party name
    path = _module_file(root, source)
    if path is None:
        return None
    try:
        other = _module(path)
    except (OSError, SyntaxError, ValueError):
        return None
    fixture = _fixtures(other.tree.body).get(attribute)
    if fixture is not None:
        return fixture
    if attribute in other.imports or (other.constant(attribute) is not None
                                      and attribute not in other.definitions):
        return _imported_fixture(root, other, attribute, depth + 1)
    if attribute in other.definitions or other.has(attribute):
        return _NOT_FIXTURE
    return None


class _Scope:
    """The fixtures a test function can see, from the outermost conftest.py to its class."""

    def __init__(self, root, path, module, classes):
        self.root = root
        self.module = module
        self.layers = []
        files = []
        for directory in [Path(root), *(Path(root, *path.parts[:index]) for index in range(1, len(path.parts)))]:
            conftest = directory / 'conftest.py'
            if conftest.is_file():
                files.append(conftest)
        for conftest in files:
            other = self._load(conftest)
            if _has_hook(other):
                raise GiveUp(f'pytest_generate_tests in {conftest.relative_to(root).as_posix()}')
            self.layers.append(_fixtures(other.tree.body))
            for plugin in _plugins(other, root):
                self.layers.append(_fixtures(self._load(plugin).tree.body))
        for plugin in _plugins(module, root):
            self.layers.append(_fixtures(self._load(plugin).tree.body))
        if _has_hook(module):
            raise GiveUp('pytest_generate_tests in the test file')
        self.module_layer = len(self.layers)
        own = {}
        for source in module.star_imports:
            path = _module_file(root, source)
            if path is not None:
                own.update(_fixtures(self._load(path).tree.body))
            elif source.startswith('.') or source.split('.')[0] == TESTS:
                raise GiveUp(f'fixtures may come from "from {source} import *", which cannot be followed')
        own.update(_fixtures(module.tree.body))
        self.layers.append(own)
        for cls in classes:
            self.layers.append(_fixtures(cls.body, method=True))
        self.imported = {}

    def _load(self, path):
        try:
            return _module(path)
        except (OSError, SyntaxError, ValueError) as error:
            raise GiveUp(f'cannot read {path}: {error}') from None

    def lookup(self, name, top):
        """``(layer index, fixture)`` of the fixture a name means from layer ``top`` down, or None."""
        for index in range(top, -1, -1):
            fixture = self.layers[index].get(name)
            if fixture is None and index == self.module_layer and self.module.has(name):
                if name not in self.imported:
                    self.imported[name] = _imported_fixture(self.root, self.module, name)
                fixture = self.imported[name]
                if fixture is None:
                    raise GiveUp(f'fixture {name} comes from a binding that cannot be followed')
                if fixture is _NOT_FIXTURE:
                    fixture = None
            if fixture is not None:
                return index, fixture
        return None

    def parametrized(self, name, own_params=True):
        """True when requesting ``name`` brings fixture parameters in (directly or through its dependencies)."""
        seen = set()

        def visit(fixture_name, top, own):
            key = (fixture_name, top, own)
            if key in seen or top < 0:
                return False
            seen.add(key)
            found = self.lookup(fixture_name, top)
            if found is None:
                return False
            index, fixture = found
            if fixture.params and own:
                return True
            return any(visit(dep, index - 1 if dep == fixture_name else len(self.layers) - 1, True)
                       for dep in fixture.deps)

        return visit(name, len(self.layers) - 1, own_params)

    def autouse(self):
        return sorted({name for layer in self.layers for name, fixture in layer.items() if fixture.autouse})


# Resolution -------------------------------------------------------------------------------------------------------

def _find_class(root, module, name, depth=0):
    """``(class node, its module)`` for a class name bound in a module, following test imports; or None."""
    node = module.definitions.get(name)
    if isinstance(node, ast.ClassDef):
        return node, module
    if depth < 4 and name in module.imports:
        source, attribute = module.imports[name]
        path = _module_file(root, source) if attribute is not None else None
        if path is not None:
            try:
                return _find_class(root, _module(path), attribute, depth + 1)
            except (OSError, SyntaxError, ValueError):
                return None
    return None


def _class_chain(root, cls, module, depth=0):
    """The class and its bases that can be found, base classes first: list of ``(class node, module)``."""
    chain = []
    if depth > 8:
        return chain
    for base in cls.bases:
        if isinstance(base, ast.Name):
            found = _find_class(root, module, base.id)
            if found is not None:
                chain.extend(_class_chain(root, found[0], found[1], depth + 1))
    chain.append((cls, module))
    return chain


def _member(chain, name):
    """``(function node or None, module)`` of a member name in a class chain (the subclass wins)."""
    for cls, module in reversed(chain):
        found = None
        for statement in cls.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == name:
                found = statement
            elif isinstance(statement, ast.Assign) and name in [n for t in statement.targets
                                                                 for n in _stored_names(t)]:
                found = statement
        if found is not None:
            return found, module
    return None


def _locate(root, path, cls, function):
    """``(test module, function node, defining module, class chain)``; raises LookupError with the reason."""
    module = _module(Path(root, path))
    chain = []
    if cls is not None:
        found = _find_class(root, module, cls)
        if found is None:
            raise LookupError(f'no module-level class {cls} in {path}')
        chain = _class_chain(root, found[0], found[1])
    if function is None:
        return module, None, module, chain
    if chain:
        member = _member(chain, function)
        if member is None:
            raise LookupError(f'no method {function} in class {cls} of {path}')
        node, owner = member
    else:
        node = module.definitions.get(function)
        owner = module
        if node is None and module.has(function):
            node = module.bindings[function][-1]
        if node is None:
            raise LookupError(f'no module-level function {function} in {path}')
        if isinstance(node, ast.ClassDef):
            raise LookupError(f'{function} in {path} is a class, not a function')
    return module, node, owner, chain


def param_ids(root, path, cls, function):
    """pytest's parameter ids of a test function, in pytest's order; [] when it is not parametrized.

    Returns None when they cannot be computed statically (see the module docstring) or the function cannot be
    found.
    """
    try:
        return _param_ids(Path(root), Path(path), cls, function)
    except (GiveUp, LookupError, OSError, SyntaxError, ValueError):
        return None


def _param_ids(root, path, cls, function):
    module, node, owner, chain = _locate(root, path.as_posix(), cls, function)
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise GiveUp(f'{function} is not a function definition')
    for klass, klass_module in chain:
        class_marks = [_mark(decorator, klass_module) for decorator in klass.decorator_list]
        class_marks += _pytestmark(klass.body, klass_module)
        if any(mark.name == 'parametrize' for mark in class_marks):
            raise GiveUp(f'class {klass.name} has parametrize')
    function_marks = [_mark(decorator, owner) for decorator in reversed(node.decorator_list)]
    module_marks = _pytestmark(module.tree.body, module)
    calls = [(mark, owner) for mark in function_marks] + [(mark, module) for mark in module_marks]
    sets = [_parametrize(mark.call, where) for mark, where in calls
            if mark.name == 'parametrize' and mark.call is not None]
    if any(mark.name == 'parametrize' and mark.call is None for mark, _ in calls):
        raise GiveUp('parametrize mark without arguments')

    scope = _Scope(root, path, module, [klass for klass, _ in chain])
    direct = {name for item in sets for name in item.argnames if name not in item.indirect}
    indirect = {name for item in sets for name in item.indirect}
    requested = [name for name in _required_arguments(node, method=bool(chain)) if name not in direct]
    used = _usefixtures(function_marks, owner) + _usefixtures(module_marks, module)
    for klass, klass_module in chain:
        used += _usefixtures([_mark(decorator, klass_module) for decorator in klass.decorator_list]
                             + _pytestmark(klass.body, klass_module), klass_module)
    for name in [*requested, *used, *scope.autouse()]:
        if name in direct:
            continue
        if scope.parametrized(name, own_params=name not in indirect):
            raise GiveUp(f'fixture {name} has params')

    ids = ['']
    for item in sets:
        ids = [f'{prefix}-{part}' if prefix else part for prefix in ids for part in item.ids]
        if len(ids) > _MAX_IDS:
            raise GiveUp('too many parameter combinations')
    if not sets:
        return []
    if len(set(ids)) != len(ids):
        raise GiveUp('duplicate ids')
    return ids


def _listing(ids):
    shown = ', '.join(ids[:LISTED_IDS])
    more = len(ids) - LISTED_IDS
    return shown + (f' (and {more} more)' if more > 0 else '')


def resolve(root, nodeid):
    """Resolve a node id against the tree at ``root``; see :class:`Resolution`."""
    try:
        path, names, param = split(nodeid)
    except ValueError as error:
        return Resolution(nodeid, False, str(error), '', None, None, None, False)

    def result(ok, problem=None, cls=None, function=None, checked=False):
        return Resolution(nodeid, ok, problem, path, cls, function, param, checked)

    relative = Path(path)
    if relative.is_absolute() or '..' in relative.parts or '\\' in path:
        return result(False, f'{path} is not a relative path inside the tree')
    # One spelling per test: the status report finds a node's cases by its literal file part and the chip tier by
    # its prefix, so "./tests/x.py", "tests//x.py" or surrounding spaces would validate one way and match another.
    if nodeid != nodeid.strip() or relative.as_posix() != path:
        return result(False, f'{nodeid!r} is not written the way pytest reports it; write '
                             f'{relative.as_posix() + nodeid.strip()[len(path):]!r}')
    if not relative.parts or relative.parts[0] != TESTS:
        return result(False, f'{path} is not under {TESTS}/')
    if relative.suffix != '.py':
        return result(False, f'{path} is not a Python file')
    if not Path(root, relative).is_file():
        return result(False, f'no such file: {path}')
    if len(names) > 2:
        return result(False, 'nested classes are not supported; name a module-level class and its method')
    try:
        module = _module(Path(root, relative))
    except (OSError, SyntaxError, ValueError) as error:
        return result(False, f'cannot parse {path}: {error}')

    cls = function = None
    if len(names) == 2:
        cls, function = names
    elif len(names) == 1:
        if _find_class(Path(root), module, names[0]) is not None:
            cls = names[0]
        else:
            function = names[0]
    if cls is not None and not cls.startswith(CLASS_PREFIX):
        return result(False, f'pytest does not collect class {cls}: its name does not start with {CLASS_PREFIX}',
                      cls, function)
    if function is not None and not function.startswith(FUNCTION_PREFIX):
        return result(False, f'pytest does not collect {function}: its name does not start with '
                             f'{FUNCTION_PREFIX}', cls, function)
    try:
        _locate(Path(root), relative.as_posix(), cls, function)
    except (LookupError, OSError, SyntaxError, ValueError) as error:
        return result(False, str(error), cls, function)
    if param is None:
        return result(True, None, cls, function, True)
    if function is None:
        return result(False, f'a parameter needs a function: {nodeid}', cls, function)
    ids = param_ids(root, relative.as_posix(), cls, function)
    if ids is None:
        return result(True, None, cls, function, False)
    if param in ids:
        return result(True, None, cls, function, True)
    if not ids:
        return result(False, f'{function} is not parametrized, so [{param}] names no test', cls, function)
    return result(False, f'no case [{param}]; valid ids: {_listing(ids)}', cls, function)


def explain(root, nodeid):
    """Why the parameter ids of a node id cannot be computed, or None when they can (for messages)."""
    try:
        path, names, _ = split(nodeid)
        if not names:
            return 'the node id names a file'
        if len(names) == 2:
            cls, function = names
        else:
            if _find_class(Path(root), _module(Path(root, path)), names[0]) is not None:
                return 'the node id names a class'
            cls, function = None, names[0]
        _param_ids(Path(root), Path(path), cls, function)
    except (GiveUp, LookupError, OSError, SyntaxError, ValueError) as error:
        return str(error)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description='Resolve pytest node ids against the source tree (static).')
    parser.add_argument('nodeids', nargs='+', metavar='NODEID')
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[2]),
                        help='repository root (default: two levels above this file)')
    parser.add_argument('--ids', action='store_true', help='also print the computed parameter ids')
    arguments = parser.parse_args(argv)
    bad = 0
    for nodeid in arguments.nodeids:
        resolution = resolve(arguments.root, nodeid)
        if not resolution.ok:
            bad += 1
            print(f'BAD {nodeid}: {resolution.problem}')
        elif resolution.param is not None and not resolution.param_checked:
            print(f'UNCHECKED {nodeid}: {explain(arguments.root, nodeid)}')
        else:
            print(f'OK {nodeid}')
        if arguments.ids and resolution.ok and resolution.function is not None:
            ids = param_ids(arguments.root, resolution.path, resolution.cls, resolution.function)
            if ids is None:
                print(f'  ids: not computed ({explain(arguments.root, nodeid)})')
            else:
                print(f'  ids ({len(ids)}): {", ".join(ids) if ids else "none (not parametrized)"}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
