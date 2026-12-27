#!/usr/bin/env python3
"""Generate the operator catalogue, the API reference and the examples gallery of the documentation site.

    python3 tools/build_docs_catalogue.py              write every generated page and fill every marker block
                                                       (README.md, docs/**/*.md, mkdocs.yml)
    python3 tools/build_docs_catalogue.py --check      exit 1 when anything generated differs from what is on
                                                       disk, or the site checks find a problem; writes nothing
    python3 tools/build_docs_catalogue.py --pages      write only the generated pages (docs/operators/**,
                                                       docs/api/**, docs/examples.md); no block, no mkdocs.yml
    python3 tools/build_docs_catalogue.py --blocks FILE [FILE ...]
                                                       fill only the marker blocks of these files (no page written)
    python3 tools/build_docs_catalogue.py --names FILE [FILE ...]
                                                       report public names used in these Markdown files that do
                                                       not resolve; exit 1 when any is found; writes nothing
    python3 tools/build_docs_catalogue.py --root DIR   work on another checkout (default: the parent of tools/)

Standard library only. The script reads files as text and Python sources with ``ast``; it imports nothing from
the package and runs no other program, so it works without NumPy, MuJoCo or the device toolchain. The same input
always gives the same bytes. Exit codes: 0 done or current, 1 findings, 2 usage error. Each finding is printed as
``path:line: message``; when there is any, nothing is written.

Inputs
------
neuron_sim/ops/_manifest.py     the ``OPERATORS`` dict: name, summary, topic, status, internal, wired
neuron_sim/ops/operator.py      ``STATUSES``, ``_VERIFIED``, ``_HOST_CODE``, ``_KERNEL_ONLY``, the meaning of each
                                status (module
                                docstring) and the defaults of ``status`` and ``internal`` (the ``Operator`` dataclass)
neuron_sim/runtime/attach.py    ``MODES``, ``TERMS``, the meaning of each mode (module docstring) and the field
                                order of ``Stage``
neuron_sim/<dir>/solver.py      every top-level ``OPERATORS = {name: Stage(...)}`` table: how each public operator
                                of the topic is reached; for a term, the ``TERM_STATE`` and ``_CARRIED`` tables
                                (the ``Options`` and carried fields it needs) and the signature of its ``entry``
                                (or of the operator's reference), read from the source, so that the example names
                                every constant without a default, as ``runtime.attach.resolve`` requires; for a
                                ``step`` row that sets ``advance``, the ``_CARRIED`` fields of that advance and the
                                third element of its ``_VARIANTS`` row (the ``advance_inputs`` it requires). Table
                                values may be tuples, ``a + b``, ``*name`` and ``<module>.<NAME>`` of an imported
                                package module, followed to the module's source
neuron_sim/__init__.py          ``__all__`` and ``_LAZY``: the API pages
examples/README.md              the sections "Tutorials" and "Examples by topic": the gallery
mkdocs.yml                      read line by line: the nav regions and the nav check

Generated pages
---------------
docs/operators/index.md         status legend, counts, how operators are reached, the topics
docs/operators/<topic>.md       one page per manifest topic: public operators and building blocks
docs/api/index.md               the names of ``ns`` with their kind and summary
docs/api/<name>.md              one page per name of ``ns.__all__`` (except ``__version__``) with ``:::`` directives
docs/api/settings.md            the names of ``_LAZY`` that are not in ``__all__`` and are not modules
docs/examples.md                the gallery

Marker blocks
-------------
In README.md and every hand-written ``docs/**/*.md`` page, the lines between ``<!-- catalogue:<name> -->`` and
``<!-- /catalogue:<name> -->`` are replaced. Names: ``total`` (one sentence with the operator counts),
``status`` (counts by topic and status) and ``reach`` (counts by topic and how the operators are reached).
In ``mkdocs.yml``, the lines between ``# catalogue:<region>`` and ``# /catalogue:<region>`` are replaced by nav
entries at the indentation of the start marker. Regions: ``nav-api`` and ``nav-operators``.

Every ``:::`` path is the module that defines the object plus its name, found statically: top-level classes,
functions and assignments, ``from ... import`` chains (absolute and relative), ``_LAZY`` tables and the
``from P import M`` lines inside a module ``__getattr__``. An assignment to another name (``asset = path``,
``Config = step_sph.Config``) is followed to the object it names.

Site checks (``--check``)
-------------------------
- every generated page and block is current, and no file under docs/operators or docs/api is left over;
- every page of the mkdocs.yml nav exists under docs/, and every ``.md`` file under docs/ is in the nav;
- every relative link of README.md and docs/**/*.md resolves; a docs page links only inside docs/;
- every ``:::`` path under docs/api resolves.

``--names`` reports, in code spans and code blocks, every ``ns.<a>[.<b>...]`` that does not resolve from
``neuron_sim`` (a member of a class is accepted when the class body, a method assigning ``self.<member>``, or a
base class defined in the package defines it) and every ``sim.<m>``, ``scene.<m>`` and ``camera.<m>`` that is not
a member of ``neuron_sim.sim.Sim``, ``neuron_sim.scene.Scene`` or ``neuron_sim.camera.Camera``. A file name such as
``scene.py`` (a receiver, then a file suffix that nothing is called on) is skipped. Calls on other variables are
not checked. It is a helper for page writers; it does not prove a page right.
"""

import argparse
import ast
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

PACKAGE = 'neuron_sim'
MANIFEST = 'neuron_sim/ops/_manifest.py'
OPERATOR_MODULE = 'neuron_sim/ops/operator.py'
ATTACH_MODULE = 'neuron_sim/runtime/attach.py'
PACKAGE_INIT = 'neuron_sim/__init__.py'
EXAMPLES_README = 'examples/README.md'
README = 'README.md'
MKDOCS = 'mkdocs.yml'
DOCS = 'docs'
OPERATORS_DIR = 'docs/operators'
API_DIR = 'docs/api'
EXAMPLES_PAGE = 'docs/examples.md'
GENERATED_DIRS = (OPERATORS_DIR, API_DIR)
SCRIPT = 'tools/build_docs_catalogue.py'
HEADER = f'<!-- Generated by {SCRIPT}; do not edit. Run the script after changing {{source}}. -->'
MAX_STEPS = 8
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

BLOCKS = ('total', 'status', 'reach')
REGIONS = ('nav-api', 'nav-operators')
BLOCK_START = re.compile(r'^<!-- catalogue:([a-z-]+) -->$')
BLOCK_END = re.compile(r'^<!-- /catalogue:([a-z-]+) -->$')
REGION_START = re.compile(r'^(\s*)# catalogue:([a-z-]+)$')
REGION_END = re.compile(r'^\s*# /catalogue:([a-z-]+)$')

# How an operator is reached, by Stage mode (the modes themselves are read from neuron_sim/runtime/attach.py; a
# mode without a text here is a finding). Column of the reach table for each mode; the term modes (attach.py
# TERMS) share the column 'Terms'.
REACH_COLUMNS = {'step': 'In the step', 'query': 'Queries', 'tool': 'Tools', 'standalone': 'By name'}
TERMS_COLUMN = 'Terms'
TERM_WHEN = {'before': 'before the step', 'after': 'after the step', 'reset': 'after a reset'}
NO_ROW = 'no table row'
WIRED = 'used by the engine or a public function'
# The words that open the reach text of an operator declared ``standalone=True``.
STANDALONE = 'standalone utility, no Sim path runs it'
# The words that open the reach text of a public operator of a topic without a table that the Sim does not reach
# and that is not declared standalone.
NOT_REACHED = 'not reachable from a Sim yet'
# The Options field of a step row that selects another advance, and the field that takes that advance's inputs.
ADVANCE = 'advance'
ADVANCE_INPUTS = 'advance_inputs'
# The constraint Options field whose rows run inside the rigid maximal-coordinate step (see rigid_call).
MAXIMAL = 'maximal'
# The coupling Options field whose step rows are selected by an ns.coupling.Link of the row's topics.
LINKS = 'links'
# How deep string_tuple follows names, ``a + b``, ``*name`` and ``<module>.<NAME>``.
MAX_DEPTH = 4

# The receivers that --names checks, and the class each one is an instance of.
RECEIVERS = {'sim': ('neuron_sim.sim', 'Sim'), 'scene': ('neuron_sim.scene', 'Scene'),
             'camera': ('neuron_sim.camera', 'Camera')}

# A receiver followed by one of these suffixes and nothing more is a file name (``scene.py`` in a layout tree), not
# a member access, so --names skips it.
FILE_SUFFIXES = ('json', 'md', 'npz', 'obj', 'py', 'stl', 'toml', 'txt', 'usda', 'xml', 'yml')

EXAMPLES_INTRO = (
    'Every example is a small program on the public API: `import neuron_sim as ns`, the names in `ns.*` and the '
    'methods of the objects they return. The commands below are run from the repository root, for example '
    '`python examples/quick_start.py`. Every script takes `--device`, `--nenv`, `--steps` and `--out`, and writes '
    'a `summary.json` with its results to the `--out` folder; `--help` lists the other options of a script. The '
    'devices of an example are the ones in the `DEVICES` tuple near the top of its file, and `--device` accepts '
    'only those.')
EXAMPLES_OUTRO = 'The full list, the options of each script and how the examples are tested: `examples/README.md`.'
EXAMPLES_SECTIONS = ('Tutorials', 'Examples by topic')
EXAMPLES_RUN_WORDS = ('--device', '--nenv', '--steps', '--out', 'summary.json')


class Findings:
    """Collected problems, each ``(path, line, message)``."""

    def __init__(self):
        self.items = []

    def add(self, path, line, message):
        item = (str(path), int(line or 1), message)
        if item not in self.items:
            self.items.append(item)

    def __bool__(self):
        return bool(self.items)

    def __len__(self):
        return len(self.items)

    def print(self, stream=None):
        for path, line, message in sorted(self.items):
            print(f'{path}:{line}: {message}', file=stream or sys.stdout)


class Unresolved(Exception):
    """A name the static resolver cannot follow."""


# ----------------------------------------------------------------------------------------------- reading


def read_text(path):
    with open(path, 'rb') as handle:
        return handle.read().decode('utf-8-sig')


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)


def parse_file(root, relative, findings):
    """The syntax tree of a repository file, or None (with a finding) when it cannot be read or parsed."""
    try:
        return ast.parse(read_text(root / relative), filename=relative)
    except OSError as error:
        findings.add(relative, 1, f'cannot read the file: {error.strerror or error}')
    except (SyntaxError, ValueError) as error:
        findings.add(relative, getattr(error, 'lineno', 1), f'cannot parse the file: {error}')
    return None


def top_assignment(tree, name):
    """The value node of the last top-level ``name = ...`` (or annotated assignment) of a module, or None."""
    found = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            found = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name \
                and node.value is not None:
            found = node.value
    return found


def literal(tree, name, path, findings):
    """``ast.literal_eval`` of a top-level assignment, or None with a finding."""
    node = top_assignment(tree, name)
    if node is None:
        findings.add(path, 1, f'no top-level assignment of {name}')
        return None
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        findings.add(path, node.lineno, f'{name} is not a literal')
        return None


def class_node(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def dataclass_defaults(node):
    """``{field: default}`` of the annotated fields with a literal default in a class body, in order."""
    defaults = {}
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
            try:
                defaults[item.target.id] = ast.literal_eval(item.value)
            except (ValueError, TypeError, SyntaxError):
                defaults[item.target.id] = None
    return defaults


def dataclass_fields(node):
    return [item.target.id for item in node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]


# ----------------------------------------------------------------------------------------------- Markdown text


def rst_to_markdown(text):
    """Docstring markup to Markdown: ``x`` and :role:`x` become `x`."""
    text = re.sub(r':[a-z]+:`~?([^`]+)`', r'`\1`', text)
    return re.sub(r'``(.+?)``', r'`\1`', text)


def cell(text):
    """Text for one table cell: one line, Markdown code spans, pipes escaped."""
    text = ' '.join(rst_to_markdown(str(text)).split())
    return text.replace('|', '\\|')


def number(value):
    return f'{value:,}'


def counted(value, noun):
    """'1 building block', '437 building blocks'."""
    return f'{number(value)} {noun}' + ('' if value == 1 else 's')


def capitalised(text):
    return text[:1].upper() + text[1:]


def summary_line(doc):
    """The first paragraph of a docstring, as one line of Markdown (empty when there is no docstring)."""
    if not doc:
        return ''
    return ' '.join(doc.strip().split('\n\n')[0].split())


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return lines


def fence_of(line):
    """The fence a line opens or closes (``` or ~~~ with its length), or None."""
    match = re.match(r'^\s{0,3}(`{3,}|~{3,})', line)
    return match.group(1) if match else None


def markdown_lines(text):
    """``(line number, line, in_code_block)`` for every line; fence lines count as code."""
    fence = None
    for number_, line in enumerate(text.split('\n'), 1):
        mark = fence_of(line)
        if fence is None and mark:
            fence = mark
            yield number_, line, True
        elif fence is not None:
            if mark and mark[0] == fence[0] and len(mark) >= len(fence) and not line.strip()[len(mark):].strip():
                fence = None
            yield number_, line, True
        else:
            yield number_, line, False


CODE_SPAN = re.compile(r'(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)')


def without_code_spans(line):
    return CODE_SPAN.sub(lambda match: ' ' * len(match.group(0)), line)


def code_spans(line):
    return [match.group(2) for match in CODE_SPAN.finditer(line)]


LINK = re.compile(r'!?\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*<?([^)\s>]*)>?(?:\s+"[^"]*")?\s*\)')
REFERENCE_LINK = re.compile(r'^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$')


def is_relative(target):
    return bool(target) and not target.startswith('#') and not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) \
        and not target.startswith('//')


# ----------------------------------------------------------------------------------------------- static resolver


class Target:
    """What a public name is: the module that defines it, its name there (None for a module), kind, summary."""

    def __init__(self, module, name, kind, doc='', node=None):
        self.module, self.name, self.kind, self.doc, self.node = module, name, kind, doc, node

    @property
    def path(self):
        return self.module if self.name is None else f'{self.module}.{self.name}'


def is_type_checking(test):
    return (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING') or \
        (isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING')


class Resolver:
    """Resolve names of the package to their defining module by reading the source with ``ast``.

    ``resolve(module, name)``:

    1. The module's source: ``neuron_sim/a/b.py``, else ``neuron_sim/a/b/__init__.py``.
    2. Its top level (and the bodies of top-level ``if`` / ``try`` blocks, except ``if TYPE_CHECKING:``), last
       binding wins: ``class`` -> class, ``def`` -> function, an assignment -> constant (an assignment of
       another name, ``a = b`` or ``a = module.b``, is followed), ``from X import n [as name]`` -> ``X.n`` when
       that is a module that ``X`` does not bind itself, else ``(X, n)``; ``import X [as name]`` -> module.
    3. Else ``_LAZY = {name: (module, attribute)}`` of the module (attribute None -> the module). The package
       root ``neuron_sim`` reads ``_LAZY`` first.
    4. Else, when the module has ``def __getattr__``, every ``from P import M`` inside it is a candidate: the module
       ``P.M`` when it is one, else ``P``. The first candidate that binds the name at its top level wins.
    5. Else ``from X import *`` modules, then a submodule ``module.name``.

    At most ``MAX_STEPS`` steps are followed; a loop or a dead end raises :class:`Unresolved`.
    """

    def __init__(self, root):
        self.root = Path(root)
        self._trees = {}
        self._bindings = {}

    # -- modules

    def source(self, module):
        """Repository-relative path of a package module, or None."""
        if module != PACKAGE and not module.startswith(PACKAGE + '.'):
            return None
        base = module.replace('.', '/')
        for candidate in (f'{base}.py', f'{base}/__init__.py'):
            if (self.root / candidate).is_file():
                return candidate
        return None

    def is_module(self, module):
        return self.source(module) is not None

    def is_package(self, module):
        path = self.source(module)
        return path is not None and path.endswith('/__init__.py')

    def tree(self, module):
        if module not in self._trees:
            path = self.source(module)
            tree = None
            if path is not None:
                try:
                    tree = ast.parse(read_text(self.root / path), filename=path)
                except (OSError, SyntaxError, ValueError):
                    tree = None
            self._trees[module] = tree
        return self._trees[module]

    def absolute(self, module, node):
        """The absolute module name of an ``ImportFrom`` inside ``module``."""
        if not node.level:
            return node.module or ''
        parts = module.split('.')
        if not self.is_package(module):
            parts = parts[:-1]
        if node.level > 1:
            parts = parts[:len(parts) - (node.level - 1)]
        if node.module:
            parts.append(node.module)
        return '.'.join(parts)

    def _statements(self, body):
        for node in body:
            if isinstance(node, ast.If):
                if not is_type_checking(node.test):
                    yield from self._statements(node.body)
                    yield from self._statements(node.orelse)
            elif isinstance(node, ast.Try):
                for part in (node.body, *(handler.body for handler in node.handlers), node.orelse, node.finalbody):
                    yield from self._statements(part)
            else:
                yield node

    def bindings(self, module):
        """``(names, stars, lazy, getattr_node)`` of a module's top level; names map to binding tuples."""
        if module in self._bindings:
            return self._bindings[module]
        names, stars, lazy, getattr_node = {}, [], {}, None
        tree = self.tree(module)
        if tree is not None:
            for node in self._statements(tree.body):
                if isinstance(node, ast.ClassDef):
                    names[node.name] = ('class', node)
                elif isinstance(node, FUNCTIONS):
                    names[node.name] = ('function', node)
                    if node.name == '__getattr__':
                        getattr_node = node
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if node.value is None:
                        continue
                    for target in targets:
                        if isinstance(target, ast.Name):
                            names[target.id] = ('assign', node)
                            if target.id == '_LAZY':
                                try:
                                    lazy = dict(ast.literal_eval(node.value))
                                except (ValueError, TypeError, SyntaxError):
                                    lazy = {}
                        elif isinstance(target, (ast.Tuple, ast.List)):
                            for item in target.elts:
                                if isinstance(item, ast.Name):
                                    names[item.id] = ('constant', node)
                elif isinstance(node, ast.ImportFrom):
                    source = self.absolute(module, node)
                    for alias in node.names:
                        if alias.name == '*':
                            stars.append(source)
                        else:
                            names[alias.asname or alias.name] = ('from', source, alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname:
                            names[alias.asname] = ('module', alias.name)
                        else:
                            first = alias.name.split('.')[0]
                            names[first] = ('module', first)
        self._bindings[module] = (names, stars, lazy, getattr_node)
        return self._bindings[module]

    def getattr_candidates(self, module):
        """Modules named by the ``from P import M`` lines inside the module's ``__getattr__``, in order."""
        node = self.bindings(module)[3]
        found = []
        if node is None:
            return found
        for item in ast.walk(node):
            if isinstance(item, ast.ImportFrom):
                source = self.absolute(module, item)
                for alias in item.names:
                    candidate = f'{source}.{alias.name}'
                    candidate = candidate if self.is_module(candidate) else source
                    if self.is_module(candidate) and candidate not in found:
                        found.append(candidate)
        return found

    # -- names

    def docstring(self, node):
        try:
            return ast.get_docstring(node) or ''
        except TypeError:
            return ''

    def module_target(self, module):
        tree = self.tree(module)
        return Target(module, None, 'module', self.docstring(tree) if tree is not None else '', tree)

    def resolve(self, module, name, steps=0, seen=None):
        """The :class:`Target` that ``module.name`` refers to; raises :class:`Unresolved`."""
        seen = set() if seen is None else seen
        if (module, name) in seen:
            raise Unresolved(f'{module}.{name} refers to itself')
        if steps > MAX_STEPS:
            raise Unresolved(f'{module}.{name}: more than {MAX_STEPS} steps')
        seen.add((module, name))
        if not self.is_module(module):
            raise Unresolved(f'no module {module}')
        names, stars, lazy, _ = self.bindings(module)
        if module == PACKAGE and name in lazy:
            return self._lazy(lazy[name], module, name, steps, seen)
        if name in names:
            return self._binding(module, name, names[name], steps, seen)
        if name in lazy:
            return self._lazy(lazy[name], module, name, steps, seen)
        for candidate in self.getattr_candidates(module):
            if name in self.bindings(candidate)[0]:
                return self.resolve(candidate, name, steps + 1, seen)
        for star in stars:
            try:
                return self.resolve(star, name, steps + 1, seen)
            except Unresolved:
                continue
        if self.is_module(f'{module}.{name}'):
            return self.module_target(f'{module}.{name}')
        raise Unresolved(f'{module} does not define {name}')

    def _lazy(self, entry, module, name, steps, seen):
        try:
            target_module, attribute = entry
        except (TypeError, ValueError):
            raise Unresolved(f'{module}._LAZY[{name!r}] is not a (module, attribute) pair') from None
        if attribute is None:
            if not self.is_module(target_module):
                raise Unresolved(f'{module}._LAZY[{name!r}] names no module {target_module}')
            return self.module_target(target_module)
        return self.resolve(target_module, attribute, steps + 1, seen)

    def _binding(self, module, name, binding, steps, seen):
        kind = binding[0]
        if kind == 'class':
            return Target(module, name, 'class', self.docstring(binding[1]), binding[1])
        if kind == 'function':
            return Target(module, name, 'function', self.docstring(binding[1]), binding[1])
        if kind == 'module':
            if not self.is_module(binding[1]):
                raise Unresolved(f'{module}.{name} is the module {binding[1]}, which is not part of {PACKAGE}')
            return self.module_target(binding[1])
        if kind == 'from':
            source, original = binding[1], binding[2]
            if not self.is_module(source):
                raise Unresolved(f'{module}.{name} comes from {source}, which is not part of {PACKAGE}')
            submodule = f'{source}.{original}'
            source_names, _, source_lazy, _ = self.bindings(source)
            if self.is_module(submodule) and original not in source_names and original not in source_lazy:
                return self.module_target(submodule)
            return self.resolve(source, original, steps + 1, seen)
        node = binding[1]
        if kind == 'assign':
            followed = self._alias(module, node.value, steps, seen)
            if followed is not None:
                return followed
        return Target(module, name, 'constant', self._attribute_doc(module, node), node)

    def _alias(self, module, value, steps, seen):
        """The target of ``name = other`` or ``name = module.attribute`` when it is a class, function or module."""
        chain = []
        while isinstance(value, ast.Attribute):
            chain.insert(0, value.attr)
            value = value.value
        if not isinstance(value, ast.Name):
            return None
        try:
            target = self.resolve(module, value.id, steps + 1, set(seen))
            for part in chain:
                if target.kind != 'module':
                    return None
                target = self.resolve(target.module, part, steps + 1, set(seen))
        except Unresolved:
            return None
        return target if target.kind in ('class', 'function', 'module') else None

    def _attribute_doc(self, module, node):
        """The string literal right after an assignment (an attribute docstring), or ''."""
        tree = self.tree(module)
        body = tree.body if tree is not None else []
        for position, item in enumerate(body):
            if item is node and position + 1 < len(body):
                following = body[position + 1]
                if isinstance(following, ast.Expr) and isinstance(following.value, ast.Constant) \
                        and isinstance(following.value.value, str):
                    return following.value.value
        return ''

    def resolve_path(self, dotted):
        """Resolve a dotted path such as ``neuron_sim.rigid.solver.Options`` or ``neuron_sim.ops``."""
        parts = dotted.split('.')
        if parts[0] != PACKAGE:
            raise Unresolved(f'{dotted} is not under {PACKAGE}')
        cut = 1
        for position in range(len(parts), 0, -1):
            if self.is_module('.'.join(parts[:position])):
                cut = position
                break
        target = self.module_target('.'.join(parts[:cut]))
        for part in parts[cut:]:
            target = self.member(target, part)
        return target

    def member(self, target, part):
        """``target.part``: a name of a module, or a member of a class."""
        if target.kind == 'module':
            return self.resolve(target.module, part)
        if target.kind == 'class':
            found = self.class_member(target, part)
            if found is None:
                raise Unresolved(f'{target.path} has no member {part}')
            return found
        raise Unresolved(f'{target.path} is a {target.kind}; {part} cannot be checked')

    def class_member(self, target, part, steps=0):
        """The member ``part`` of a class target (a nested class, or a constant-kind target), or None."""
        node = target.node
        if node is None or steps > MAX_STEPS:
            return None
        for item in node.body:
            if isinstance(item, ast.ClassDef) and item.name == part:
                return Target(target.module, f'{target.name}.{part}', 'class', self.docstring(item), item)
            if isinstance(item, FUNCTIONS) and item.name == part:
                return Target(target.module, f'{target.name}.{part}', 'member', self.docstring(item), item)
            if isinstance(item, (ast.Assign, ast.AnnAssign)):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                for name in targets:
                    if isinstance(name, ast.Name) and name.id == part:
                        return Target(target.module, f'{target.name}.{part}', 'member', '', item)
        for method in node.body:
            if isinstance(method, FUNCTIONS):
                if method.name == '__getattr__':
                    return Target(target.module, f'{target.name}.{part}', 'member', '', method)
                for item in ast.walk(method):
                    targets = item.targets if isinstance(item, ast.Assign) else \
                        [item.target] if isinstance(item, (ast.AnnAssign, ast.AugAssign)) else []
                    for name in targets:
                        if isinstance(name, ast.Attribute) and name.attr == part and \
                                isinstance(name.value, ast.Name) and name.value.id == 'self':
                            return Target(target.module, f'{target.name}.{part}', 'member', '', item)
        for base in node.bases:
            base_target = self.expression_target(target.module, base)
            if base_target is not None and base_target.kind == 'class':
                found = self.class_member(base_target, part, steps + 1)
                if found is not None:
                    return found
        return None

    def expression_target(self, module, expression):
        """The target of a base-class expression (``Name``, ``a.B`` or ``Generic[...]``), or None."""
        if isinstance(expression, ast.Subscript):
            expression = expression.value
        chain = []
        while isinstance(expression, ast.Attribute):
            chain.insert(0, expression.attr)
            expression = expression.value
        if not isinstance(expression, ast.Name):
            return None
        try:
            target = self.resolve(module, expression.id)
            for part in chain:
                target = self.member(target, part)
        except Unresolved:
            return None
        return target

    def public_names(self, module):
        """``(names, source)`` of a module: its literal ``__all__``, else the keys of its ``_LAZY``, else None."""
        tree = self.tree(module)
        if tree is None:
            raise Unresolved(f'no module {module}')
        node = top_assignment(tree, '__all__')
        if node is not None:
            try:
                names = list(ast.literal_eval(node))
            except (ValueError, TypeError, SyntaxError):
                raise Unresolved(f'{module}.__all__ is not a literal') from None
            return names, '__all__'
        lazy = self.bindings(module)[2]
        if lazy:
            return list(lazy), '_LAZY'
        return None, None


# ----------------------------------------------------------------------------------------------- inputs


class Vocabulary:
    """Status and mode words read from the package."""

    def __init__(self):
        self.statuses = ()
        self.verified = {}
        self.host_code = ''
        self.kernel_only = ''
        self.meaning = {}
        self.status_default = None
        self.internal_default = None
        self.modes = ()
        self.terms = ()
        self.mode_meaning = {}
        self.stage_fields = ['mode', 'option', 'value']


def docstring_entries(doc, pattern):
    """``{key: text}`` of a docstring list whose entries start at column 0 with ``pattern`` (groups key, text);
    indented lines continue the entry above, a blank line ends it."""
    entries, current = {}, None
    for line in doc.split('\n'):
        match = pattern.match(line)
        if match:
            current = match.group(1)
            entries[current] = match.group(2).strip()
        elif current is not None and line.strip() and line[:1].isspace():
            entries[current] += ' ' + line.strip()
        else:
            current = None
    return entries


def read_vocabulary(root, findings):
    vocabulary = Vocabulary()
    tree = parse_file(root, OPERATOR_MODULE, findings)
    if tree is not None:
        vocabulary.statuses = tuple(literal(tree, 'STATUSES', OPERATOR_MODULE, findings) or ())
        vocabulary.verified = dict(literal(tree, '_VERIFIED', OPERATOR_MODULE, findings) or {})
        vocabulary.host_code = literal(tree, '_HOST_CODE', OPERATOR_MODULE, findings) or ''
        vocabulary.kernel_only = literal(tree, '_KERNEL_ONLY', OPERATOR_MODULE, findings) or ''
        doc = ast.get_docstring(tree) or ''
        vocabulary.meaning = docstring_entries(doc, re.compile(r'^``"([a-z_]+)"``\s+(.+)$'))
        operator = class_node(tree, 'Operator')
        if operator is None:
            findings.add(OPERATOR_MODULE, 1, 'no Operator class')
        else:
            defaults = dataclass_defaults(operator)
            for field in ('status', 'internal'):
                if field not in defaults:
                    findings.add(OPERATOR_MODULE, operator.lineno, f'Operator.{field} has no literal default')
            vocabulary.status_default = defaults.get('status')
            vocabulary.internal_default = defaults.get('internal')
        for status in vocabulary.statuses:
            if status not in vocabulary.verified:
                findings.add(OPERATOR_MODULE, 1, f'status {status!r} has no words in _VERIFIED')
            if status not in vocabulary.meaning:
                findings.add(OPERATOR_MODULE, 1, f'status {status!r} has no meaning in the module docstring')
    tree = parse_file(root, ATTACH_MODULE, findings)
    if tree is not None:
        vocabulary.modes = tuple(literal(tree, 'MODES', ATTACH_MODULE, findings) or ())
        vocabulary.terms = tuple(literal(tree, 'TERMS', ATTACH_MODULE, findings) or ())
        doc = ast.get_docstring(tree) or ''
        modes = '|'.join(re.escape(mode) for mode in vocabulary.modes) or '(?!)'
        vocabulary.mode_meaning = docstring_entries(doc, re.compile(rf'^({modes})\s{{2,}}(.+)$'))
        stage = class_node(tree, 'Stage')
        if stage is None:
            findings.add(ATTACH_MODULE, 1, 'no Stage class')
        else:
            vocabulary.stage_fields = dataclass_fields(stage)
        for mode in vocabulary.modes:
            if mode not in vocabulary.mode_meaning:
                findings.add(ATTACH_MODULE, 1, f'mode {mode!r} has no meaning in the module docstring')
            if mode not in REACH_COLUMNS and mode not in vocabulary.terms:
                findings.add(SCRIPT, 1, f'mode {mode!r} of {ATTACH_MODULE} has no text in this script')
        for mode in vocabulary.terms:
            if mode not in TERM_WHEN:
                findings.add(SCRIPT, 1, f'term mode {mode!r} of {ATTACH_MODULE} has no text in this script')
    return vocabulary


class Operator:
    """One manifest row, as the catalogue uses it."""

    def __init__(self, name, row, vocabulary):
        self.name = name
        self.summary = row.get('summary', '')
        self.topic = row.get('topic', '')
        self.status = row.get('status', vocabulary.status_default)
        self.internal = bool(row.get('internal', vocabulary.internal_default))
        self.wired = bool(row.get('wired', False))
        self.standalone = bool(row.get('standalone', False))
        self.roles = tuple(role for role in ('kernel', 'reference', 'static', 'host') if row.get(role))
        self.module = row.get('module', '')
        self.shape = row.get('shape', '')
        self.reference = tuple(row.get('reference', ()))
        self.reference_entry = row.get('reference_entry')
        self.kernel = tuple(row.get('kernel', ()))
        self.host = tuple(row.get('host', ()))
        self.static = tuple(row.get('static', ()))
        self.pattern = row.get('pattern')
        self.device_entry = row.get('device_entry')
        self.prepare = row.get('prepare')

    @property
    def invocation(self):
        """The invocation pattern (the rule of ``Operator.invocation``): ``pattern`` when declared, else derived."""
        if self.pattern:
            return self.pattern
        if self.device_entry is not None:
            return 'entry'
        if self.prepare is not None:
            return 'prepared'
        if self.kernel:
            return 'ports' if 'build' in self.kernel else 'emitter'
        return 'reference' if self.reference else 'host'

    @property
    def default_reference(self):
        """The reference function ``ops.reference(name)`` calls (the rule of ``Operator.default_reference``)."""
        if self.reference_entry is not None:
            return self.reference_entry
        if 'run' in self.reference:
            return 'run'
        if self.name in self.reference:
            return self.name
        return self.reference[0] if len(self.reference) == 1 else None


def read_manifest(root, vocabulary, findings):
    tree = parse_file(root, MANIFEST, findings)
    if tree is None:
        return {}
    rows = literal(tree, 'OPERATORS', MANIFEST, findings)
    if not isinstance(rows, dict):
        return {}
    operators = {}
    for name in sorted(rows):
        operator = Operator(name, rows[name], vocabulary)
        if operator.status not in vocabulary.statuses:
            findings.add(MANIFEST, 1, f'{name}: unknown status {operator.status!r}')
        if not operator.topic:
            findings.add(MANIFEST, 1, f'{name}: no topic')
        operators[name] = operator
    return operators


class Row:
    """One ``Stage(...)`` of a topic's ``OPERATORS`` table.

    ``constants`` is the row's tuple of constant names (None when it is not a literal), ``reads`` the
    ``{parameter: source}`` pairs of its port map that are string literals and ``entry`` the node of its
    ``entry=``. ``advance`` is the advance a ``step`` row selects with ``Options(advance=...)`` (the string
    value of the row when its option is ``advance``, else None).

    Filled by :func:`term_examples`: ``uses`` (the constants a term example names), ``fields`` (the ``Options``
    fields the term or step row reads, from the topic's ``TERM_STATE``), ``variant`` (the ``(field, value)``
    setting a term needs, from the topic's ``TERM_VARIANT``; empty when none), ``switch`` (the ``(field, value
    source)`` of an ``Options`` field that appends the term by itself, from the topic's ``TERM_SWITCH``; empty
    when none), ``arguments`` (the keywords a query or tool row cannot run without, see :func:`call_arguments`;
    None when the entry cannot be read), ``carried`` (the ``carried=``
    fields of the term or of the selected advance, from ``_CARRIED``; None when they cannot be read) and
    ``inputs`` (the ``advance_inputs`` the selected advance requires, from its ``_VARIANTS`` row; None when they
    cannot be read). For a coupling term or variant row, ``links`` holds the topic pairs of the ``ns.coupling.Link``
    it runs on and ``stepped`` whether that link runs a coupling step (given with arrays) rather than joining
    two attached topics; see :func:`coupling_links`. For a query or tool row, ``state`` holds the ``(field,
    value)`` settings of the ``Options`` fields the call needs attached (from the topic's ``CALL_STATE``) and
    ``device`` the kernel device the call needs (from the topic's ``CALL_DEVICE``; None when any device works).
    ``selected`` is, for a ``step`` row whose option takes ``ns.ops.Use(<value>, **constants)``, the constants
    that call names (None for any other row); see :func:`option_constants`.
    """

    def __init__(self, mode, option, value, reason, line, constants=(), reads=None, entry=None, advance=None):
        self.mode, self.option, self.value, self.reason, self.line = mode, option, value, reason, line
        self.constants, self.reads, self.entry, self.advance = constants, dict(reads or {}), entry, advance
        self.uses, self.fields, self.carried, self.inputs = (), (), (), ()
        self.variant, self.selected, self.switch, self.arguments = (), None, (), ()
        self.links, self.stepped = (), False
        self.state, self.device = (), None


def stage_arguments(call, fields):
    """``{field: node}`` of a ``Stage(...)`` call, positional arguments mapped to the dataclass field order."""
    arguments = {}
    for position, node in enumerate(call.args):
        if position < len(fields):
            arguments[fields[position]] = node
    for keyword in call.keywords:
        if keyword.arg is not None:
            arguments[keyword.arg] = keyword.value
    return arguments


def is_stage(node):
    return isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id == 'Stage')
        or (isinstance(node.func, ast.Attribute) and node.func.attr == 'Stage'))


def constant_text(node):
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None
    return value if isinstance(value, str) else None


def top_function(tree, name):
    """The last top-level ``def name`` of ``tree``, or None."""
    found = None
    for node in tree.body if tree is not None else ():
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            found = node
    return found


def helper_pairs(call, tree, depth):
    """The ``{key: value}`` pairs a call of a top-level dict helper of ``tree`` returns, read without running it.

    The helper takes only ``*names`` and returns either a dict comprehension ``{name: f'<prefix>{name}' for name
    in names}`` or a dict display of string pairs and ``**<helper>(*names)``, as ``mpm.solver._state`` and
    ``_frame`` do. The call passes string literals (or a starred module-level tuple of them). Any other form
    gives an empty dict.
    """
    function = top_function(tree, call.func.id) if isinstance(call.func, ast.Name) else None
    if function is None or call.keywords:
        return {}
    arguments = function.args
    body = [node for node in function.body
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
    if (arguments.vararg is None or arguments.posonlyargs or arguments.args or arguments.kwonlyargs
            or arguments.kwarg is not None or len(body) != 1 or not isinstance(body[0], ast.Return)):
        return {}
    names = string_tuple(ast.Tuple(elts=list(call.args), ctx=ast.Load()), tree)
    if names is None:
        return {}
    return returned_pairs(body[0].value, arguments.vararg.arg, names, call, tree, depth)


def returned_pairs(node, vararg, names, call, tree, depth):
    """The pairs of a dict helper's return expression ``node`` for the given ``names`` (see :func:`helper_pairs`)."""
    pairs = {}
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:
                forwards = (isinstance(value, ast.Call) and len(value.args) == 1 and not value.keywords
                            and isinstance(value.args[0], ast.Starred)
                            and isinstance(value.args[0].value, ast.Name) and value.args[0].value.id == vararg)
                if not forwards or depth >= 4:
                    return {}
                inner = ast.Call(func=value.func, args=list(call.args), keywords=[])
                pairs.update(helper_pairs(inner, tree, depth + 1))
                continue
            key, value = constant_text(key), constant_text(value)
            if key is None or value is None:
                return {}
            pairs[key] = value
        return pairs
    if isinstance(node, ast.DictComp) and len(node.generators) == 1:
        loop = node.generators[0]
        if (not isinstance(loop.target, ast.Name) or loop.ifs or not isinstance(loop.iter, ast.Name)
                or loop.iter.id != vararg or not isinstance(node.key, ast.Name) or node.key.id != loop.target.id):
            return {}
        for name in names:
            if isinstance(node.value, ast.Name) and node.value.id == loop.target.id:
                text = name
            elif isinstance(node.value, ast.JoinedStr):
                parts = []
                for part in node.value.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        parts.append(part.value)
                    elif (isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name)
                          and part.value.id == loop.target.id and part.format_spec is None and part.conversion == -1):
                        parts.append(name)
                    else:
                        return {}
                text = ''.join(parts)
            else:
                return {}
            pairs[name] = text
    return pairs


def string_pairs(node, tree, depth=0):
    """The ``{key: value}`` pairs of a dict display whose key and value are both string literals.

    A module-level name and a ``**name`` inside the display are followed to their dict in ``tree``, and a
    ``**<helper>(...)`` to the pairs that helper returns (:func:`helper_pairs`).
    """
    pairs = {}
    if isinstance(node, ast.Name) and depth < 4:
        return string_pairs(top_assignment(tree, node.id), tree, depth + 1)
    if isinstance(node, ast.Call) and depth < 4:
        return helper_pairs(node, tree, depth + 1)
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:
                pairs.update(string_pairs(value, tree, depth + 1))
                continue
            key, value = constant_text(key), constant_text(value)
            if key is not None and value is not None:
                pairs[key] = value
    return pairs


def dotted_name(node):
    """``'a.b.c'`` of a ``Name`` or a chain of ``Attribute`` on a ``Name``; None for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return '.'.join(reversed(parts))


def module_package(root, dotted):
    """The package that holds module ``dotted`` (the module itself when it is a package ``__init__.py``), as
    :func:`module_imports` needs it for relative imports; the same file choice as :func:`module_tree`."""
    if (root / (dotted.replace('.', '/') + '.py')).is_file():
        return dotted.rpartition('.')[0]
    return dotted


def imported_assignment(dotted, resolve):
    """``(value node, resolve, tree)`` of the top-level assignment that ``<imported module>[.<sub>...].<NAME>``
    (or a name imported with ``from <module> import <NAME>``) names: the value, then the resolver and the syntax
    tree of the module that holds it. None when ``resolve`` is None or the module or the assignment cannot be
    read from the source.

    ``resolve`` is ``(root, imports, package, cache)``: the repository root, the :func:`module_imports` of the
    module being read, its package and the :func:`module_tree` cache.
    """
    if resolve is None or dotted is None:
        return None
    root, imports, _, cache = resolve
    first, _, rest = dotted.partition('.')
    target = imports.get(first)
    if target is None:
        return None
    full = f'{target}.{rest}' if rest else target
    module, _, attribute = full.rpartition('.')
    if not module or not attribute:
        return None
    tree = module_tree(root, module, cache)
    if tree is None:
        return None
    value = top_assignment(tree, attribute)
    if value is None:
        return None
    package = module_package(root, module)
    return value, (root, module_imports(tree, package), package, cache), tree


def string_tuple(node, tree, depth=0, resolve=None):
    """The strings of a tuple or list display, following ``*name``, ``name`` and ``a + b`` to module-level
    tuples of ``tree``; None when any part is not such a literal.

    With ``resolve`` (``(root, imports, package, cache)``, see :func:`imported_assignment`), a
    ``<module>.<NAME>`` whose ``<module>`` is imported at the top of ``tree``, and a ``NAME`` imported with
    ``from <module> import NAME``, are followed to the top-level assignment in that module's source, and on
    from there with that module's imports. At most ``MAX_DEPTH`` nested steps are followed.
    """
    if depth > MAX_DEPTH or node is None:
        return None
    if isinstance(node, ast.Name):
        local = top_assignment(tree, node.id)
        if local is not None:
            return string_tuple(local, tree, depth + 1, resolve)
    if isinstance(node, (ast.Name, ast.Attribute)):            # a name imported from, or an attribute of, a module
        found = imported_assignment(dotted_name(node), resolve)
        if found is None:
            return None
        value, inner, other = found
        return string_tuple(value, other, depth + 1, inner)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = string_tuple(node.left, tree, depth + 1, resolve)
        right = string_tuple(node.right, tree, depth + 1, resolve)
        return None if left is None or right is None else left + right
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None
    names = []
    for item in node.elts:
        if isinstance(item, ast.Starred):
            part = string_tuple(item.value, tree, depth + 1, resolve)
        else:
            text = constant_text(item)
            part = None if text is None else (text,)
        if part is None:
            return None
        names.extend(part)
    return tuple(names)


def table_entries(tree, name):
    """``{key: value node}`` of a top-level ``name = {...}`` or ``name = MappingProxyType({...})`` table whose
    keys are string literals (other keys, and ``**`` entries, are skipped); empty when there is no such table."""
    node = top_assignment(tree, name) if tree is not None else None
    if isinstance(node, ast.Call) and len(node.args) == 1:
        node = node.args[0]
    entries = {}
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=True):
            key = constant_text(key) if key is not None else None
            if key is not None:
                entries[key] = value
    return entries


def name_table(tree, name, resolve=None):
    """``{key: tuple of names or None}`` of a top-level ``name = {...}`` or ``MappingProxyType({...})`` table.

    A value is read with ``ast.literal_eval`` and, when that fails, with :func:`string_tuple` (given
    ``resolve``, names of imported modules are followed into their source). A value that is neither a literal
    tuple of strings nor such an expression maps to None.
    """
    table = {}
    for key, value in table_entries(tree, name).items():
        try:
            names = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError):
            names = string_tuple(value, tree, 0, resolve)
        table[key] = tuple(names) if isinstance(names, (tuple, list)) and all(
            isinstance(item, str) for item in names) else None
    return table


def string_table(tree, name):
    """``{key: string}`` of a top-level ``name = {...}`` table whose values are string literals; other values are
    left out."""
    table = {}
    for key, value in table_entries(tree, name).items():
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            table[key] = value.value
    return table


def variant_inputs(tree, name, resolve=None):
    """``{advance: required inputs or None}`` of a top-level ``name`` table whose values are tuple displays: the
    third element of each (``(step, modes, required, optional)``, as ``pbd.solver.Options._variant`` unpacks
    it), read with :func:`string_tuple`. An entry with fewer than three elements is left out; one whose third
    element is not a tuple of strings maps to None."""
    inputs = {}
    for key, value in table_entries(tree, name).items():
        if isinstance(value, ast.Tuple) and len(value.elts) >= 3 \
                and not any(isinstance(item, ast.Starred) for item in value.elts[:3]):
            inputs[key] = string_tuple(value.elts[2], tree, 0, resolve)
    return inputs


def coupling_links(tree):
    """``{name: (pairs, stepped)}`` for the terms (``_TERMS``) and step variants (``_VARIANTS``) of the coupling
    solver: the first element of each row is its link, one pair or a tuple of pairs. A term's link is stepped when
    every pair is a key of ``_DECLARE`` and none is in ``_EITHER`` (the rule of ``coupling.solver._joined_only``);
    a variant always runs on a link with a coupling step. Rows whose link is not a literal are left out."""
    declared = top_assignment(tree, '_DECLARE') if tree is not None else None
    keys = set()
    if isinstance(declared, ast.Dict):
        for key in declared.keys:
            try:
                keys.add(ast.literal_eval(key))
            except (ValueError, TypeError, SyntaxError):
                pass
    either = top_assignment(tree, '_EITHER') if tree is not None else None
    joined = set()
    if isinstance(either, ast.Tuple):
        for item in either.elts:
            if isinstance(item, ast.Call) and len(item.args) == 1:
                try:
                    joined.add(frozenset(ast.literal_eval(item.args[0])))
                except (ValueError, TypeError, SyntaxError):
                    pass
    links = {}
    for table, variant in (('_TERMS', False), ('_VARIANTS', True)):
        for name, value in table_entries(tree, table).items():
            if not isinstance(value, ast.Tuple) or not value.elts:
                continue
            try:
                link = ast.literal_eval(value.elts[0])
            except (ValueError, TypeError, SyntaxError):
                continue
            pairs = tuple(link) if link and isinstance(link[0], tuple) else (tuple(link),)
            stepped = variant or all(pair in keys and frozenset(pair) not in joined for pair in pairs)
            links[name] = (pairs, stepped)
    return links


def link_text(pairs, stepped):
    """The ``ns.coupling.Link`` arguments of a coupling row: ``, ...`` stands for the arrays of a stepped link."""
    tail = ', ...' if stepped else ''
    return ', '.join('ns.coupling.Link(' + ', '.join(f'"{topic}"' for topic in pair) + tail + ')' for pair in pairs)


def attached_text(pairs):
    """`` with `ns.<a>.Options(...)` and `ns.<b>.Options(...)` attached`` for a joined coupling link."""
    topics = list(dict.fromkeys(topic for pair in pairs for topic in pair))
    named = [f'`ns.{topic}.Options(...)`' for topic in topics]
    listed = named[0] if len(named) == 1 else ', '.join(named[:-1]) + ' and ' + named[-1]
    return f' with {listed} attached'


def module_imports(tree, package):
    """``{local name: dotted target}`` of the top-level imports of a module of package ``package``."""
    names = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    names[alias.name.partition('.')[0]] = alias.name.partition('.')[0]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.')
                parts = parts[:len(parts) - (node.level - 1)]
                base = '.'.join(parts + ([node.module] if node.module else []))
            for alias in node.names:
                names[alias.asname or alias.name] = f'{base}.{alias.name}'
    return names


def module_tree(root, dotted, cache):
    """The syntax tree of module ``dotted`` (a ``.py`` file or a package ``__init__.py``), or None."""
    if dotted not in cache:
        tree = None
        for relative in (dotted.replace('.', '/') + '.py', dotted.replace('.', '/') + '/__init__.py'):
            if (root / relative).is_file():
                try:
                    tree = ast.parse(read_text(root / relative), filename=relative)
                except (OSError, SyntaxError, ValueError):
                    tree = None
                break
        cache[dotted] = tree
    return cache[dotted]


def function_parameters(tree, name):
    """``(parameters, forwards)`` of a top-level ``def name``, or None when there is none.

    ``parameters`` maps each name to True when it must be given (positional-or-keyword or keyword-only with no
    default); ``forwards`` is True when the function takes ``**keywords``.
    """
    if tree is None:
        return None
    found = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            found = node
    if found is None:
        return None
    arguments = found.args
    parameters = {argument.arg: False for argument in arguments.posonlyargs}
    ordered = arguments.args
    first_default = len(arguments.posonlyargs) + len(ordered) - len(arguments.defaults)
    for index, argument in enumerate(ordered):
        parameters[argument.arg] = len(arguments.posonlyargs) + index < first_default
    for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
        parameters[argument.arg] = default is None
    return parameters, arguments.kwarg is not None


def entry_parameters(root, entry, imports, package, cache):
    """``(parameters, forwards)`` of a row's ``entry=`` node as :func:`function_parameters` gives them.

    ``None`` entry: no parameters, constants forwarded. ``<module>.<function>`` and an imported or local
    ``<function>`` are read from their source. ``term_state.at_step_start(...)`` returns a function of ``sim``
    that forwards everything else. Anything else cannot be read: the result is None.
    """
    if entry is None or (isinstance(entry, ast.Constant) and entry.value is None):
        return {}, True
    if isinstance(entry, ast.Call):
        function = entry.func
        if isinstance(function, ast.Attribute) and function.attr == 'at_step_start':
            return {'sim': True}, True
        return None
    if isinstance(entry, ast.Attribute) and isinstance(entry.value, ast.Name):
        target = imports.get(entry.value.id)
        return function_parameters(module_tree(root, target, cache), entry.attr) if target else None
    if isinstance(entry, ast.Name):
        target = imports.get(entry.id)
        if target is None:
            return function_parameters(module_tree(root, package + '.solver', cache), entry.id)
        module, _, function = target.rpartition('.')
        return function_parameters(module_tree(root, module, cache), function)
    return None


def reference_parameters(root, operator, cache):
    """``(parameters, forwards)`` of the operator's default NumPy reference, or None when it cannot be read."""
    function = operator.default_reference if operator is not None else None
    if function is None or not operator.module:
        return None
    module = operator.module + ('.reference' if operator.shape == 'package' else '')
    return function_parameters(module_tree(root, module, cache), function)


def required_constants(root, row, operator, imports, package, cache):
    """The constants of a term row that have no default where they arrive, as ``runtime.attach._required``
    decides at attach; None when a signature it needs cannot be read from the source."""
    if row.constants is None:
        return None
    if not row.constants:
        return ()
    targets = {source[len('const.'):]: parameter for parameter, source in row.reads.items()
               if source.startswith('const.')}
    entry = entry_parameters(root, row.entry, imports, package, cache)
    if entry is None:
        return None
    parameters, forwards = entry
    reference = None
    if forwards:
        reference = reference_parameters(root, operator, cache)
    required = []
    for constant in row.constants:
        parameter = targets.get(constant, constant)
        if parameter in parameters:
            if parameters[parameter]:
                required.append(constant)
            continue
        if forwards:
            if reference is None:
                return None
            if reference[0].get(parameter):
                required.append(constant)
    return tuple(required)


def call_arguments(root, row, operator, imports, package, cache):
    """The keywords a query or tool row cannot run without, as ``runtime.attach.call`` passes them; None when the
    signature it needs cannot be read from the source.

    A parameter of the entry that the row's ``reads`` fill from the simulation is not named; one read as
    ``const.<c>`` with no default is given as ``c``; any other parameter with no default is given under its own
    name. A row without an entry calls the operator's default reference, read by the same rule.
    """
    if row.entry is None or (isinstance(row.entry, ast.Constant) and row.entry.value is None):
        found = reference_parameters(root, operator, cache)
    else:
        found = entry_parameters(root, row.entry, imports, package, cache)
    if found is None:
        return None
    names = []
    for parameter, needed in found[0].items():
        source = row.reads.get(parameter)
        if source is not None:
            if needed and source.startswith('const.'):
                names.append(source[len('const.'):])
            continue
        if needed:
            names.append(parameter)
    return tuple(dict.fromkeys(names))


def option_constants(row, tree, resolve):
    """The constants of ``ns.ops.Use(<value>, ...)`` for a ``step`` row whose option takes one, else None.

    A topic whose step options select glue modules by name lists them in a top-level ``_OPTION_GLUE`` table
    (``{option: table}``, each table ``{name: glue module}``, as ``fem.solver._OPTION_GLUE``). When the row's
    value names an entry of its option's table and the glue declares a nonempty ``CONSTANTS`` (plus the
    constants its ``INITIAL`` names and the optional ones its ``EXAMPLE`` names), the option is selected with
    ``ns.ops.Use(<value>, **constants)`` and a bare name is refused. A sequence option whose value is one name
    is read the same way.
    """
    if row.option is None or row.value is None:
        return None
    try:
        value = ast.literal_eval(row.value)
    except (ValueError, TypeError, SyntaxError):
        return None
    if isinstance(value, tuple) and len(value) == 1:
        value, = value
    if not isinstance(value, str):
        return None
    table = table_entries(tree, '_OPTION_GLUE').get(row.option)
    if not isinstance(table, ast.Name):
        return None
    glue = dotted_name(table_entries(tree, table.id).get(value))
    if glue is None:
        return None
    found = imported_assignment(f'{glue}.CONSTANTS', resolve)
    constants = string_tuple(found[0], found[2], 0, found[1]) if found is not None else None
    if not constants:
        return None
    initial = imported_assignment(f'{glue}.INITIAL', resolve)
    if initial is not None and isinstance(initial[0], ast.Dict):
        extra = (constant_text(node) for node in initial[0].values)
        constants = tuple(dict.fromkeys((*constants, *(name for name in extra if name is not None))))
    example = imported_assignment(f'{glue}.EXAMPLE', resolve)
    names = string_tuple(example[0], example[2], 0, example[1]) if example is not None else None
    if names:
        constants = tuple(dict.fromkeys((*constants, *names)))
    return tuple(constants)


def term_examples(root, operators, tables):
    """Fill the parts of every row's catalogue example, so the example is a call that attaches.

    Term rows: ``uses``, ``fields``, ``variant``, ``switch`` and ``carried``. A constant with no default is named (every
    constant of the row when that cannot be read statically), and the ``Options`` fields, the option setting
    (``TERM_VARIANT``) and carried fields the term needs are given. ``step`` rows: ``fields`` (``TERM_STATE``),
    ``carried`` and ``inputs`` of the advance the row selects (``row.advance``, else the
    row's own name, for ``_CARRIED``), because ``Options(advance=...)`` needs the advance's carried fields and
    the ``advance_inputs`` its ``_VARIANTS`` row requires. Query and tool rows: ``arguments``
    (:func:`call_arguments`), plus the topic's ``CALL_ARGUMENTS`` (keywords whose default is None but which the
    call needs) and the first keyword of its ``TOOL_CALL`` row (keywords of which exactly one is given). Coupling
    term and variant rows: ``links`` and ``stepped`` (:func:`coupling_links`). Query and tool rows also get
    ``state`` (the topic's ``CALL_STATE``: each field is shown ``=True`` when its ``Options`` default is False,
    else ``=...``) and ``device`` (the topic's ``CALL_DEVICE``). Table values are followed into imported modules.
    """
    cache = {}
    for topic, (_, rows, tree) in tables.items():
        package = f'{PACKAGE}.{topic}'
        imports = module_imports(tree, package)
        resolve = (root, imports, package, cache)
        fields = name_table(tree, 'TERM_STATE', resolve)
        variants = name_table(tree, 'TERM_VARIANT', resolve)
        switches = name_table(tree, 'TERM_SWITCH', resolve)
        carried = name_table(tree, '_CARRIED', resolve)
        inputs = variant_inputs(tree, '_VARIANTS', resolve)
        extra = name_table(tree, 'CALL_ARGUMENTS', resolve)
        choices = name_table(tree, 'TOOL_CALL', resolve)
        states = name_table(tree, 'CALL_STATE', resolve)
        devices = string_table(tree, 'CALL_DEVICE')
        options = class_node(tree, 'Options') if tree is not None else None
        defaults = dataclass_defaults(options) if options is not None else {}
        links = coupling_links(tree) if topic == 'coupling' else {}
        for name, row in rows.items():
            if name in links and (row.mode != 'step' or row.option == 'variant'):
                row.links, row.stepped = links[name]
            if row.mode == 'step':
                row.selected = option_constants(row, tree, resolve)
                selected = row.advance or name
                row.carried = carried[selected] if selected in carried else ()   # None: fields not readable
                if row.advance is not None and row.advance in inputs:
                    row.inputs = inputs[row.advance]                           # None: inputs not readable
                row.fields = fields.get(name) or ()
                continue
            if row.mode in ('query', 'tool'):
                row.arguments = call_arguments(root, row, operators.get(name), imports, package, cache)
                if row.arguments is not None:
                    # CALL_ARGUMENTS: keywords with a None default that the call still needs; TOOL_CALL: keywords
                    # of which exactly one is given (the first is shown).
                    named = (*(extra.get(name) or ()), *(choices.get(name) or ())[:1])
                    row.arguments = tuple(dict.fromkeys((*row.arguments, *named)))
                row.state = tuple((field, 'True' if defaults.get(field, None) is False else '...')
                                  for field in states.get(name) or ())
                row.device = devices.get(name)
            required = required_constants(root, row, operators.get(name), imports, package, cache)
            uses = required if required is not None else (row.constants or ())
            row.uses = tuple(constant for constant in uses if not (row.mode == 'reset' and constant == 'env_ids'))
            row.fields = fields.get(name) or ()
            variant = variants.get(name)
            row.variant = variant if variant is not None and len(variant) == 2 else ()
            switch = switches.get(name)
            row.switch = switch if switch is not None and len(switch) == 2 else ()
            row.carried = carried[name] if name in carried else ()   # None: fields not readable


def source_or_repr(value):
    """A string that holds a Python call (``"Plan(mode='batch')"``) as that source; any other value as its repr."""
    if isinstance(value, str):
        try:
            body = ast.parse(value, mode='eval').body
        except SyntaxError:
            body = None
        if isinstance(body, (ast.Call, ast.BoolOp)):
            return value
    return repr(value)


def read_tables(root, vocabulary, findings):
    """``{topic: (path, {operator: Row}, tree)}`` for every ``neuron_sim/<dir>/solver.py`` with an ``OPERATORS``
    table."""
    tables = {}
    package = root / PACKAGE
    for folder in sorted(os.listdir(package)) if package.is_dir() else ():
        relative = f'{PACKAGE}/{folder}/solver.py'
        if folder.startswith(('.', '_')) or not (root / relative).is_file():
            continue
        tree = parse_file(root, relative, findings)
        node = top_assignment(tree, 'OPERATORS') if tree is not None else None
        if not isinstance(node, ast.Dict) or not node.values or not any(is_stage(v) for v in node.values):
            continue
        rows = {}
        for key, value in zip(node.keys, node.values, strict=True):
            line = value.lineno
            name = constant_text(key) if key is not None else None
            if name is None or not is_stage(value):
                findings.add(relative, line, 'every OPERATORS entry is "<name>": Stage(...)')
                continue
            arguments = stage_arguments(value, vocabulary.stage_fields)
            mode = constant_text(arguments['mode']) if 'mode' in arguments else None
            if mode not in vocabulary.modes:
                findings.add(relative, line, f'{name}: unknown Stage mode {mode!r}')
                continue
            option = constant_text(arguments['option']) if 'option' in arguments else None
            value_text = None
            if 'value' in arguments:
                try:
                    value_text = source_or_repr(ast.literal_eval(arguments['value']))
                except (ValueError, TypeError, SyntaxError):
                    value_text = ast.unparse(arguments['value'])
            reason = constant_text(arguments['reason']) if 'reason' in arguments else ''
            constants = string_tuple(arguments['constants'], tree) if 'constants' in arguments else ()
            advance = constant_text(arguments['value']) if option == ADVANCE and 'value' in arguments else None
            if name in rows:
                findings.add(relative, line, f'{name} has two rows')
            rows[name] = Row(mode, option, value_text, reason or '', line, constants,
                             string_pairs(arguments.get('reads'), tree), arguments.get('entry'), advance)
        tables[folder] = (relative, rows, tree)
    return tables


# ----------------------------------------------------------------------------------------------- catalogue


class Catalogue:
    """Everything generated: pages by repository path, block contents by name, nav regions by name."""

    def __init__(self):
        self.pages = {}
        self.blocks = {}
        self.regions = {}


def carried_parts(carried):
    """The ``carried=`` argument of an example as a list of zero or one part: ``carried={...}`` when the fields
    cannot be read (None), nothing when there are none."""
    if carried is None:
        return ['carried={...}']
    if carried:
        return ['carried={' + ', '.join(f'"{field}": ...' for field in carried) + '}']
    return []


def rigid_call(value):
    """The ``ns.rigid.Options`` call that switches on a constraint row with ``option='maximal'`` and this value
    (the text of ``constraint.solver._rigid_call``); a bare ``Joint(kind)`` also shows its required fields."""
    if value.startswith('Sweep('):
        joints = 'ns.constraint.' + value.replace('Sweep(', 'Sweep(joints, ', 1)
    else:
        if value.startswith('Joint('):
            value = value.replace("')", "', ...)", 1)
        joints = f'(ns.constraint.{value},)'
    return f'ns.rigid.Options(maximal=ns.rigid.MaximalBodies(..., joints={joints}))'


def by_name(operator):
    """The call that reaches an operator by name, chosen by its invocation pattern; ``runtime.attach._by_name``
    refuses a standalone row by the same rule.

    Host units: ``ns.ops.locate(name, "host")`` with the functions it holds (else ``"static"`` with its tables).
    ``ports`` units: ``ns.ops.build`` then ``ns.ops.launch``, with ``ns.ops.run`` on cpu when the unit has a
    default reference. ``resident`` units: ``ns.ops.run(name, model, data, ..., device="trainium")``. Emitters
    without a default reference: ``ns.ops.locate(name, "kernel")``. ``entry`` and ``prepared`` units without a
    default reference: ``ns.ops.run(name, ..., device="simulator")``. Any other unit: ``ns.ops.run``.
    """
    name = operator.name
    kind = operator.invocation
    if kind == 'host':
        if operator.host:
            return (f'by name: `ns.ops.locate("{name}", "host")` holds '
                    + ', '.join(f'`{function}`' for function in operator.host))
        if operator.static:
            return (f'by name: `ns.ops.locate("{name}", "static")` holds '
                    + ', '.join(f'`{table}`' for table in operator.static))
        return f'by name: `ns.ops.locate("{name}", ...)`'
    launch = f'`kernel = ns.ops.build("{name}", ...)`, then `ns.ops.launch(kernel, device=..., **ports)`'
    if kind == 'ports':
        if operator.default_reference is not None:
            return f'by name: `ns.ops.run("{name}", ...)` on cpu; on a device {launch}'
        return f'by name: {launch}'
    if kind == 'resident':
        return f'by name: `ns.ops.run("{name}", model, data, ..., device="trainium")`'
    if kind == 'emitter' and operator.default_reference is None:
        return f'by name: `ns.ops.locate("{name}", "kernel")`; it emits inside a kernel and has no call of its own'
    if kind in ('entry', 'prepared') and operator.default_reference is None:
        return f'by name: `ns.ops.run("{name}", ..., device="simulator")`'
    return f'by name: `ns.ops.run("{name}", ...)`'


def call_text(verb, name, arguments, uses=()):
    """``sim.<verb>("<name>"[, <keyword>=..., ...])``: the entry's required ``arguments`` (:func:`call_arguments`),
    then the row's required constants ``uses`` not already among them, each once; a trailing ``, ...`` when the
    arguments cannot be read."""
    keywords = tuple(dict.fromkeys((*(arguments or ()), *uses)))
    rest = ', ...' if arguments is None else ''
    return f'`sim.{verb}("{name}"' + ''.join(f', {keyword}=...' for keyword in keywords) + rest + ')`'


def reach_text(operator, tables, vocabulary):
    """How a public operator is reached, as one line of Markdown for the topic page.

    A ``step`` row with a value: ``in the step: `Options(<option>=<value>[, <field>=...][, advance_inputs={"a":
    ..., ...}][, carried={"f": ..., ...}])```; a sequence option of one name with constants gives
    ``<option>=(ns.ops.Use(...),)`` and a coupling link row ``ns.coupling.Link("a", "b", ...)``. A term row:
    ``term, <when>: `Options([<option>="<value>", ][<field>=..., ]terms=[...][, carried={...}])```. Queries,
    tools and standalone rows name the call that reaches them (:func:`call_text`, :func:`by_name`). A coupling term
    or variant row starts its ``Options`` with the ``ns.coupling.Link`` it runs on, and a joined link names the
    topic options attached with it. A constraint row with ``option='maximal'`` gives the ``ns.rigid.Options`` call
    that selects it (:func:`rigid_call`), which runs on device "cpu" only, plus the by-name kernel call when the
    unit has a kernel; a host unit of a topic without a table its by-name call; a term
    that an ``Options`` field appends (``TERM_SWITCH``) that field, and a step row's ``reason`` follows its text.
    """
    text = reach_body(operator, tables, vocabulary)
    if operator.standalone:
        return f'{STANDALONE}; {text}'
    if not operator.wired and operator.topic not in tables:
        return f'{NOT_REACHED}; {text}'
    return text


def reach_body(operator, tables, vocabulary):
    """The reach text of :func:`reach_text` without the words of a standalone or unreached operator."""
    table = tables.get(operator.topic)
    if table is None:
        if operator.wired and not (operator.invocation == 'host' and operator.host):
            return WIRED
        return by_name(operator)
    row = table[1].get(operator.name)
    if row is None:
        return NO_ROW
    if row.mode == 'step':
        text = step_text(operator, row)
        reason = ' '.join(row.reason.split())
        return f'{text}; {reason}.' if reason else text
    if row.mode in vocabulary.terms:
        if row.switch:
            return f'term, {TERM_WHEN[row.mode]}: `Options({row.switch[0]}={row.switch[1]})`'
        if row.uses:
            term = f'ns.ops.Use("{operator.name}", ' + ', '.join(f'{constant}=...' for constant in row.uses) + ')'
        else:
            term = f'"{operator.name}"'
        setting = [f'{row.variant[0]}="{row.variant[1]}"'] if row.variant else []
        link = [link_text(row.links, row.stepped)] if row.links else []
        parts = link + setting + field_parts(row.fields) + [f'terms=[{term}]'] + carried_parts(row.carried)
        attached = attached_text(row.links) if row.links and not row.stepped else ''
        return f'term, {TERM_WHEN[row.mode]}: `Options({", ".join(parts)})`{attached}'
    if row.mode in ('query', 'tool'):
        text = call_text(row.mode, operator.name, row.arguments, row.uses)
        if row.device:
            text = f'{text} on device "{row.device}"'
        if row.state:
            attached = ', '.join(f'{field}={value}' for field, value in row.state)
            text = f'`ns.{operator.topic}.Options({attached})` attached, then {text}'
        return text
    reason = ' '.join(row.reason.split())
    return by_name(operator) + '.' + (f' {reason}' if reason else '')


def field_parts(fields):
    """``<field>=...`` for each ``Options`` field a row needs. An entry that holds ``=`` (``"method='pgs'"``, a
    field with the one value that works) is printed as it is. A dotted path ``head.rest`` names a field of the
    dataclass that ``head`` holds and is printed ``head=Head(..., rest=...)``; the paths of one head share one
    call, at the place of the first."""
    parts, nested = [], {}
    for path in fields:
        if '=' in path:
            parts.append(path)
            continue
        head, _, rest = path.partition('.')
        if not rest:
            parts.append(f'{path}=...')
            continue
        if head not in nested:
            nested[head] = []
            parts.append(head)
        nested[head].append(rest)
    return [f'{part}={"".join(word.capitalize() for word in part.split("_"))}(..., '
            + ', '.join(f'{rest}=...' for rest in nested[part]) + ')' if part in nested else part for part in parts]


def step_text(operator, row):
    """The text of a ``step`` row, without its reason (see :func:`reach_text`)."""
    if row.option is None:
        return 'in the step'
    if row.value is None:
        others = [field for field in row.fields if field.partition('=')[0] != row.option]
        if others:
            return f'in the step: `Options({", ".join([f"{row.option}=...", *field_parts(others)])})`'
        return f'in the step when `Options({row.option}=...)` is set'
    if operator.topic == 'constraint' and row.option == MAXIMAL:
        text = f'in the step: `{rigid_call(row.value)}` (device "cpu" only)'
        if not operator.kernel:
            return text
        if operator.invocation == 'entry':
            return f'{text}; kernel by name: `ns.ops.run("{operator.name}", ..., device="simulator")`'
        return f'{text}; kernel {by_name(operator)}'
    try:
        value = ast.literal_eval(row.value)
    except (ValueError, TypeError, SyntaxError):
        value = None
    if operator.topic == 'coupling' and row.option == LINKS and isinstance(value, tuple):
        parts = ['ns.coupling.Link(' + ', '.join(f'"{topic}"' for topic in value) + ', ...)']
    elif row.links and row.selected:
        constants = ', '.join(f'{constant}=...' for constant in row.selected)
        parts = [link_text(row.links, True), f'{row.option}=ns.ops.Use("{value}", {constants})']
    elif row.links:
        parts = [link_text(row.links, True), f'{row.option}={row.value}']
    elif row.selected:
        constants = ', '.join(f'{constant}=...' for constant in row.selected)
        if isinstance(value, tuple):
            parts = [f'{row.option}=(ns.ops.Use("{value[0]}", {constants}),)']
        else:
            parts = [f'{row.option}=ns.ops.Use("{value}", {constants})']
    else:
        parts = [f'{row.option}={row.value}']
    parts.extend(field_parts(row.fields))
    if row.inputs is None:
        parts.append(f'{ADVANCE_INPUTS}={{...}}')
    elif row.inputs:
        parts.append(f'{ADVANCE_INPUTS}={{' + ', '.join(f'"{name}": ...' for name in row.inputs) + '}')
    parts.extend(carried_parts(row.carried))
    return f'in the step: `Options({", ".join(parts)})`'


def column_of(mode, vocabulary):
    return TERMS_COLUMN if mode in vocabulary.terms else REACH_COLUMNS[mode]


def reach_columns(vocabulary):
    columns = []
    for mode in vocabulary.modes:
        column = column_of(mode, vocabulary) if mode in REACH_COLUMNS or mode in vocabulary.terms else None
        if column is not None and column not in columns:
            columns.append(column)
    return columns


def status_word(op, vocabulary):
    """The status of one operator in words (the rule of ``Operator.verified``): a ``"reference"`` unit whose
    invocation is ``"host"`` reads ``_HOST_CODE``, a ``"reference"`` unit with a kernel and no reference
    ``_KERNEL_ONLY``, any other unit the words of its status."""
    if op.status == 'reference' and op.invocation == 'host' and vocabulary.host_code:
        return vocabulary.host_code
    if op.status == 'reference' and op.kernel and not op.reference and vocabulary.kernel_only:
        return vocabulary.kernel_only
    return vocabulary.verified.get(op.status, op.status)


def status_words(vocabulary):
    return [vocabulary.verified.get(status, status) for status in vocabulary.statuses]


def build_blocks(operators, tables, vocabulary):
    public = [op for op in operators.values() if not op.internal]
    internal = [op for op in operators.values() if op.internal]
    topics = sorted({op.topic for op in operators.values()})
    by_status = [sum(op.status == status for op in public) for status in vocabulary.statuses]
    words = status_words(vocabulary)
    parts = ', '.join(f'{number(count)} {word}' for count, word in zip(by_status, words, strict=True))
    total = [f'The engine has {number(len(operators))} operators: {number(len(public))} public ({parts}) and '
             f'{counted(len(internal), "building block")}.']
    rows = []
    for topic in topics:
        mine = [op for op in public if op.topic == topic]
        rows.append([topic, number(len(mine))]
                    + [number(sum(op.status == status for op in mine)) for status in vocabulary.statuses]
                    + [number(sum(op.internal and op.topic == topic for op in operators.values()))])
    rows.append(['**Total**', f'**{number(len(public))}**'] + [f'**{number(count)}**' for count in by_status]
                + [f'**{number(len(internal))}**'])
    status = table(['Topic', 'Public'] + [capitalised(word) for word in words] + ['Building blocks'], rows)
    columns = reach_columns(vocabulary)
    rows, totals = [], [0] * len(columns)
    for topic in sorted(tables):
        counts = [0] * len(columns)
        for op in public:
            if op.topic == topic and op.name in tables[topic][1]:
                counts[columns.index(column_of(tables[topic][1][op.name].mode, vocabulary))] += 1
        totals = [a + b for a, b in zip(totals, counts, strict=True)]
        rows.append([topic] + [number(count) for count in counts])
    rows.append(['**Total**'] + [f'**{number(count)}**' for count in totals])
    reach = table(['Topic'] + columns, rows)
    return {'total': total, 'status': status, 'reach': reach}


def operator_pages(operators, tables, vocabulary, blocks):
    pages = {}
    source = f'{MANIFEST} or a topic solver.py'
    topics = sorted({op.topic for op in operators.values()})
    words = vocabulary.verified
    lines = [HEADER.format(source=source), '', '# Operator catalogue', '',
             'Every feature of the engine is an operator: a kernel, its NumPy reference and the code that binds them '
             'to a model, registered by name. `ns.ops.list()` lists the public operators (`ns.ops.list("mpm")` those '
             'of one topic), `ns.ops.find(text)` searches names and summaries, `ns.ops.get(name).status` gives the '
             'status of one and `ns.ops.run(name, ..., device=...)` calls it.', '',
             '## Status', '']
    lines += table(['Status', 'In words', 'Meaning'],
                   [[f'`{status}`', cell(words.get(status, '')), cell(capitalised(vocabulary.meaning.get(status, '')))]
                    for status in vocabulary.statuses])
    lines += ['', 'A status is copied from a fixed table in the operator\'s declaration; nothing at run time '
              'changes it.']
    if vocabulary.host_code:
        lines += ['', f'An operator with status `reference` that is host code with no kernel (reached with '
                  f'`ns.ops.locate`) reads "{vocabulary.host_code}" on the topic pages; it is counted under '
                  '`reference`.']
    if vocabulary.kernel_only:
        lines += ['', f'An operator with status `reference` that has a kernel but no NumPy reference reads '
                  f'"{vocabulary.kernel_only}" on the topic pages; it is counted under `reference`.']
    lines += ['', '## Counts', '']
    lines += blocks['status'] + [''] + blocks['total']
    lines += ['', '## How operators are reached', '',
              'A topic with an option table (`OPERATORS` in `neuron_sim/<topic>/solver.py`) says for each public '
              'operator how it runs once the topic is attached to a Sim. The public operators of each table, by how '
              'they are reached:', '']
    lines += blocks['reach']
    lines += ['', 'The kinds of row:', '']
    for mode in vocabulary.modes:
        lines.append(f'- `{mode}`: {cell(vocabulary.mode_meaning.get(mode, ""))}')
    lines += ['', f'The operators of a topic without a table are {WIRED} when the engine reaches them, and are '
              'otherwise called by name with `ns.ops.run`.']
    standalone = sum(op.standalone and not op.internal for op in operators.values())
    unreached = sum(not op.wired and not op.standalone and not op.internal for op in operators.values())
    lines += ['', f'{counted(standalone, "public operator")} declare `standalone=True` in their declaration: a '
              'utility called by name or by importing its module that no Sim path reaches by design (a host table, '
              'a reader, a leaf of a resident program no step builds, a layer on top of an entry class). Their row '
              f'reads "{STANDALONE}". The Sim does not reach {counted(unreached, "other public operator")} '
              '(`ns.ops.get(name).wired` is False).', '', '## Topics', '']
    for topic in topics:
        public = sum(op.topic == topic and not op.internal for op in operators.values())
        internal = sum(op.topic == topic and op.internal for op in operators.values())
        lines.append(f'- [{topic}]({topic}.md): {number(public)} public, {counted(internal, "building block")}')
    pages[f'{OPERATORS_DIR}/index.md'] = '\n'.join(lines) + '\n'
    for topic in topics:
        mine = [op for op in operators.values() if op.topic == topic]
        public = [op for op in mine if not op.internal]
        internal = [op for op in mine if op.internal]
        where = f'`neuron_sim/{topic}/solver.py`' if topic in tables else 'no option table'
        lines = [HEADER.format(source=source), '', f'# {topic} operators', '',
                 f'The operators whose units live under `neuron_sim/{topic}/` ({where}): {number(len(public))} '
                 f'public and {counted(len(internal), "building block")}. Status words and counts: '
                 '[operator catalogue](index.md).', '']
        if public:
            lines += ['## Public operators', '']
            lines += table(['Operator', 'Summary', 'Status', 'How it is reached'],
                           [[f'`{op.name}`', cell(op.summary), cell(status_word(op, vocabulary)),
                             cell(reach_text(op, tables, vocabulary))] for op in public])
            lines.append('')
        if internal:
            lines += ['## Building blocks', '',
                      'Building blocks are found and called by name like any operator; '
                      '`ns.ops.list(internal=True)` lists them.', '']
            lines += table(['Operator', 'Summary', 'Status'],
                           [[f'`{op.name}`', cell(op.summary), cell(status_word(op, vocabulary))]
                            for op in internal])
            lines.append('')
        pages[f'{OPERATORS_DIR}/{topic}.md'] = '\n'.join(lines).rstrip('\n') + '\n'
    return pages


def check_tables(operators, tables, findings):
    for topic, (path, rows, _) in sorted(tables.items()):
        for op in operators.values():
            if op.topic == topic and not op.internal and op.name not in rows:
                findings.add(path, 1, f'public operator {op.name} of {topic} has no OPERATORS row ({NO_ROW})')
        for name, row in sorted(rows.items()):
            op = operators.get(name)
            if op is None:
                findings.add(path, row.line, f'OPERATORS row {name} names no operator of the manifest')
            elif op.topic != topic or op.internal:
                findings.add(path, row.line, f'OPERATORS row {name} is not a public operator of {topic}')


# ----------------------------------------------------------------------------------------------- examples


def split_cells(line):
    """The cells of a Markdown table row; ``\\|`` does not split."""
    cells = re.split(r'(?<!\\)\|', line.strip())
    if cells and cells[0] == '':
        cells = cells[1:]
    if cells and cells[-1] == '':
        cells = cells[:-1]
    return cells


def example_links(line):
    """Turn relative Markdown links of a line of examples/README.md into code paths under examples/."""
    def replace(match):
        label, target = match.group(1), match.group(2)
        if match.group(0).startswith('!') or not is_relative(target):
            return match.group(0)
        path = os.path.normpath(os.path.join('examples', target.split('#')[0])).replace(os.sep, '/')
        if label == target or label == f'`{target}`':
            return f'`{path}`'
        return f'{label} (`{path}`)'

    pieces, last = [], 0
    for span in CODE_SPAN.finditer(line):
        pieces.append(LINK.sub(replace, line[last:span.start()]))
        pieces.append(span.group(0))
        last = span.end()
    pieces.append(LINK.sub(replace, line[last:]))
    return ''.join(pieces)


def examples_page(root, findings):
    try:
        text = read_text(root / EXAMPLES_README)
    except OSError as error:
        findings.add(EXAMPLES_README, 1, f'cannot read the file: {error.strerror or error}')
        return None
    sections, current = {}, None
    for line_number, line, code in markdown_lines(text):
        if not code and line.startswith('## '):
            current = line[3:].strip()
            sections[current] = []
        if current is not None:
            sections[current].append((line_number, line, code))
    run = ' '.join(line for _, line, _ in sections.get('How to run', []))
    for word in EXAMPLES_RUN_WORDS:
        if word not in run:
            findings.add(EXAMPLES_README, 1, f'"How to run" no longer names {word}: update EXAMPLES_INTRO in {SCRIPT}')
    lines = [HEADER.format(source=EXAMPLES_README), '', '# Examples', '', EXAMPLES_INTRO, '']
    for title in EXAMPLES_SECTIONS:
        if title not in sections:
            findings.add(EXAMPLES_README, 1, f'no "## {title}" section')
            continue
        width = None
        for line_number, line, code in sections[title]:
            if not code and line.lstrip().startswith('|'):
                cells = len(split_cells(line))
                if width is None:
                    width = cells
                elif cells != width:
                    findings.add(EXAMPLES_README, line_number, f'table row has {cells} cells; its header has {width}')
            else:
                width = None
            lines.append(line if code else example_links(line))
        while lines and not lines[-1].strip():
            lines.pop()
        lines.append('')
    lines.append(EXAMPLES_OUTRO)
    return '\n'.join(line.rstrip() for line in lines) + '\n'


# ----------------------------------------------------------------------------------------------- API reference


def file_stem(name, is_module):
    if is_module:
        return name
    stem = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1-\2', name)
    stem = re.sub(r'([a-z0-9])([A-Z])', r'\1-\2', stem)
    return stem.lower().replace('_', '-')


def directive(target, members=None):
    lines = [f'::: {target.path}']
    if target.kind == 'module' and members is not None:
        lines += ['    options:'] + [f'      {key}: {value}' for key, value in members]
    return lines


def alias_note(public, target):
    if target.kind != 'module' and target.name is not None and target.name.split('.')[-1] != public:
        return [f'`{public}` is another name for `{target.path}`.', '']
    return []


def module_page(resolver, public, module, findings):
    source = resolver.source(module)
    lines = [HEADER.format(source=f'{PACKAGE_INIT} or {source}'), '', f'# ns.{public}', '']
    try:
        names, _ = resolver.public_names(module)
    except Unresolved as error:
        findings.add(source, 1, str(error))
        return None
    if names is None:
        lines += directive(resolver.module_target(module))
        return '\n'.join(lines) + '\n'
    lines += directive(resolver.module_target(module), (('members', 'false'), ('show_root_heading', 'false')))
    lines.append('')
    targets = []
    for name in names:
        try:
            targets.append((name, resolver.resolve(module, name)))
        except Unresolved as error:
            findings.add(source, 1, f'{module}.{name} does not resolve: {error}')
    # A name that is another name for an object the module also lists under its own name gets one line; the
    # object is documented once, where its own name stands.
    own = {target.path: name for name, target in targets if target.name and target.name.split('.')[-1] == name}
    emitted = set()
    for name, target in targets:
        if target.path in own and own[target.path] != name:
            lines += [f'`{name}` is another name for `{own[target.path]}`.', '']
            continue
        if target.path in emitted:
            continue
        emitted.add(target.path)
        lines += alias_note(name, target)
        lines += directive(target, (('members', 'false'),)) + ['']
    return '\n'.join(lines).rstrip('\n') + '\n'


def api_pages(resolver, findings):
    """``(pages, nav lines)`` of the API reference."""
    tree = parse_file(resolver.root, PACKAGE_INIT, findings)
    if tree is None:
        return {}, []
    names = literal(tree, '__all__', PACKAGE_INIT, findings) or []
    lazy = literal(tree, '_LAZY', PACKAGE_INIT, findings) or {}
    pages, nav, rows, files = {}, [], [], {'index': 'the index page', 'settings': 'the settings page'}
    for name in names:
        if name == '__version__':
            continue
        entry = lazy.get(name)
        is_module = entry is not None and entry[1] is None
        stem = file_stem(name, is_module)
        if stem in files:
            findings.add(PACKAGE_INIT, 1, f'the API page of {name} would be api/{stem}.md, as for {files[stem]}')
            continue
        files[stem] = name
        try:
            target = resolver.resolve(PACKAGE, name)
        except Unresolved as error:
            findings.add(PACKAGE_INIT, 1, f'ns.{name} does not resolve: {error}')
            continue
        if target.kind == 'module':
            text = module_page(resolver, name, target.module, findings)
            if text is None:
                continue
        else:
            text = '\n'.join([HEADER.format(source=PACKAGE_INIT), '', f'# ns.{name}', '']
                             + alias_note(name, target) + directive(target)) + '\n'
        pages[f'{API_DIR}/{stem}.md'] = text
        nav.append(f'- ns.{name}: api/{stem}.md')
        rows.append([f'[ns.{name}]({stem}.md)', target.kind, cell(summary_line(target.doc))])
    settings, settings_rows = [], []
    for name, entry in lazy.items():
        if name in names or entry[1] is None:
            continue
        try:
            target = resolver.resolve(PACKAGE, name)
        except Unresolved as error:
            findings.add(PACKAGE_INIT, 1, f'ns.{name} does not resolve: {error}')
            continue
        settings += alias_note(name, target) + directive(target) + ['']
        settings_rows.append([f'[ns.{name}](settings.md#{target.path})', target.kind,
                              cell(summary_line(target.doc))])
    index = [HEADER.format(source=PACKAGE_INIT), '', '# Python API', '',
             '`import neuron_sim as ns`. Importing the package imports nothing else; each name is loaded on first '
             'use. The pages below are generated from the docstrings in the source. `ns.__version__` is the version '
             'of the package.', '', '## Names in ns', '']
    index += table(['Name', 'Kind', 'Summary'], rows)
    if settings_rows:
        index += ['', '## Also importable', '',
                  'These names are importable from `ns` but are not in `ns.__all__`. They are documented on '
                  '[one page](settings.md).', '']
        index += table(['Name', 'Kind', 'Summary'], settings_rows)
        pages[f'{API_DIR}/settings.md'] = '\n'.join(
            [HEADER.format(source=PACKAGE_INIT), '', '# Speed settings and other names', '',
             'Names importable from `ns` that are not in `ns.__all__`.', ''] + settings).rstrip('\n') + '\n'
        nav.append('- Speed settings and other names: api/settings.md')
    pages[f'{API_DIR}/index.md'] = '\n'.join(index) + '\n'
    return pages, nav


def build(root, findings):
    """Read every input and return the :class:`Catalogue`."""
    catalogue = Catalogue()
    vocabulary = read_vocabulary(root, findings)
    operators = read_manifest(root, vocabulary, findings)
    tables = read_tables(root, vocabulary, findings)
    term_examples(root, operators, tables)
    check_tables(operators, tables, findings)
    catalogue.blocks = build_blocks(operators, tables, vocabulary)
    catalogue.pages.update(operator_pages(operators, tables, vocabulary, catalogue.blocks))
    catalogue.regions['nav-operators'] = [f'- {topic}: operators/{topic}.md'
                                          for topic in sorted({op.topic for op in operators.values()})]
    resolver = Resolver(root)
    pages, nav = api_pages(resolver, findings)
    catalogue.pages.update(pages)
    catalogue.regions['nav-api'] = nav
    examples = examples_page(root, findings)
    if examples is not None:
        catalogue.pages[EXAMPLES_PAGE] = examples
    catalogue.resolver = resolver
    return catalogue


# ----------------------------------------------------------------------------------------------- marker regions


def fill_blocks(path, text, blocks, findings):
    """The text with every Markdown marker block filled; problems are findings (the text is then unchanged)."""
    lines = text.split('\n')
    out, open_block, seen, before = [], None, set(), len(findings)
    for line_number, line, code in markdown_lines(text):
        if code:
            if open_block is None:
                out.append(line)
            continue
        start, end = BLOCK_START.match(line.rstrip()), BLOCK_END.match(line.rstrip())
        if start:
            name = start.group(1)
            if open_block is not None:
                findings.add(path, line_number, f'catalogue block {name} starts inside block {open_block[0]}')
                continue
            if name in seen:
                findings.add(path, line_number, f'catalogue block {name} appears twice')
            if name not in blocks:
                findings.add(path, line_number, f'unknown catalogue block {name!r}; known: {", ".join(BLOCKS)}')
            seen.add(name)
            open_block = (name, line_number)
            out.append(line)
        elif end:
            name = end.group(1)
            if open_block is None or open_block[0] != name:
                findings.add(path, line_number, f'end of catalogue block {name} without its start')
                continue
            out += [''] + blocks.get(name, []) + ['', line]
            open_block = None
        elif open_block is None:
            out.append(line)
    if open_block is not None:
        findings.add(path, open_block[1], f'catalogue block {open_block[0]} has no end marker')
    if len(findings) != before:
        return '\n'.join(lines)
    return '\n'.join(out)


def fill_regions(path, text, regions, findings):
    """mkdocs.yml with both nav regions filled at the indentation of their start markers."""
    out, open_region, seen, before = [], None, set(), len(findings)
    for line_number, line in enumerate(text.split('\n'), 1):
        start, end = REGION_START.match(line.rstrip()), REGION_END.match(line.rstrip())
        if start:
            name = start.group(2)
            if open_region is not None:
                findings.add(path, line_number, f'region {name} starts inside region {open_region[0]}')
                continue
            if name in seen:
                findings.add(path, line_number, f'region {name} appears twice')
            if name not in regions:
                findings.add(path, line_number, f'unknown region {name!r}; known: {", ".join(REGIONS)}')
            seen.add(name)
            open_region = (name, line_number, start.group(1))
            out.append(line)
        elif end:
            name = end.group(1)
            if open_region is None or open_region[0] != name:
                findings.add(path, line_number, f'end of region {name} without its start')
                continue
            out += [open_region[2] + entry for entry in regions.get(name, [])] + [line]
            open_region = None
        elif open_region is None:
            out.append(line)
    if open_region is not None:
        findings.add(path, open_region[1], f'region {open_region[0]} has no end marker')
    for name in REGIONS:
        if name not in seen:
            findings.add(path, 1, f'no "# catalogue:{name}" region')
    if len(findings) != before:
        return text
    return '\n'.join(out)


# ----------------------------------------------------------------------------------------------- site checks


def markdown_files(root):
    """Repository-relative paths of every ``.md`` file under docs/, sorted."""
    found = []
    for folder, folders, files in os.walk(root / DOCS):
        folders[:] = sorted(name for name in folders if not name.startswith('.'))
        for name in sorted(files):
            if name.endswith('.md'):
                found.append(os.path.relpath(os.path.join(folder, name), root).replace(os.sep, '/'))
    return found


def is_generated_path(relative):
    return relative == EXAMPLES_PAGE or any(relative.startswith(folder + '/') for folder in GENERATED_DIRS)


NAV_ENTRY = re.compile(r'^\s*-\s+(?:(?P<title>[^#]*?):\s+)?(?P<path>[^\s#:]+\.md)\s*$')


def nav_pages(text):
    """``[(line, page)]`` of the nav section of mkdocs.yml."""
    pages, inside = [], False
    for line_number, line in enumerate(text.split('\n'), 1):
        if re.match(r'^nav:\s*$', line):
            inside = True
            continue
        if inside and line and not line[0].isspace() and not line.startswith('#'):
            inside = False
        if inside:
            match = NAV_ENTRY.match(line)
            if match:
                pages.append((line_number, match.group('path')))
    return pages


def check_nav(mkdocs_text, files, findings):
    listed = set()
    for line_number, page in nav_pages(mkdocs_text):
        listed.add(page)
        if f'{DOCS}/{page}' not in files:
            findings.add(MKDOCS, line_number, f'nav page {page} does not exist under {DOCS}/')
    for relative in sorted(files):
        if relative.endswith('.md') and relative[len(DOCS) + 1:] not in listed:
            findings.add(relative, 1, f'is not in the {MKDOCS} nav')


def check_links(root, path, text, files, findings):
    folder = posix_dir(path)
    in_docs = path.startswith(DOCS + '/')
    for line_number, line, code in markdown_lines(text):
        if code:
            continue
        prose = without_code_spans(line)
        targets = [match.group(2) for match in LINK.finditer(prose)]
        reference = REFERENCE_LINK.match(prose)
        if reference:
            targets.append(reference.group(1))
        for target in targets:
            if not is_relative(target):
                continue
            bare = target.split('#')[0].split('?')[0]
            if not bare:
                continue
            resolved = os.path.normpath(os.path.join(folder, bare)).replace(os.sep, '/')
            if in_docs and not (resolved + '/').startswith(DOCS + '/'):
                findings.add(path, line_number, f'links outside {DOCS}/ ({target}): write a code path instead')
                continue
            exists = resolved in files or (root / resolved).exists() or f'{resolved}/index.md' in files
            if not exists:
                findings.add(path, line_number, f'link target {target} does not exist')


def posix_dir(path):
    folder = os.path.dirname(path)
    return folder if folder else '.'


def check_directives(resolver, path, text, findings):
    for line_number, line, code in markdown_lines(text):
        match = re.match(r'^:::\s+(\S+)\s*$', line)
        if code or not match:
            continue
        try:
            resolver.resolve_path(match.group(1))
        except Unresolved as error:
            findings.add(path, line_number, f'::: {match.group(1)} does not resolve: {error}')


# ----------------------------------------------------------------------------------------------- --names


NS_NAME = re.compile(r'(?<![\w.])ns((?:\.[A-Za-z_]\w*)+)')
RECEIVER_NAME = re.compile(r'(?<![\w.])(' + '|'.join(RECEIVERS) + r')\.([A-Za-z_]\w*)')


def check_name(resolver, dotted):
    """None when ``ns.<dotted>`` resolves, else the reason."""
    target = resolver.module_target(PACKAGE)
    for part in dotted.split('.'):
        if target.kind not in ('module', 'class'):
            return None
        try:
            target = resolver.member(target, part)
        except Unresolved as error:
            return str(error)
    return None


def is_file_name(text, match):
    """True when ``match`` (a receiver name) is a file name such as ``scene.py``: the member is a known file suffix
    and no call, subscript or further attribute follows it."""
    if match.group(2) not in FILE_SUFFIXES:
        return False
    rest = text[match.end():]
    return not re.match(r'[(\[]|\.\w', rest)


def check_names(resolver, path, text, findings):
    receivers = {}
    for receiver, (module, name) in RECEIVERS.items():
        try:
            receivers[receiver] = resolver.resolve(module, name)
        except Unresolved as error:
            findings.add(path, 1, f'cannot check {receiver}.<name>: {error}')
    for line_number, line, code in markdown_lines(text):
        for piece in [line] if code else code_spans(line):
            for match in NS_NAME.finditer(piece):
                reason = check_name(resolver, match.group(1)[1:])
                if reason is not None:
                    findings.add(path, line_number, f'ns{match.group(1)} does not resolve ({reason})')
            for match in RECEIVER_NAME.finditer(piece):
                receiver, member = match.group(1), match.group(2)
                if is_file_name(piece, match):
                    continue
                target = receivers.get(receiver)
                if target is not None and resolver.class_member(target, member) is None:
                    findings.add(path, line_number, f'{receiver}.{member} does not resolve '
                                 f'({target.path} has no member {member})')


# ----------------------------------------------------------------------------------------------- main


def relative_to_root(root, name):
    """Repository-relative path of a command-line file (relative to the current folder, else to the root)."""
    path = Path(name)
    if not path.is_absolute():
        path = Path.cwd() / path if (Path.cwd() / path).exists() else root / path
    path = path.resolve()
    try:
        return path.relative_to(root).as_posix(), path
    except ValueError:
        return str(path), path


def block_updates(catalogue, names, findings):
    """``{relative: (absolute path, new text)}`` for the Markdown files named, filled."""
    updates = {}
    for relative, path in names:
        try:
            text = read_text(path)
        except OSError as error:
            findings.add(relative, 1, f'cannot read the file: {error.strerror or error}')
            continue
        updates[relative] = (path, fill_blocks(relative, text, catalogue.blocks, findings))
    return updates


def hand_written(root):
    files = [README] if (root / README).is_file() else []
    return files + [relative for relative in markdown_files(root) if not is_generated_path(relative)]


def write_changes(root, changes):
    """Write ``{relative: text}`` where the file differs; return the paths written."""
    written = []
    for relative, text in sorted(changes.items()):
        path = root / relative
        try:
            current = read_text(path) if path.is_file() else None
        except OSError:
            current = None
        if current != text:
            write_text(path, text)
            written.append(relative)
    return written


def site_checks(root, catalogue, changes, findings):
    """The checks of ``--check`` on the files as they would be once generated."""
    contents = {}
    for relative in hand_written(root) + markdown_files(root):
        try:
            contents[relative] = read_text(root / relative)
        except OSError:
            continue
    for relative, text in sorted(contents.items()):
        if relative.startswith(API_DIR + '/'):
            check_directives(catalogue.resolver, relative, text, findings)
    contents.update({relative: text for relative, text in changes.items() if relative.endswith('.md')})
    for relative, text in sorted(changes.items()):
        path = root / relative
        current = read_text(path) if path.is_file() else None
        if current is None:
            findings.add(relative, 1, f'is not written yet; run {SCRIPT}')
        elif current != text:
            findings.add(relative, 1, f'is not current; run {SCRIPT}')
    for relative in markdown_files(root):
        if is_generated_path(relative) and relative not in catalogue.pages:
            findings.add(relative, 1, 'is under a generated folder but is not generated: move it to the archive')
    files = {relative for relative in contents if relative.startswith(DOCS + '/')}
    for folder, _, names in os.walk(root / DOCS):
        for name in names:
            files.add(os.path.relpath(os.path.join(folder, name), root).replace(os.sep, '/'))
    mkdocs_text = changes.get(MKDOCS)
    if mkdocs_text is not None:
        check_nav(mkdocs_text, files | set(catalogue.pages), findings)
    for relative, text in sorted(contents.items()):
        check_links(root, relative, text, files | set(catalogue.pages), findings)
        if relative.startswith(API_DIR + '/'):
            check_directives(catalogue.resolver, relative, text, findings)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate the operator catalogue, API pages and examples gallery.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='compare with the files on disk and run the site checks')
    mode.add_argument('--pages', action='store_true', help='write only the generated pages')
    mode.add_argument('--blocks', nargs='+', metavar='FILE', help='fill only the marker blocks of these files')
    mode.add_argument('--names', nargs='+', metavar='FILE', help='report public names that do not resolve')
    parser.add_argument('--root', metavar='DIR', help='the checkout to work on (default: the parent of tools/)')
    arguments = parser.parse_args(argv)
    root = Path(arguments.root or Path(__file__).resolve().parent.parent).resolve()
    if not (root / PACKAGE).is_dir():
        print(f'{root} has no {PACKAGE}/ folder', file=sys.stderr)
        return 2
    findings = Findings()
    if arguments.names:
        resolver = Resolver(root)
        for name in arguments.names:
            relative, path = relative_to_root(root, name)
            try:
                text = read_text(path)
            except OSError as error:
                findings.add(relative, 1, f'cannot read the file: {error.strerror or error}')
                continue
            check_names(resolver, relative, text, findings)
        findings.print()
        return 1 if findings else 0
    catalogue = build(root, findings)
    if arguments.blocks:
        names = [relative_to_root(root, name) for name in arguments.blocks]
        updates = block_updates(catalogue, names, findings)
        if findings:
            findings.print()
            return 1
        written = []
        for relative, (path, text) in sorted(updates.items()):
            if read_text(path) != text:
                write_text(path, text)
                written.append(relative)
        print(f'{len(written)} of {len(updates)} files filled')
        return 0
    changes = dict(catalogue.pages)
    if not arguments.pages:
        for relative in hand_written(root):
            for _, text in block_updates(catalogue, [(relative, root / relative)], findings).values():
                changes[relative] = text
        try:
            mkdocs_text = read_text(root / MKDOCS)
        except OSError as error:
            findings.add(MKDOCS, 1, f'cannot read the file: {error.strerror or error}')
        else:
            changes[MKDOCS] = fill_regions(MKDOCS, mkdocs_text, catalogue.regions, findings)
    if arguments.check:
        site_checks(root, catalogue, changes, findings)
        findings.print()
        if findings:
            print(f'{len(findings)} findings', file=sys.stderr)
            return 1
        print(f'current: {len(catalogue.pages)} generated pages')
        return 0
    if findings:
        findings.print()
        print(f'{len(findings)} findings; nothing written', file=sys.stderr)
        return 1
    written = write_changes(root, changes)
    print(f'{len(written)} files written, {len(changes) - len(written)} already current')
    return 0


if __name__ == '__main__':
    sys.exit(main())
