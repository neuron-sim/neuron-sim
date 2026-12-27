"""Run a unit's simulator tests again with every standalone kernel launch sent to a Trainium core.

A simulator test of an operator builds the kernel, launches it through ``Kernel.simulate_batch`` and compares
the outputs with the NumPy reference under the unit's own tolerances. ``Kernel.simulate_batch`` is the body of
``neuron_sim.runtime.executor.launch``, which runs on the core selected by ``executor.using``. A chip test file
re-exports the simulator tests of a unit with :func:`export` and every one of them runs inside
``executor.using('trn')``: the same inputs, the same reference, the same tolerances, the kernel on the chip::

    from tests.pbd.core import test_pbd_predict as unit
    from tests.support.chip_rerun import export

    globals().update(export(unit))

A test is taken when it can run at the simulator level: it carries the ``simulator`` marker (itself, through its
class or through the module), one of its ``parametrize`` values carries it, or one of its fixtures has a parameter
marked ``simulator``. The unit's fixtures
come along. :func:`trainium_module` runs the whole module, its module-scoped fixtures included, inside
``executor.using('trn')`` with ``nki.simulate`` refused: no kernel of the module can run in the simulator, and the
module must send at least one launch to the core once one of its simulator-level instances ran in the process. :func:`on_trainium` runs around every test and skips an instance
that is not at the simulator level: the ``compiled`` parameter of such a fixture, and, for a test marked both
``simulator`` and ``compiled`` that picks its level with a parameter, the instances whose parameter names the
compiled level (``OTHER_LEVELS``) or the NumPy reference; those run without a device in the unit's own file. The
launches of each test are recorded in its ``trainium_launches`` property (zero for a call refused before any
launch, or for a test that reads results a module-scoped fixture computed on the chip). ``skip`` names tests that
are left out, each with the reason.
"""

import inspect

import pytest

__all__ = ['export', 'on_trainium', 'trainium_module']


def _mark_list(obj):
    marks = getattr(obj, 'pytestmark', [])
    return marks if isinstance(marks, list) else [marks]


def _marks(obj):
    """The marker names of ``obj``, ``simulator`` included when one of its ``parametrize`` values carries it."""
    names = set()
    for mark in _mark_list(obj):
        names.add(mark.name)
        if mark.name == 'parametrize' and len(mark.args) > 1:
            for value in mark.args[1]:
                if any(getattr(inner, 'name', None) == 'simulator' for inner in getattr(value, 'marks', ())):
                    names.add('simulator')
    return names


def _fixture_marker(obj):
    return getattr(obj, '_fixture_function_marker', None)


def _simulator_fixtures(module):
    """Names of the fixtures of ``module`` with a parameter marked ``simulator``."""
    names = set()
    for name, value in vars(module).items():
        marker = _fixture_marker(value)
        for param in (marker.params or ()) if marker is not None else ():
            if any(getattr(mark, 'name', None) == 'simulator' for mark in getattr(param, 'marks', ())):
                names.add(marker.name or name)
    return names


def _arguments(function):
    return set(inspect.signature(function).parameters)


def _runs_on_simulator(value, common, fixtures):
    marks = common | _marks(value)
    if inspect.isfunction(value):
        return 'simulator' in marks or bool(_arguments(value) & fixtures)
    if 'simulator' in marks:
        return True
    methods = [member for name, member in inspect.getmembers(value, inspect.isfunction) if name.startswith('test')]
    return any('simulator' in _marks(method) or _arguments(method) & fixtures for method in methods)


# Parameter values by which a test marked both ``simulator`` and ``compiled`` selects its compiled level (a trn2
# compile run in the compiler's own simulation, no launch), and the values of a ``device`` parameter that run the
# NumPy reference.
OTHER_LEVELS = frozenset({'trn2', 'compiled', 'compiler', 'level2'})
REFERENCE_DEVICES = frozenset({'reference', 'cpu'})


def _other_level(item):
    params = getattr(getattr(item, 'callspec', None), 'params', {})
    return any(isinstance(value, str) and (value in OTHER_LEVELS or name == 'device' and value in REFERENCE_DEVICES)
               for name, value in params.items())


class _ChipModule:
    """The ``executor.using('trn')`` scope of a module and the number of its simulator-level cases that ran."""

    def __init__(self, scope):
        self.scope = scope
        self.cases = 0

    @property
    def launches(self):
        return self.scope.launches


@pytest.fixture(scope='module', autouse=True)
def trainium_module():
    """Send every standalone launch of the module, its module-scoped fixtures included, to the Trainium core.

    ``nki.simulate`` is refused for the whole module, so no kernel can run in the simulator and pass as a chip
    result, and the module must send at least one launch to the core once one of its simulator-level cases ran
    in this process. A process given only the module's skipped instances (the chip suite runs in shards, and a
    shard may hold only compiled-level cases) has nothing that should have launched."""
    from unittest.mock import patch

    import nki

    from neuron_sim.runtime import executor

    def refuse(*args, **kwargs):
        raise AssertionError('a kernel was sent to the NKI simulator inside a chip test')

    with executor.using('trn') as scope, patch.object(nki, 'simulate', refuse):
        module = _ChipModule(scope)
        yield module
    if module.cases:
        assert scope.launches, 'no kernel launch of this module reached the Trainium core'


@pytest.fixture(autouse=True)
def on_trainium(request, trainium_module):
    """Skip an instance that is not at the simulator level; count the launches of the test."""
    if request.node.get_closest_marker('simulator') is None or _other_level(request.node):
        pytest.skip('not a simulator-level instance; it runs without a device in the unit test file')
    trainium_module.cases += 1
    before = trainium_module.launches
    yield
    request.node.user_properties.append(('trainium_launches', trainium_module.launches - before))


def export(module, skip=None):
    """The names a chip test file takes from the simulator test ``module``: its fixtures and the tests (functions
    and classes) that run at the simulator level, minus ``skip`` (a mapping from test name to the reason it is
    left out)."""
    skip = dict(skip or {})
    unknown = skip.keys() - set(vars(module))
    if unknown:
        raise ValueError(f'{module.__name__} has no tests {sorted(unknown)}')
    common = _marks(module)
    fixtures = _simulator_fixtures(module)
    names = {'on_trainium': on_trainium, 'trainium_module': trainium_module}
    taken = set()
    for name, value in vars(module).items():
        if _fixture_marker(value) is not None:
            if name not in ('on_trainium', 'trainium_module'):
                names[name] = value
            continue
        if not name.startswith(('test_', 'Test')) or name in skip:
            continue
        if (inspect.isfunction(value) or inspect.isclass(value)) and _runs_on_simulator(value, common, fixtures):
            names[name] = value
            taken.add(name)
    if not taken:
        raise ValueError(f'{module.__name__} has no simulator test to run on the chip')
    return names
