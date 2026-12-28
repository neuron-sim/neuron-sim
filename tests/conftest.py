"""Options, markers and fixtures shared by every test file.

Three markers name what a test needs beyond NumPy and MuJoCo (they are declared in pyproject.toml):

    simulator   the NKI simulator                       needs nki
    compiled    a trn2 compile and its instruction run  needs nki and neuronx-cc; no device
    chip        a NeuronCore                            needs nki, neuronx-cc, nrtpy and /dev/neuron0

A test without a marker runs anywhere. Simulator and compiled tests run when their toolchain is
installed and are skipped, with the reason, when it is not. Chip tests never start unless --chip is
given, and --chip on a machine without a device or without the toolchain is an error rather than a skip.

The toolchain packages come from the AWS Neuron package index; docs/install.md gives the install command.
neuron_sim.ops.toolchain holds the oldest version of each that works. PyPI has placeholder packages with
the same names: a placeholder, or any version older than that floor, counts as not installed, and the
skip reason or the --chip error says which package is wrong and where to get it.

Comparisons with MuJoCo use the helpers in tests/support/mujoco_reference and the tolerance tables in
tests/assets. Those tables were measured against one MuJoCo version (mjref.MUJOCO_VERSION). With any
other version installed, every test that uses the helpers or the reference fixtures below is skipped,
with the reason: the numbers would mean nothing and no test would say so.
"""

import importlib
import os
import sys
import types
from pathlib import Path

import pytest

# mjref wraps every mujoco.mj_* function with a guard when it is imported, and that has to happen before any
# engine module binds those functions. Importing it here, before any test file is collected, guarantees the order.
from tests.support.mujoco_reference import mjref

# Importing toolchain imports the neuron_sim package, so it comes after mjref.
from neuron_sim.ops import toolchain

LEVELS = ('simulator', 'compiled', 'chip')
TOOLCHAIN = {'simulator': ('nki',), 'compiled': ('nki', 'neuronxcc'), 'chip': ('nki', 'neuronxcc', 'nrtpy')}
DEVICE_NODE = Path(toolchain.DEVICE_NODE)
CHIP_DIRECTORY = Path(__file__).parent / 'chip'
SKIP_REASONS = pytest.StashKey[dict]()
REFERENCE_SKIP = pytest.StashKey[str]()
REFERENCE_PACKAGE = 'tests.support.mujoco_reference'
SUPPORT_PACKAGE = 'tests.support'
REFERENCE_FIXTURES = frozenset({'mujoco_reference', 'mujoco_blocked', 'tolerances', 'tolerances_extra'})


def _missing(level):
    """Return one sentence per toolchain package of a level that is missing, a placeholder or too old."""
    return toolchain.problems(TOOLCHAIN[level])


def _within(name, package):
    return name == package or name.startswith(package + '.')


def mujoco_version_reason():
    """Return why reference comparisons cannot run with the installed MuJoCo, or None when they can."""
    installed = getattr(mjref.mujoco, '__version__', 'unknown')
    if installed == mjref.MUJOCO_VERSION:
        return None
    return (f'reference comparisons need MuJoCo {mjref.MUJOCO_VERSION}, the version the tolerance tables in '
            f'tests/assets were measured against; MuJoCo {installed} is installed')


def _uses_reference(module, seen):
    """True when a module reaches the MuJoCo reference helpers, directly or through another support module."""
    name = getattr(module, '__name__', '')
    if name in seen:
        return seen[name]
    seen[name] = False
    for value in list(vars(module).values()):
        home = value.__name__ if isinstance(value, types.ModuleType) else getattr(value, '__module__', None)
        if not isinstance(home, str) or home == name:
            continue
        if _within(home, REFERENCE_PACKAGE):
            seen[name] = True
            break
        if _within(home, SUPPORT_PACKAGE):
            other = sys.modules.get(home)
            if other is not None and _uses_reference(other, seen):
                seen[name] = True
                break
    return seen[name]


def pytest_addoption(parser):
    group = parser.getgroup('neuron_sim')
    group.addoption('--chip', action='store_true', default=False,
                    help='run the tests marked chip on the NeuronCore of this machine')


def pytest_configure(config):
    reasons = {}
    for level in ('simulator', 'compiled'):
        missing = _missing(level)
        if missing:
            reasons[level] = f'{level} tests need: {"; ".join(missing)}'
    if not config.getoption('--chip'):
        reasons['chip'] = 'chip tests run only with --chip'
    else:
        missing = _missing('chip')
        if not DEVICE_NODE.exists():
            missing.append(f'no Trainium device ({DEVICE_NODE} not found)')
        if missing:
            raise pytest.UsageError('--chip needs: ' + '; '.join(missing))
        # _trn2_target below is function-scoped, so module- and session-scoped fixtures of chip tests run before it
        # (test_fused_step.py's result asserts LNC=1). Give the whole chip run the same trn2 target and LNC=1: the
        # NEURON_RT_VISIBLE_CORES range of the chip day (0-7) counts LNC=1 cores, and a trn2.3xlarge has only 4 at
        # the runtime's default LNC=2.
        os.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] = 'trn2'
        os.environ['NEURON_LOGICAL_NC_CONFIG'] = '1'
    config.stash[SKIP_REASONS] = reasons
    config.stash[REFERENCE_SKIP] = mujoco_version_reason() or ''
    absent = {name: toolchain.problem(name) or 'not installed'
              for name in TOOLCHAIN['chip'] if not toolchain.usable(name)}
    if absent:
        sys.meta_path.insert(0, _AbsentToolchain(absent))


class _AbsentToolchain:
    """Skip a test file, with the reason, when importing it needs a toolchain package that cannot be used.

    A package cannot be used when it is not installed, or when the installed one is a PyPI placeholder or
    older than the floor in neuron_sim.ops.toolchain. Tests import the kernel runtime inside the tests that
    need it, so a file imports without the toolchain. A file that imports it at module level would otherwise
    stop collection with an error, or fail on the placeholder; with this finder it is reported as skipped.
    Only an import statement met while pytest imports a test file is affected: ``importlib.util.find_spec``
    probes and imports at any other time behave as usual.

    The import system asks a finder only for names that are not in ``sys.modules`` yet. A package that was
    imported before collection (a placeholder imported by a plugin, for example) would pass unnoticed, so
    ``pytest_make_collect_report`` moves its entries aside while a test file is imported (see ``hidden``).
    """

    collecting = False

    def __init__(self, absent):
        self.absent = dict(absent)                  # import name -> why it cannot be used

    def find_spec(self, name, path=None, target=None):
        root = name.partition('.')[0]
        if not self.collecting or root not in self.absent:
            return None
        frame = sys._getframe(1)
        for _ in range(4):                          # a probe through importlib.util.find_spec is not an import
            if frame is None:
                break
            if frame.f_code.co_name == 'find_spec' and frame.f_code.co_filename.endswith('util.py'):
                return None
            frame = frame.f_back
        raise pytest.skip.Exception(f'importing this file needs {root}: {self.absent[root]}',
                                    allow_module_level=True)

    def hidden(self):
        """Remove the ``sys.modules`` entries of every absent package and its submodules; return them.

        While they are out, an import of one of them reaches :meth:`find_spec`, even when the package was
        imported before. Put them back with ``sys.modules.update(...)``.
        """
        entries = {name: module for name, module in list(sys.modules.items())
                   if any(_within(name, root) for root in self.absent)}
        for name in entries:
            del sys.modules[name]
        return entries


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    finders = [finder for finder in sys.meta_path if isinstance(finder, _AbsentToolchain)]
    if not finders or not isinstance(collector, pytest.Module):
        return (yield)
    finder = finders[0]
    entries = finder.hidden()
    finder.collecting = True
    report = None
    try:
        report = yield
        return report
    finally:
        finder.collecting = False
        sys.modules.update(entries)
        if report is None or not report.passed:
            _forget_partial(collector.path)


def _forget_partial(path):
    """Remove the half-run module of a test file whose import stopped (a skip from the finder, or an error).

    pytest's importlib mode puts the module in ``sys.modules`` before it runs it and leaves it there when it
    raises, unlike the import system. Another test file that imports a name from it would then get the
    half-run module and fail with an ImportError instead of reaching the finder and being skipped with the
    reason.
    """
    path = str(path)
    for name, module in list(sys.modules.items()):
        if getattr(module, '__file__', None) == path:
            del sys.modules[name]


def _toolchain_versions():
    """One entry per toolchain package for the run header: 'nki 0.8.0', 'nrtpy not installed', ..."""
    entries = []
    for module, (distribution, floor) in toolchain.PACKAGES.items():
        version = toolchain.installed(module)
        usable = toolchain.usable(module)
        if version is None:
            state = 'installed, version unknown' if usable else 'not installed'
        else:
            state = version if usable else f'{version} (too old; {floor} or newer is needed)'
        entries.append(f'{distribution} {state}')
    return entries


def pytest_report_header(config):
    reasons = config.stash[SKIP_REASONS]
    lines = ['neuron_sim levels: ' + ', '.join(f'{level}={"off" if level in reasons else "on"}' for level in LEVELS)]
    lines.append('neuron_sim toolchain: ' + ', '.join(_toolchain_versions()))
    reference = config.stash[REFERENCE_SKIP]
    lines.append('neuron_sim reference comparisons: ' + (f'off ({reference})' if reference else
                                                         f'on (MuJoCo {mjref.MUJOCO_VERSION})'))
    return lines


def pytest_collection_modifyitems(config, items):
    reasons = config.stash[SKIP_REASONS]
    reference = config.stash[REFERENCE_SKIP]
    seen = {}
    for item in items:
        if CHIP_DIRECTORY in Path(str(item.path)).parents:          # every test under tests/chip needs the device
            item.add_marker(pytest.mark.chip)
        for level in LEVELS:
            if level in item.keywords and level in reasons:
                item.add_marker(pytest.mark.skip(reason=reasons[level]))
                break
        if reference:
            module = getattr(item, 'module', None)
            named = REFERENCE_FIXTURES.intersection(getattr(item, 'fixturenames', ()))
            if named or (module is not None and _uses_reference(module, seen)):
                item.add_marker(pytest.mark.skip(reason=reference))


@pytest.fixture(autouse=True, scope='session')
def _mujoco_log(tmp_path_factory):
    """Send MuJoCo's log (warnings such as an attach conflict) to the session's temporary folder.

    MuJoCo appends every warning to MUJOCO_LOG.TXT in the working directory, which is the repository root in a
    test run. The same text reaches the tests as a Python warning, so nothing is lost.
    """
    config = mjref.mujoco.MjLogConfig.get()
    previous = config.logfile
    config.logfile = str(tmp_path_factory.mktemp('mujoco') / 'MUJOCO_LOG.TXT')
    config.set()
    yield
    config = mjref.mujoco.MjLogConfig.get()
    config.logfile = previous
    config.set()


@pytest.fixture(autouse=True)
def _trn2_target(request, monkeypatch):
    """Compile for one trn2 core unless the test says otherwise."""
    if 'compiled' in request.keywords or 'chip' in request.keywords:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')


_PARAM = {name: pytest.param(name, marks=getattr(pytest.mark, name)) for name in LEVELS}


@pytest.fixture(params=[_PARAM['simulator'], _PARAM['compiled'], _PARAM['chip']])
def level(request):
    """The three ways a kernel is executed. A test that takes this fixture runs once per level."""
    return request.param


@pytest.fixture(params=[_PARAM['simulator'], _PARAM['compiled']])
def software_level(request):
    """The two levels that need no device, for kernels that cannot be launched as a single leaf."""
    return request.param


@pytest.fixture
def artifacts(tmp_path):
    """A fresh empty folder per call, for compiler output."""
    counter = iter(range(1 << 30))

    def new():
        folder = tmp_path / f'artifacts{next(counter)}'
        folder.mkdir()
        return folder

    return new


# -- comparison with MuJoCo ------------------------------------------------------------------------

class _ReferenceModules:
    """The modules of tests/support/mujoco_reference by attribute, each imported on first use."""

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            module = importlib.import_module(f'{REFERENCE_PACKAGE}.{name}')
        except ModuleNotFoundError as error:
            if error.name == f'{REFERENCE_PACKAGE}.{name}':
                raise AttributeError(f'{REFERENCE_PACKAGE} has no module {name!r}') from None
            raise
        setattr(self, name, module)
        return module


@pytest.fixture(scope='session')
def mujoco_reference():
    """The reference modules: ``mujoco_reference.mjref``, ``.segments``, ``.runner``, ``.metrics`` and the rest."""
    return _ReferenceModules()


@pytest.fixture
def mujoco_blocked():
    """``mjref.blocked``: ``with mujoco_blocked() as calls:`` refuses every MuJoCo call inside the block and
    lists the refused ones in ``calls``."""
    return mjref.blocked


@pytest.fixture(scope='session')
def tolerance_dir():
    """The folder of the tolerance tables: tests/assets, or $NEURON_SIM_TEST_ASSETS when it is set."""
    return mjref.ASSETS_DIR


@pytest.fixture(scope='session')
def models_dir():
    """The folder of the model files that ship with the package (``neuron_sim.assets.MODELS_DIR``)."""
    return mjref.MODELS_DIR


@pytest.fixture(scope='session')
def tolerances(mujoco_reference):
    """The measured tolerance table (tests/assets/tolerances.json) as ``metrics.Tolerances``."""
    return mujoco_reference.metrics.Tolerances.load()


@pytest.fixture(scope='session')
def tolerances_extra(mujoco_reference, tolerance_dir):
    """The second table (tests/assets/tolerances_extra.json) as ``metrics.Tolerances``."""
    return mujoco_reference.metrics.Tolerances.load(tolerance_dir / 'tolerances_extra.json')
