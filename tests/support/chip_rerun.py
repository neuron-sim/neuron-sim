"""Run the simulator tests of one unit again with every kernel launch on a NeuronCore.

A chip test file says it in one line::

    import pytest

    from tests.support.chip_rerun import rerun

    pytestmark = pytest.mark.chip

    globals().update(rerun('tests.pbd.core.test_pbd_predict'))

:func:`rerun` returns the unit's fixtures, unchanged, and one chip test per simulator test of the unit, with the
unit's parameters, inputs, NumPy reference, checks and tolerances. Only the device of the launches changes.

What is taken. A test (a function, or a method of a ``Test`` class) is a simulator test when it, its class or its
module carries the ``simulator`` marker, when one of its ``parametrize`` values carries it or is a simulator level
name (``SIMULATOR_VALUES``), or when it uses, directly or through other fixtures of the unit, a fixture with such a
parameter (the ``level`` and ``software_level`` fixtures of tests/conftest.py included). ``exclude`` maps a test
name to the reason it is left out, or a case id (``'test_empty[0-2-1]'``) to the reason it is skipped.

What runs where. ``_chip_module``, the first fixture of the module (autouse, module scope), runs the whole module,
its fixtures included, inside ``runtime.executor.using('trn')``:

- ``executor.launch`` (the body of ``Kernel.simulate_batch``) enters ``nki.simulate(kernel.function)``, so a test
  that counts its launches through ``nki.simulate`` counts device launches, and the kernel runs on the core through
  ``executor._launch_on_device``, the operator's own compiled program (a kernel with an in-place output, which that
  path refuses, takes the bare-function path below, see :func:`_device_path`);
- ``nki.simulate(kernel.function)(*args)`` called directly with the inputs of a ``conv.Kernel`` the caller holds
  takes ``executor._launch_on_device`` as well; ``nki.simulate(function)(*args)`` on any other bare kernel function,
  as some tests and a few kernels call it, compiles the function for trn2 with those inputs and runs it on the core,
  returning what the simulator would;
- the NKI simulator itself is refused for the whole module, so no result of the module can come from it;
- ``kernel_contract_checks.simulator_only``, the witness the simulator tests open, asks :func:`active`: inside a
  chip module the NumPy reference may still not run in it, and the block must launch on the core (``launch=False``:
  must not launch at all);
- at teardown, once a case of the module that launches ran in this process (a chip test that passed by a launch,
  or a :func:`launched` block), the module must have launched at least once, and, for a unit ``test_<operator>``
  of an operator that builds kernels of its own, at least one of those launches must be the operator's: its kernel
  function is defined in the operator or in an operator module it imports to build its kernel, its segment names
  it, or the operator's code launched it. An operator whose ``build`` returned only data each time the module
  called it (numbers, arrays and containers of them, as ``cylinder_model_interval``'s slot intervals, which a
  program the test builds reads) builds no kernel of its own, so a launch of that program is enough. A process
  that ran only cases with no launch to make (a capacity guard that refuses before any launch, skipped below or
  checked by a ``launch=False`` witness) has nothing to check at teardown: the chip suite runs in shards, and a
  shard may hold only those.

What passes. A chip test passes when the unit's checks pass and a launch reached the core in its body, in a fixture
it uses (``tests/chip/conftest.py`` records the launches of each fixture setup), through a launcher function a
fixture hands it that has launched (one that caches a batched launch), or a ``launch=False`` witness of its body
checked that a call with no work launched nothing. A case that launches nothing is skipped with that
reason. ``tests/chip/conftest.py`` calls :func:`select` at collection, in a ``--chip`` run only, which skips before
any fixture is set up, each with its reason: a compiled-level case (a parameter marked ``compiled``, a value or
case-id part in ``COMPILED_VALUES``, or ``compiled=True``), a case of the unit's own chip level, a NumPy reference case and a case with no simulator
marker (both run in the CPU tests), and the excluded case ids.

A test written for the chip in the same file (one that adds a check of its own) runs in the same module and puts
its device work inside :func:`launched`. Compiled bare functions are cached for the life of the process by a digest
of the lowered program, so a kernel rebuilt for every call (a new closure with the same instructions) is compiled
once.
"""

import functools
import hashlib
import inspect
import sys
import tempfile
import types
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from threading import Lock

import numpy as np
import pytest

__all__ = ['active', 'fixture_setup', 'launched', 'rerun', 'select']

LEVELS = ('simulator', 'compiled', 'chip')
# Parameter values by which a test picks its level when the value carries no marker.
SIMULATOR_VALUES = frozenset({'nki', 'level1', 'sim', 'simulator'})
COMPILED_VALUES = frozenset({'trn2', 'compiled', 'compiler', 'level2'})
# Values of a level parameter (one of LEVEL_PARAMETERS) that run the NumPy reference.
REFERENCE_VALUES = frozenset({'reference', 'cpu', 'numpy'})
LEVEL_PARAMETERS = frozenset({'level', 'device', 'backend'})
# Fixtures of tests/conftest.py with one parameter per level.
LEVEL_FIXTURES = frozenset({'level', 'software_level'})
_PARAMETER_SET = type(pytest.param(None))

SKIP_COMPILED = ('compiled level: the trn2 program in the compiler\'s instruction run, checked with the simulator '
                 'tests; here every launch is a program on the core')
SKIP_CHIP = 'the unit\'s own chip level: it runs from the unit\'s test file with --chip'
SKIP_REFERENCE = 'NumPy reference case: it launches no kernel and runs in the CPU tests'
SKIP_HOST = 'not a simulator case: it launches no kernel and runs in the CPU tests'
SKIP_IDLE = 'this case launches no kernel on the NeuronCore'


class _Run:
    """The launches of one chip module."""

    def __init__(self, unit):
        self.unit = unit
        self.launches = 0
        self.idle = 0               # simulator_only(launch=False) blocks that checked a call launched nothing
        self.setup = {}             # fixture name -> launches of its latest setup
        self.kernels = set()        # (module of the kernel function, segment or None) of every launch
        self.callers = set()        # the modules on the Python stack of every launch
        self.codes = set()          # the code objects on the Python stack of every launch
        self.built = []             # what the operator's own build returned, each time the module called it
        self.cases = 0              # cases of the module that ran in this process and passed by a launch


_RUNS = []
_PENDING = ContextVar('chip_rerun_kernel', default=None)


def active():
    """The launch record of the chip module running now, or None outside one."""
    return _RUNS[-1] if _RUNS else None


class Block:
    """The launches of one :func:`launched` block, counted when the block ends."""

    launches = 0


@contextmanager
def launched():
    """The block must launch at least one kernel on the NeuronCore; yields a :class:`Block` that has the number
    of launches once the block is over."""
    run = active()
    assert run is not None, 'launched() runs inside a chip module (one that calls rerun)'
    block = Block()
    before = run.launches
    yield block
    block.launches = run.launches - before
    assert block.launches, 'no kernel launch of the block reached the NeuronCore'
    run.cases += 1


@contextmanager
def fixture_setup(name):
    """Record how many launches the setup of fixture ``name`` sent to the core (tests/chip/conftest.py)."""
    run = active()
    before = run.launches if run is not None else 0
    yield
    if run is not None and active() is run:
        run.setup[name] = run.launches - before


# -- launches ----------------------------------------------------------------------------------------------------

def _function_module(function):
    """The module that defines an NKI kernel function (through the decorator objects that wrap it)."""
    for attr in ('func', '__wrapped__', 'fn', 'function', 'kernel'):
        inner = getattr(function, attr, None)
        if inner is not None and isinstance(getattr(inner, '__module__', None), str):
            return inner.__module__
    return str(getattr(function, '__module__', None))


def _device_path(kernel):
    """True when ``executor._launch_on_device`` can stand in for ``nki.simulate`` for this kernel. It cannot when
    the compiled program has an in-place output (``constraint_equality_tendon``), which the device path refuses
    (such kernels need resident execution). Those launches take :func:`_launch_function`, which binds in-place
    outputs to their inputs and builds the return value from the lowered program, as ``nki.simulate`` does."""
    from neuron_sim.runtime import executor

    _, sources, _ = executor._compiled(kernel)
    return not any(key.endswith('.must_alias_input') for key in sources)


def _held_kernel(function, args, frame):
    """The built kernel a direct ``nki.simulate(kernel.function)(*args)`` launches, when the calling frame holds it
    and the arguments are the inputs it was built for (a test that launches a ``conv.Kernel`` itself, as
    ``executor.launch`` would): that launch takes the operator's own compiled program too. None otherwise."""
    from neuron_sim.runtime import conv

    for value in frame.f_locals.values():
        if not isinstance(value, conv.Kernel) or value.function is not function:
            continue
        ports = value.reads if value.input_names is None else value.input_names
        if len(ports) != len(args):         # a kernel emitted into another program, not launched on its own
            continue
        shapes = tuple(np.shape(arg) for arg in args)
        dtypes = tuple(np.asarray(arg).dtype for arg in args)
        if (shapes == tuple(map(tuple, value.shapes))
                and dtypes == tuple(map(np.dtype, value.dtypes))):
            return value
    return None


@contextmanager
def _routed(run):
    """Send every launch of the block to the NeuronCore and refuse the NKI simulator."""
    import nki
    import nki._simulator as backend
    from nki.framework import _simulate

    from neuron_sim.runtime import executor

    def refuse(*args, **kwargs):
        raise AssertionError('the NKI simulator ran inside a chip module; every launch there goes to the NeuronCore')

    def launch(kernel, *args):
        token = _PENDING.set(kernel)
        try:
            outputs = nki.simulate(kernel.function)(*args)
        finally:
            _PENDING.reset(token)
        scope = executor._SCOPE.get()
        if scope is not None:
            scope.launches += 1
        return outputs

    def simulate(function):
        def on_core(*args, **kwargs):
            frame = sys._getframe(1)
            while frame is not None:
                run.callers.add(frame.f_globals.get('__name__'))
                run.codes.add(frame.f_code)
                frame = frame.f_back
            kernel = _PENDING.get()
            if kernel is None and not kwargs:
                kernel = _held_kernel(function, args, sys._getframe(1))
            if kernel is not None and kernel.function is function and not kwargs and _device_path(kernel):
                outputs = executor._launch_on_device(kernel, args)
                run.kernels.add((_function_module(function), kernel.segment))
            elif kernel is not None and kernel.function is function:
                outputs = _launch_function(function, args, kwargs, sys._getframe(1))
                run.kernels.add((_function_module(function), kernel.segment))
            else:
                outputs = _launch_function(function, args, kwargs, sys._getframe(1))
                run.kernels.add((_function_module(function), None))
            run.launches += 1
            return outputs

        return on_core

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(executor, 'launch', launch)
        patch.setattr(nki, 'simulate', simulate)
        patch.setattr(backend, 'simulate_kernel', refuse)
        patch.setattr(_simulate.SimulateKernel, '__call__', refuse)
        yield


_LOCK = Lock()
_PROGRAMS = {}
_FOLDER = []


def _digest(folder):
    """A digest of the lowered program in ``folder``: every file the frontend wrote there, in name order."""
    hasher = hashlib.sha256()
    for path in sorted(Path(folder).rglob('*')):
        if path.is_file():
            hasher.update(path.name.encode())
            hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _compile(function, args, kwargs, frame):
    """Compile ``function`` for trn2 with these inputs; return ``(program, loaded model, tensor inputs)``."""
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir

    from neuron_sim.runtime import device as adapter

    runtime, _ = adapter._runtime()
    if not _FOLDER:
        _FOLDER.append(Path(tempfile.mkdtemp(prefix='neuron_sim_chip_rerun_')))
    folder = Path(tempfile.mkdtemp(dir=_FOLDER[0]))
    jit, frontend = _resolve_framework_and_get_kernel_frontend(function, frame, *args, **kwargs)
    inputs = jit._bind_args(args, kwargs)
    options = replace(jit._compile_opts(), artifacts_dir=str(folder), output_path=str(folder / 'kernel.neff'),
                      enable_simulation=False)
    graph = compile_kernel_to_nir(jit, inputs=inputs, compile_opts=options, frontend=frontend, enable_cache=False)
    tensors = _tensor_inputs(inputs)
    signature = tuple((name, value.shape, value.dtype.str) for name, value in tensors.items())
    key = (_digest(graph.work_dir), signature)
    with _LOCK:
        if key not in _PROGRAMS:
            program = _compile_bir_to_neff(graph, options, tensors)
            model = runtime.NrtpyModel.load_from_neff(program.neff_path, core_id=adapter._CORE)
            _PROGRAMS[key] = program, model
        program, model = _PROGRAMS[key]
    return program, model, tensors


def _launch_function(function, args, kwargs, frame):
    """Run a bare kernel function once on the core; return its outputs as ``nki.simulate`` returns them."""
    from nki.compiler.driver import _build_nki_return_value

    from neuron_sim.runtime import device as adapter
    from neuron_sim.sim import Sim

    program, model, tensors = _compile(function, args, kwargs, frame)
    runtime, session = adapter._runtime()
    buffers = Sim._buffers(dict.fromkeys(('bytes_in', 'uploads', 'bytes_out', 'downloads'), 0))
    inputs, aliased = {}, {}
    for key, info in model.input_tensors_info.items():
        # An in-place output (``<name>.must_alias_input``) is written into the uploaded input tensor itself.
        base = key.removesuffix('.must_alias_input')
        array = np.ascontiguousarray(tensors[base])
        if array.nbytes != info.size:
            raise ValueError(f'input {key} is {array.nbytes} bytes; the compiled kernel expects {info.size}')
        tensor = buffers.write(array=array, name=base, core=adapter._CORE)
        inputs[key] = tensor.tensor_ref
        if base != key:
            aliased[base] = tensor
    arrays = program.prepare_outputs()
    results, outputs = {}, {}
    for name, array in arrays.items():
        info = model.output_tensors_info[name]
        if info.size != array.nbytes:
            raise ValueError(f'output {name} is {info.size} bytes on the device and {array.nbytes} in the program')
        if name in aliased:
            results[name] = aliased[name]
            outputs[name] = session.slice_from_tensor(aliased[name].tensor_ref, name=name)
            continue
        reference = session.allocate_tensor(size=info.size, core_id=adapter._CORE, name=name)
        results[name] = runtime.NrtpyTensor(reference, tuple(info.shape), np.dtype(info.dtype), name)
        outputs[name] = results[name].tensor_ref
    session.execute(model.model_ref, inputs, outputs)
    for name, array in arrays.items():
        value = np.asarray(buffers.read(results[name]))
        array[...] = value.view(array.dtype).reshape(array.shape)
    return _build_nki_return_value(program, arrays)


def _operator(unit):
    """``(name, package)`` of the operator a unit ``test_<operator>`` tests when that operator builds kernels of its
    own, or ``(None, None)``. An operator whose kernel role only emits instructions into a program another unit or
    the test builds has no kernel of its own to launch."""
    from neuron_sim import ops

    name = unit.__name__.rpartition('.')[2].removeprefix('test_')
    if name not in ops.names(internal=True):
        return None, None
    operator = ops.get(name)
    if 'build' not in (operator.kernel or ()):
        return None, None
    return name, operator.module


def _composed(package):
    """The packages of the operators whose modules ``package`` (or a submodule of it) imports: an operator that
    builds its kernel from another operator's builder (``newton_start`` is ``cg_start_select`` under its own
    segment) or chains other operators' kernels (the resident plans) launches kernel functions defined there."""
    from neuron_sim import ops

    owners = sorted({ops.get(name).module for name in ops.names(internal=True)}, key=len, reverse=True)
    found = {package}
    for name, module in list(sys.modules.items()):
        if module is None or not (name == package or name.startswith(package + '.')):
            continue
        for value in vars(module).values():
            if not isinstance(value, types.ModuleType):
                continue
            imported = value.__name__
            owner = next((o for o in owners if imported == o or imported.startswith(o + '.')), None)
            if owner is not None:
                found.add(owner)
    return found


def _data_only(value):
    """True for numbers, strings, None, NumPy arrays and scalars, and tuples, lists and dicts of them: no kernel."""
    if value is None or isinstance(value, (bool, int, float, str, np.ndarray, np.generic)):
        return True
    if isinstance(value, (tuple, list)):
        return all(map(_data_only, value))
    if isinstance(value, dict):
        return all(map(_data_only, value)) and all(map(_data_only, value.values()))
    return False


@contextmanager
def _recorded_build(run):
    """Record what the operator's own ``build`` (the attribute of its kernel role module) returns in the block."""
    from neuron_sim import ops

    name, _ = _operator(run.unit)
    role = ops.locate(name, 'kernel') if name is not None else None
    build = getattr(role, 'build', None) if isinstance(role, types.ModuleType) else None
    if not callable(build):
        yield
        return

    @functools.wraps(build)
    def recorded(*args, **kwargs):
        value = build(*args, **kwargs)
        run.built.append(value)
        return value

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(role, 'build', recorded)
        yield


def _own_kernel(run):
    """A launch is the operator's when its kernel function is defined in the operator or in an operator it is built
    from (:func:`_composed`), its segment names the operator, or the operator's code is on the Python stack of the
    launch (an entry that builds and launches it). An operator whose ``build`` the module called and that returned
    only data every time builds no kernel of its own (see the module docstring)."""
    name, package = _operator(run.unit)
    if package is None:
        return
    if run.built and all(map(_data_only, run.built)):
        return
    packages = _composed(package)

    def within(module, packages=(package,)):
        return isinstance(module, str) and any(module == p or module.startswith(p + '.') for p in packages)

    if any(map(within, run.callers)):
        return
    for module, segment in run.kernels:
        if within(module, packages):
            return
        if segment is not None and segment.rpartition('.')[2].lstrip('_') == name:
            return
    launched = sorted(f'{module} ({segment})' if segment else module for module, segment in run.kernels)
    raise AssertionError(f'{run.unit.__name__} never launched a kernel of {name} ({package}) on the NeuronCore; '
                         f'it launched {launched}')


@pytest.fixture(scope='module', autouse=True)
def _chip_module(request):
    """Run the module, its fixtures included, with every launch on the NeuronCore (see the module docstring)."""
    from neuron_sim.runtime import executor

    run = _Run(request.module.CHIP_RERUN)
    with executor.using('trn'), _routed(run), _recorded_build(run):
        _RUNS.append(run)
        try:
            yield run
        finally:
            _RUNS.remove(run)
    if run.cases:
        assert run.launches, f'no kernel launch of {run.unit.__name__} reached the NeuronCore'
        _own_kernel(run)


# -- the tests ---------------------------------------------------------------------------------------------------

def _marks(obj, own=False):
    marks = obj.__dict__.get('pytestmark', []) if own else getattr(obj, 'pytestmark', [])
    return list(marks) if isinstance(marks, (list, tuple)) else [marks]


def _named(marks, name):
    return any(mark.name == name for mark in marks)


def _plain(marks):
    return [mark for mark in marks if mark.name not in LEVELS]


def _simulator_value(value):
    """True for a parameter value marked ``simulator`` or named as the simulator level."""
    if not isinstance(value, _PARAMETER_SET):
        value = pytest.param(value)
    if _named(value.marks, 'simulator'):
        return True
    raw = value.values
    return len(raw) == 1 and isinstance(raw[0], str) and raw[0] in SIMULATOR_VALUES


def _is_fixture(value):
    return hasattr(value, '_fixture_function_marker')


def _level_fixtures(module):
    """Names of the fixtures a test may use to have simulator cases: those with a simulator parameter, the level
    fixtures of tests/conftest.py, and the unit's fixtures that use one of them."""
    definitions = {}
    names = set(LEVEL_FIXTURES)
    for key, value in vars(module).items():
        if not _is_fixture(value):
            continue
        marker = value._fixture_function_marker
        name = marker.name or key
        definitions[name] = set(inspect.signature(value._get_wrapped_function()).parameters)
        if any(_simulator_value(param) for param in marker.params or ()):
            names.add(name)
    grown = True
    while grown:
        before = len(names)
        names |= {name for name, used in definitions.items() if names & used}
        grown = len(names) > before
    return names


def _simulator_test(test, marks, fixtures):
    if _named(marks, 'simulator'):
        return True
    for mark in marks:
        if mark.name == 'parametrize' and len(mark.args) > 1 and any(map(_simulator_value, mark.args[1])):
            return True
    return bool(fixtures & set(inspect.signature(test).parameters))


def _launcher(run, request, name):
    """True when fixture ``name`` is a function that has launched on the core: a fixture that hands the tests a
    launcher with a cache (``run`` in tests/pbd/shape/test_pbd_local_modes.py launches every case of a group in one
    batch on the first call), whose later calls return outputs the core computed."""
    if name == 'request':
        return False
    value = request.getfixturevalue(name)       # set up already: the test has run
    code = getattr(getattr(value, '__func__', value), '__code__', None)
    return code is not None and code in run.codes


def _case(test, whole, inherited):
    """``test`` as a chip test: it passes only when a launch reached the core for it (see the module docstring)."""
    signature = inspect.signature(test)
    takes_request = 'request' in signature.parameters

    @functools.wraps(test)
    def chip_case(*args, **kwargs):
        request = kwargs['request'] if takes_request else kwargs.pop('request')
        run = active()
        assert run is not None, 'a chip test runs inside its module\'s _chip_module fixture'
        launches, idle = run.launches, run.idle
        test(*args, **kwargs)
        if run.launches > launches:
            run.cases += 1
            return
        if run.idle > idle:
            return
        if (any(run.setup.get(name) for name in request.fixturenames)
                or any(_launcher(run, request, name) for name in request.fixturenames)):
            run.cases += 1
            return
        pytest.skip(SKIP_IDLE)

    del chip_case.__wrapped__
    parameters = list(signature.parameters.values())
    if not takes_request:
        parameters.append(inspect.Parameter('request', inspect.Parameter.KEYWORD_ONLY))
    chip_case.__signature__ = signature.replace(parameters=parameters)
    chip_case.pytestmark = _plain(_marks(test)) + inherited
    chip_case.chip_rerun = {'whole': whole}
    return chip_case


def _test_class(cls, marks, fixtures, whole):
    """A subclass of ``cls`` whose simulator test methods are chip tests and whose other test methods are hidden."""
    marks = marks + _marks(cls, own=True)
    whole = whole or _named(marks, 'simulator')
    namespace = {'pytestmark': _plain(marks)}
    taken = False
    for name, method in inspect.getmembers(cls, inspect.isfunction):
        if not name.startswith('test'):
            continue
        method_marks = marks + _marks(method)
        if _simulator_test(method, method_marks, fixtures):
            namespace[name] = _case(method, whole or _named(_marks(method), 'simulator'), [])
            taken = True
        else:
            namespace[name] = None
    return type(cls.__name__, (cls,), namespace) if taken else None


def rerun(unit, *, exclude=None):
    """The names a chip test file takes from the simulator test module ``unit`` (a module or its dotted name).

    ``exclude`` maps a test name to the reason it is left out, or a case id (``'test_empty[0-2-1]'``) to the reason
    that case is skipped.
    """
    module = import_module(unit) if isinstance(unit, str) else unit
    exclude = dict(exclude or {})
    cases = {key: reason for key, reason in exclude.items() if '[' in key}
    left_out = {key: reason for key, reason in exclude.items() if '[' not in key}
    module_marks = _marks(module)
    whole = _named(module_marks, 'simulator')
    inherited = _plain(module_marks)
    fixtures = _level_fixtures(module)
    found = {key: value for key, value in vars(module).items() if _is_fixture(value)}
    taken = set()
    for name, value in vars(module).items():
        if getattr(value, '__module__', None) != module.__name__:
            continue
        if inspect.isfunction(value) and name.startswith('test'):
            marks = module_marks + _marks(value)
            if _simulator_test(value, marks, fixtures):
                taken.add(name)
                if name not in left_out:
                    found[name] = _case(value, whole or _named(_marks(value), 'simulator'), inherited)
        elif inspect.isclass(value) and name.startswith('Test'):
            chip_class = _test_class(value, module_marks, fixtures, whole)
            if chip_class is not None:
                taken.add(name)
                if name not in left_out:
                    found[name] = chip_class
    unknown = (left_out.keys() | {key.partition('[')[0] for key in cases}) - taken
    if unknown:
        raise ValueError(f'{module.__name__} has no simulator tests {sorted(unknown)}')
    if not taken:
        raise ValueError(f'{module.__name__} has no simulator test to run on the chip')
    found.update(_chip_module=_chip_module, CHIP_RERUN=module, CHIP_EXCLUDE=cases)
    return found


def _skip_reason(item):
    spec = getattr(item, 'callspec', None)
    marks = {mark.name for mark in spec.marks} if spec is not None else set()
    params = spec.params if spec is not None else {}
    reason = getattr(item.module, 'CHIP_EXCLUDE', {}).get(item.name)
    if reason:
        return reason
    if 'simulator' not in marks and marks & {'compiled', 'chip'}:
        return SKIP_COMPILED if 'compiled' in marks else SKIP_CHIP
    named = [(name, value) for name, value in params.items() if isinstance(value, str)]
    if any(value in COMPILED_VALUES for _, value in named):
        return SKIP_COMPILED
    # ``@pytest.mark.parametrize('compiled', [False, True], ids=['nki', 'trn2'])``: the level is in the case id.
    ids = {token for entry in getattr(spec, '_idlist', ()) for token in str(entry).split('-')}
    if params.get('compiled') is True or ids & COMPILED_VALUES:
        return SKIP_COMPILED
    if any(name in LEVEL_PARAMETERS and value in REFERENCE_VALUES for name, value in named):
        return SKIP_REFERENCE
    case = item.obj.chip_rerun
    if not (case['whole'] or 'simulator' in marks or any(value in SIMULATOR_VALUES for _, value in named)):
        return SKIP_HOST
    return None


def select(items):
    """Skip, before any fixture is set up, the cases of chip tests from :func:`rerun` that do not run on the chip."""
    for item in items:
        if getattr(getattr(item, 'obj', None), 'chip_rerun', None) is None:
            continue
        reason = _skip_reason(item)
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
