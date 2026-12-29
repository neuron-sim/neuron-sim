"""A trainium Sim whose NeuronCore launches run in the NKI simulator, on a machine without Trainium.

``trainium()`` routes ``neuron_sim.runtime.device`` to an in-memory runtime: the state is placed in host arrays
that stand for device tensors, and every launch (a step segment, a resident program leaf, a standalone operator
kernel) runs the kernel in the NKI simulator on the arrays the launch passes. Everything else is the trainium code
itself: placement, the resident batch, its tensor swaps, spare and workspace storage, ``sim.read`` and
``sim.write``, and the standalone launch (``executor._launch_on_device``: its compile cache, uploads, size checks
and downloads). The stand-in compile names the program's inputs as the chip compile does: by the tensor parameters
of the kernel function, bound to the kernel's input ports by ``device._input_ports``, so a kernel whose ports do not
name its inputs fails here as on the chip. So a test can step a ``device="trainium"`` Sim and check what the trainium path does with the
resident batch (which tensors it reads and writes) and that its results match the simulator. It is not a chip
run: the compiler and the NeuronCore are left out, and the numbers are those of the NKI simulator.

``Runtime.executed`` lists the segment of every launch on the resident batch, ``Runtime.operators`` counts the
standalone operator launches, ``Runtime.allocated`` the device allocations, ``Runtime.compiles`` every compile and
``Runtime.recompiled()`` the kernels a trainium Sim compiled again after its first step.
"""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np


class Tensor:
    """A device tensor kept in host memory; its handle is the tensor itself."""

    def __init__(self, values, name):
        self.values, self.name = values, name

    @property
    def shape(self):
        return self.values.shape

    @shape.setter
    def shape(self, value):
        self.values = self.values.reshape(value)

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def tensor_ref(self):
        return self

    def numpy(self):
        return self.values.copy()

    def write_from_numpy(self, array):
        """Overwrite the whole tensor, as the runtime's ``NrtpyTensor.write_from_numpy`` does."""
        self.values[...] = np.asarray(array).reshape(self.values.shape)


def simulate(kernel, args):
    """One launch of ``kernel`` on the arrays ``args`` in the NKI simulator."""
    import nki

    return nki.simulate(kernel.function)(*args)


def _outputs(result):
    """A launch's outputs as a tuple (a kernel with one output returns it bare)."""
    return result if isinstance(result, tuple) else (result,)


class Runtime:
    """The runtime and session calls of ``neuron_sim.runtime.device``, with launches run in the NKI simulator."""

    def __init__(self):
        self.NrtpyTensor = self
        self.executed = []
        self.operators = 0
        self.allocated = 0
        self.compiles = []
        self.step_compiles = {}

    def recompiled(self):
        """The kernels a trainium Sim compiled again in a step after its first: ``[(segment, shapes), ...]``.

        A kernel of the same segment, shapes, dtypes and ports as one compiled before (by any Sim) compiled again, a
        later step of the Sim: a build key that named a rebuilt kernel by its function object instead of its program
        compiled (and on the chip loaded) the program again on every step (``executor.program_key``). A kernel of
        new shapes (more contacts than before) compiles its own program, in any step."""
        return [(signature[0], signature[1]) for _, steps in self.step_compiles.values() for made in steps[1:]
                for signature, again in made if again]

    def from_numpy(self, array, name, core_id=0):
        return Tensor(np.array(array), name)

    def __call__(self, ref, shape, dtype, name):
        return Tensor(np.zeros(shape, dtype), name)

    def allocate_tensor(self, size, core_id, name):
        self.allocated += 1

    def tensor_write_from_pybuffer(self, ref, array, offset):
        target = ref.values.reshape(-1).view(np.uint8)
        source = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        target[offset:offset + source.size] = source

    def slice_from_tensor(self, ref, name):
        return ref

    def get_visible_neuron_core_count(self):
        return 1

    def execute(self, model_ref, inputs, outputs):
        """Run the program: its input keys in the order of the kernel's tensors, its output keys in output order."""
        kernel = model_ref.kernel
        self.executed.append(kernel.segment)
        args = [inputs[key].values.reshape(shape).astype(dtype, copy=False)
                for key, shape, dtype in zip(model_ref.inputs, kernel.shapes, kernel.dtypes, strict=True)]
        for key, value in zip(model_ref.outputs, _outputs(simulate(kernel, args)), strict=True):
            target = outputs[key].values
            target[...] = np.asarray(value).reshape(target.shape)


def _info(array):
    array = np.asarray(array)
    return SimpleNamespace(shape=array.shape, size=array.nbytes, dtype=array.dtype)


def _tensors(kernel, args):
    """The tensor parameters of the kernel function bound to ``args``, as the chip compile traces them
    (``device._compile_neff``)."""
    import sys

    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _tensor_inputs

    jit, _ = _resolve_framework_and_get_kernel_frontend(kernel.function, sys._getframe(1), *args)
    return tuple(_tensor_inputs(jit._bind_args(args, {})))


def _compile(kernel):
    """The executable of ``kernel``: its inputs keyed by the kernel function's tensor parameters and bound to the
    input ports by ``device._input_ports`` (the chip compile's check), its outputs by port name; their sizes, shapes
    and return form from one simulated launch on zeros."""
    from neuron_sim.runtime import device as _device

    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    zeros = [np.zeros(shape, dtype) for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True)]
    tensors = _tensors(kernel, zeros)
    sources = _device._input_ports(kernel, tensors)
    returned = simulate(kernel, zeros)
    result = _outputs(returned)
    executable = SimpleNamespace(
        model_ref=SimpleNamespace(kernel=kernel, inputs=tensors, outputs=tuple(writes)),
        input_tensors_info={key: _info(value) for key, value in zip(tensors, zeros, strict=True)},
        output_tensors_info={name: _info(value) for name, value in zip(writes, result, strict=True)})
    shapes = {name: np.shape(value) for name, value in zip(writes, result, strict=True)}
    return _device._Executable((executable, sources, {name: name for name in writes}), kernel, shapes,
                               isinstance(returned, tuple), sources.values())


def _compile_leaf(step, specs):
    """The executable of a resident program leaf: its ports by name, each sized as the program value it is bound to
    (``specs``), as ``resident_plan._compile`` checks them. A program that hands its leaf to the step scheduler
    (the MPM step, ``step_mpm._bind_resident``) is checked there again against the batch."""
    def ports(names):
        return {port: SimpleNamespace(shape=specs[value].stored_shape, size=specs[value].size, dtype=specs[value].dtype)
                for port, value in names.items()}

    kernel = step.kernel
    model_ref = SimpleNamespace(kernel=kernel, inputs=kernel.reads if kernel.input_names is None else kernel.input_names,
                                outputs=kernel.writes if kernel.output_names is None else kernel.output_names)
    executable = SimpleNamespace(model_ref=model_ref, input_tensors_info=ports(step.inputs),
                                 output_tensors_info=ports(step.outputs))
    return executable, {name: name for name in step.inputs}, {name: name for name in step.outputs}


def _no_toolchain(kernel, folder):
    """In place of ``device._compile_neff``: the in-memory runtime never reaches the compiler, so a run is the same
    on a machine with neuronx-cc and nrtpy installed (a chip box) as on one without."""
    raise AssertionError(f'{kernel.segment}: the simulated trainium reached the Neuron compiler')


@contextmanager
def trainium():
    """Within the block ``device="trainium"`` runs on the in-memory runtime; yields the :class:`Runtime`. Nothing
    reaches the Neuron toolchain, installed or not."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import executor, launcher
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.sim import Sim

    runtime = Runtime()
    standalone = executor._launch_on_device

    def launch(kernel, args):
        """A standalone operator launch: the trainium launch itself, its program run in the NKI simulator
        (counted in ``operators``, not in ``executed``)."""
        runtime.operators += 1
        resident = len(runtime.executed)
        try:
            return standalone(kernel, args)
        finally:
            del runtime.executed[resident:]

    def signed(kernel):
        """Record a compile of ``kernel``: its signature and whether one of that signature was compiled before."""
        signature = (kernel.segment, tuple(map(tuple, kernel.shapes)), tuple(map(np.dtype, kernel.dtypes)),
                     kernel.reads if kernel.input_names is None else kernel.input_names,
                     kernel.writes if kernel.output_names is None else kernel.output_names)
        runtime.compiles.append((signature, signature in {item for item, _ in runtime.compiles}))

    def compiled(kernel):
        signed(kernel)
        return _compile(kernel)

    def leaf(step, specs):
        signed(step.kernel)
        return _compile_leaf(step, specs)

    stepped = Sim.step

    def step(sim, *args, **kwargs):
        """Keep the compiles of each step of a trainium Sim (``Runtime.recompiled``)."""
        before = len(runtime.compiles)
        try:
            return stepped(sim, *args, **kwargs)
        finally:
            if sim._device == 'trn':
                runtime.step_compiles.setdefault(id(sim), (sim, []))[1].append(runtime.compiles[before:])

    with TemporaryDirectory() as folder, ExitStack() as stack:
        node = Path(folder) / 'neuron0'
        node.touch()
        for target, name, value in (
                (_device, '_DEVICE', node), (_device, '_runtime', lambda: (runtime, runtime)),
                (_device, 'topology', lambda: dict(lnc=1, visible=1, cores_per_chip=8)), (Sim, 'step', step),
                (_device, '_compile', compiled), (_device, '_compile_neff', _no_toolchain),
                (_resident_plan, '_compile', leaf),
                (executor, '_launch_on_device', launch), (executor, '_COMPILED', {}), (launcher, '_recorder', None)):
            stack.enter_context(mock.patch.object(target, name, value))
        yield runtime
