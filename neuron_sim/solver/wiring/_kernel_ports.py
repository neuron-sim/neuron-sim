"""Launch of a port-only solver kernel (no array-level entry) from the host glue, on the Sim's device.

The PGS, TGS, NoSlip and sleep hooks run inside the host form of their solve. On ``"cpu"`` a hook calls the
NumPy reference of its operator; on ``"simulator"`` and ``"trainium"`` it builds the operator's kernel, once
per distinct set of build keywords (kept in ``BUILT`` for the life of the process), and launches it with
``ops.launch`` on the hook's arrays, environment axis first, one array per input port of the kernel.

``tiles`` returns what ``ops.launch`` returns, ``{output port: (nenv, rows, width)}`` in the kernel's
physical dtype. ``launch`` reshapes the output ports it names to ``(shape, dtype)`` (environment axis
included); ``per_env`` takes the shape of one environment and gives a port the build leaves out (a zero-size
field, an empty-capacity build) back as zeros. A kernel tile holds one environment's field in row-major
order, so the reshape restores the shape the NumPy reference returns.
"""

import numpy as np

from neuron_sim import ops

BUILT = {}
"""Built kernels by ``(operator, build keywords)``."""


def _key(value):
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, (tuple, list)):
        return tuple(_key(item) for item in value)
    return value


def kernel(name, build):
    """The kernel of ``name`` built with the keywords ``build``, built once per distinct keywords."""
    key = name, tuple(sorted((keyword, _key(value)) for keyword, value in build.items()))
    if key not in BUILT:
        BUILT[key] = ops.build(name, **build)
    return BUILT[key]


def tiles(name, build, device, **ports):
    """Launch the kernel of ``name`` built with ``build`` on its input ports, taken from ``ports`` by name."""
    built = kernel(name, build)
    names = built.reads if built.input_names is None else built.input_names
    return ops.launch(built, device=device, **{port: ports[port] for port in names})


def launch(name, device, build, ports, outputs):
    """``{port: array}`` of the output ports ``outputs`` (``{port: (shape, dtype)}``) of one launch."""
    result = tiles(name, build, device, **ports)
    return {port: np.asarray(result[port]).reshape(shape).astype(dtype, copy=False)
            for port, (shape, dtype) in outputs.items()}


def per_env(name, device, ports, outputs, **build):
    """As :func:`launch` with ``outputs`` giving ``(shape, dtype)`` of one environment; an output port the
    build leaves out comes back as zeros of that shape."""
    nenv = len(next(iter(ports.values())))
    result = tiles(name, build, device, **ports)
    return {port: (np.asarray(result[port]).reshape(nenv, *shape).astype(dtype) if port in result
                   else np.zeros((nenv, *shape), dtype))
            for port, (shape, dtype) in outputs.items()}
