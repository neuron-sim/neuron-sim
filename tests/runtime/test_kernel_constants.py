"""Kernel constants go through ``runtime.conv.shared_constant``, which hands NKI a writable copy.

The trn2 trace of NKI 0.8.1 refuses ``nl.shared_constant`` of a read-only array with ``TypeError:
shared_constant(): incompatible function arguments`` (its IR builder takes the bytes as a writable buffer); the NKI
simulator copies any array and accepts it. A broadcast view (``np.broadcast_to``), a frozen model table and a
contiguous view of one are read-only. The first chip run of 2026-12-29 failed nine cloth couplings on it.

The source check runs anywhere (no NumPy, no toolchain); the others need nki: the trn2 trace runs in the NKI
frontend alone, without neuronx-cc.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'neuron_sim'
HELPER = PACKAGE / 'runtime' / 'conv.py'
CONV_NAMES = frozenset({'conv', '_conv'})


def _direct_uses(path, tree):
    """``path:line`` of each ``shared_constant`` that is not ``conv.shared_constant``: an attribute of anything
    else (``nl.shared_constant``, ``nki.language.shared_constant``) or a name imported from nki."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == 'shared_constant':
            if not (isinstance(node.value, ast.Name) and node.value.id in CONV_NAMES):
                found.append(f'{path}:{node.lineno}: {ast.unparse(node)}')
        elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith('nki'):
            found.extend(f'{path}:{node.lineno}: from {node.module} import {alias.name}'
                         for alias in node.names if alias.name == 'shared_constant')
    return found


def test_kernels_embed_constants_through_conv():
    problems = []
    for path in sorted(PACKAGE.rglob('*.py')):
        if path == HELPER:
            continue
        problems += _direct_uses(path.relative_to(ROOT), ast.parse(path.read_text(), str(path)))
    assert not problems, 'use runtime.conv.shared_constant (a writable copy):\n' + '\n'.join(problems)


def test_the_source_check_sees_a_direct_use():
    source = ('import nki.language as nl\nfrom nki.language import shared_constant\n'
              'def k(conv):\n    nl.shared_constant(a)\n    conv.shared_constant(a)\n')
    assert [line.split(': ')[1] for line in _direct_uses('k.py', ast.parse(source))] == [
        'from nki.language import shared_constant', 'nl.shared_constant']


def _read_only_cases():
    table = np.arange(12, dtype=np.float32).reshape(3, 4) * np.float32(0.1)
    frozen = table.copy()
    frozen.flags.writeable = False
    return dict(frozen=frozen, view=frozen.reshape(1, 1, -1, 1), broadcast=np.broadcast_to(table[:1], (1, 3, 4)),
                column=table[:, 1], integers=np.broadcast_to(np.arange(5, dtype=np.int32), (1, 5)))


@pytest.mark.simulator
@pytest.mark.parametrize('case', sorted(_read_only_cases()))
def test_constant_array_is_a_writable_copy_of_the_same_bits(case):
    from neuron_sim.runtime import conv

    values = _read_only_cases()[case]
    result = conv.constant_array(values)
    assert result.flags.writeable and result.flags.owndata and result.flags.c_contiguous
    assert result.dtype == values.dtype and result.shape == values.shape
    assert result.tobytes() == np.ascontiguousarray(values).tobytes()


def _constant_kernel(values, direct):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv

    shape = (128, int(np.prod(values.shape)))

    @nki.jit
    def kernel(scale):
        table = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        source = nl.shared_constant(values) if direct else conv.shared_constant(values)
        nisa.dma_copy(dst=table, src=source.reshape((1, shape[1])).broadcast(0, shape[0]))
        factor = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=factor, src=scale)
        nisa.tensor_tensor(dst=table, data1=table, data2=factor, op=nl.multiply)
        out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=table)
        return out

    return kernel, shape


def _trace_for_trn2(kernel, **inputs):
    """The NKI frontend's trn2 trace (what a chip compile runs before neuronx-cc), without neuronx-cc."""
    from nki.compiler.driver import nki_ir_context
    from nki.compiler.frontend import TracerFrontend

    with nki_ir_context() as context:
        TracerFrontend().compile(context, kernel, inputs=inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['frozen', 'view', 'broadcast'])
def test_read_only_constant_traces_for_trn2_through_conv(case):
    import nki

    values = _read_only_cases()[case]
    kernel, shape = _constant_kernel(values, direct=False)
    scale = np.full(shape, 2., np.float32)
    _trace_for_trn2(kernel, scale=scale)
    expected = np.broadcast_to(np.ascontiguousarray(values).reshape(1, -1), shape) * np.float32(2.)
    assert np.array_equal(nki.simulate(kernel)(scale), expected)


@pytest.mark.simulator
def test_direct_read_only_constant_fails_the_trn2_trace_but_not_the_simulator():
    """What the source check guards against: the simulator runs it, the trn2 trace refuses it. (NKI copies a
    view that is not contiguous, such as a broadcast to more elements, and that copy is writable.)"""
    import nki

    values = _read_only_cases()['view']
    kernel, shape = _constant_kernel(values, direct=True)
    scale = np.ones(shape, np.float32)
    assert np.array_equal(nki.simulate(kernel)(scale), np.broadcast_to(values.reshape(1, -1), shape))
    try:
        _trace_for_trn2(kernel, scale=scale)
    except TypeError as error:
        assert 'shared_constant' in str(error)
    else:
        pytest.skip('this nki traces a read-only constant for trn2: conv.shared_constant copies it all the same')
