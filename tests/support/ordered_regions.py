"""Refuse, at trace time, the control flow the trn2 compiler refuses inside ``nl.no_reorder()``.

neuronx-cc fails a kernel whose ``nl.no_reorder()`` region holds a compiled loop or branch ("no_reorder region
cannot contain dynamic loops (scf.for/scf.while) or conditionals (scf.if)"); the NKI simulator runs the same kernel
without complaint, so a simulator test passes and only the chip run finds it (``mpm_stream_step``, chip day r2,
2026-12-29). ``refuse_dynamic_control_flow()`` wraps the NKI calls while a test traces its kernels:

- ``nl.no_reorder`` counts the regions open around the current instruction;
- ``nl.fori_loop`` without ``unroll=True``, ``nl.while_loop``, and ``nl.if_else`` with a condition that is not a
  Python ``bool`` or ``int`` raise ``DynamicControlFlowInOrderedRegion`` while a region is open. Python loops, an
  unrolled ``fori_loop`` and an ``if_else`` resolved at trace time are allowed, as the compiler allows them
  (``nl.no_reorder`` docstring, nki 0.8).

Only calls made through the module attribute (``nl.fori_loop``, the form every kernel here uses) are seen; a name
imported with ``from nki.language import fori_loop`` before the patch is not. Without nki the context does nothing.
"""
from contextlib import contextmanager
from importlib.util import find_spec


class DynamicControlFlowInOrderedRegion(AssertionError):
    """A compiled loop or branch inside ``nl.no_reorder()``: the trn2 compiler refuses the kernel."""


@contextmanager
def refuse_dynamic_control_flow():
    if find_spec('nki') is None:
        yield
        return
    import nki.language as nl

    depth = [0]
    original = {name: getattr(nl, name) for name in ('no_reorder', 'fori_loop', 'while_loop', 'if_else')}

    def refuse(what):
        if depth[0]:
            raise DynamicControlFlowInOrderedRegion(
                f'{what} inside nl.no_reorder(): the trn2 compiler refuses a dynamic loop or conditional in an '
                f'ordered region; close the region before it and open one inside its body')

    @contextmanager
    def no_reorder():
        with original['no_reorder']():
            depth[0] += 1
            try:
                yield
            finally:
                depth[0] -= 1

    def fori_loop(lower, upper, body_fun, step=1, unroll=None):
        if unroll is not True:
            refuse(f'nl.fori_loop(unroll={unroll!r})')
        return original['fori_loop'](lower, upper, body_fun, step=step, unroll=unroll)

    def while_loop(init, body_fun):
        refuse('nl.while_loop')
        return original['while_loop'](init, body_fun)

    def if_else(cond, then_fn, else_fn=None):
        if not isinstance(cond, (bool, int)):
            refuse(f'nl.if_else on a {type(cond).__name__} condition')
        return original['if_else'](cond, then_fn, else_fn)

    patched = {'no_reorder': no_reorder, 'fori_loop': fori_loop, 'while_loop': while_loop, 'if_else': if_else}
    for name, value in patched.items():
        setattr(nl, name, value)
    try:
        yield
    finally:
        for name, value in original.items():
            setattr(nl, name, value)
