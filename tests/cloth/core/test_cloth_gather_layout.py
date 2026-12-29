"""The cloth gathers hand ``nisa.nc_n_gather`` a source with one free axis: the layout neuronx-cc compiles.

neuronx-cc 2.29 loads the source of a gather into the GpSimd pool buffer. For a source with one free axis of n
elements it emits loads of at most 512 elements; for a source with more free axes (rows, width) it emits one
PoolBufferLoad with the access pattern ``[min(rows x width, 512), rows]`` (each further leading axis adds its
length), and its ISA check ``valid_pool_buffer_load_element_count`` refuses a load of more than 512 elements.
The NKI simulator accepts both layouts. Until 2026-12-29 the cloth gather read a whole (rows, width) slot per
group: all 19 cloth wiring cases of the first chip run failed to compile (26, 32 and 56 rows of one column).

``pool_buffer_load`` encodes the pattern; the cases below were measured on 2026-12-29 with neuronx-cc
2.29.16866 (a kernel of one gather per source shape); the chip's 2.29.40821 refused the cloth sources the same way. The source check runs anywhere; the simulator check records the source of
every gather the cloth kernels issue in one step of the cloth wiring scenes that failed on the chip.
"""

import ast
from math import prod
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCOPE = (ROOT / 'neuron_sim' / 'cloth', ROOT / 'neuron_sim' / 'coupling' / 'cloth_rigid')
POOL_BUFFER = 512           # elements of one PoolBufferLoad (neuronx-cc 2.29 ISA check)


def pool_buffer_load(free):
    """Elements of the largest PoolBufferLoad neuronx-cc 2.29 emits for a gather source with free axes ``free``."""
    free = tuple(int(size) for size in free)
    return min(prod(free), POOL_BUFFER) * prod(free[:-1])


# (free axes of the source, compiled) with neuronx-cc 2.29
MEASURED = (((26,), True), ((512,), True), ((600,), True), ((4096,), True), ((1, 26), True), ((16, 1), True),
            ((22, 1), True), ((23, 1), False), ((25, 1), False), ((13, 2), True), ((8, 3), True), ((26, 1), False), ((16, 2), True), ((26, 2), False),
            ((26, 3), False), ((2, 26, 1), False), ((600, 1), False))


@pytest.mark.parametrize('free, compiled', MEASURED)
def test_pool_buffer_load_matches_the_compiler(free, compiled):
    assert (pool_buffer_load(free) <= POOL_BUFFER) == compiled


def _one_free_axis(node):
    """True for a subscript ``x[:, group, i, :]`` or ``x[:, group, :, i]``: one slice after the group axis."""
    if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Tuple):
        return False
    items = node.slice.elts
    return len(items) == 4 and sum(isinstance(item, ast.Slice) for item in items[2:]) == 1


def test_cloth_gather_sources_have_one_free_axis():
    problems = []
    for folder in SCOPE:
        for path in sorted(folder.rglob('*.py')):
            for node in ast.walk(ast.parse(path.read_text(), str(path))):
                if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'nc_n_gather':
                    data = {keyword.arg: keyword.value for keyword in node.keywords}.get('data')
                    if not _one_free_axis(data):
                        problems.append(f'{path.relative_to(ROOT)}:{node.lineno}: data={ast.unparse(data)}')
    assert not problems, 'a gather source with more than one free axis does not compile:\n' + '\n'.join(problems)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['cloth_mass_load', 'cloth_pressure', 'cloth_chamber_energy'])
def test_cloth_gathers_fit_the_pool_buffer_on_the_simulator(name):
    import nki.isa as nisa

    from tests.cloth.wiring import test_wiring_on_device as wiring

    sources = []
    gather = nisa.nc_n_gather

    def record(*args, **kwargs):
        sources.append(tuple(kwargs['data'].shape[1:]))
        return gather(*args, **kwargs)

    sim = wiring.simulator(wiring.recorded(name))
    with mock.patch.object(nisa, 'nc_n_gather', record):
        sim.step(1)
    assert sources, 'no gather ran'
    assert max(prod(free) for free in sources) > 22        # a source the old layout could not compile
    too_large = sorted({free for free in sources if pool_buffer_load(free) > POOL_BUFFER})
    assert not too_large, too_large
