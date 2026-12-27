"""hfield_box_pair_candidates: the height-field pair candidates written into their resident slots, against MuJoCo C."""

from itertools import product
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiler
from tests.support import fixtures as testing
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from tests.contact.hfield.test_hfield_convex_transition import _scene
from tests.contact.hfield.test_mesh_refresh import FIELDS, _check
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import BOX_XML, PENETRATING, SEPARATED
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _snapshot(model, geoms, width, dtype):
    quat = np.array([.94, .19, -.23, .11])
    single = (-.5, .48, .35, *(quat / np.linalg.norm(quat)))
    states = [_state(model, pose, dtype) for pose in (single, PENETRATING, SEPARATED)]
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moving = states[0]
    moving.geom_xpos[:] = (moving.geom_xpos @ rotation.T + [.25, .125, .5]).astype(dtype)
    moving.geom_xmat.reshape(-1, 3, 3)[:] = rotation @ moving.geom_xmat.reshape(-1, 3, 3)
    poses = [np.stack([getattr(state, name)[geom] for state in states]).reshape(3, 3, cols).astype(dtype)
             for geom in geoms for name, cols in [('geom_xpos', 1), ('geom_xmat', 3)]]
    records = []
    for state, ref in zip(states, testing.staged(model, states, 'mj_collision'), strict=True):
        box = geoms[1]
        vertices = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[box]
        vertices = vertices @ state.geom_xmat[box].reshape(3, 3).T + state.geom_xpos[box]
        prisms = [_prism(model, state, index) for index in range(width)]
        slots = [index for index, prism in enumerate(prisms) if _overlap(prism, vertices)]
        local = {}
        for slot, contact in zip(slots, ref.contact, strict=True):
            np.testing.assert_array_equal(contact.geom, geoms)
            points = (_parallel_candidates(prisms[slot], vertices, contact) if dtype == np.float32 else [contact.pos])
            local[slot] = [dict(cand_dist=np.asarray(contact.dist, dtype), cand_pos=point.astype(dtype),
                                cand_frame=contact.frame.astype(dtype).reshape(3, 3)) for point in points]
        records.append(local)
    single, cross, separated = map(set, records)
    assert len(single) == 1 and single.isdisjoint(cross) and len({slot // 2 for slot in cross}) > 1
    assert not separated
    return poses, records


def test_reference_pair(tmp_path):
    _pair('float64', 3, tmp_path)


@pytest.mark.parametrize('level,count', [
                                         pytest.param('nki', 1, marks=pytest.mark.simulator),
                                         pytest.param('nki', 7, marks=pytest.mark.simulator),
                                         pytest.param('nki', 129, marks=pytest.mark.simulator),
                                         pytest.param('bir', 7, marks=pytest.mark.compiled),
                                         pytest.param('bir', 129, marks=pytest.mark.compiled)])
def test_pair(level, count, tmp_path):
    _pair(level, count, tmp_path)


def _pair(level, count, tmp_path):
    dtype = np.float64 if level == 'float64' else np.float32
    root = ElementTree.fromstring(BOX_XML)
    asset = root.find('asset/hfield')
    heights = asset.attrib['elevation'].split()
    heights[10] = '1'
    asset.set('elevation', ' '.join(heights))
    asset.set('size', '1 1 .0625 .1')
    model, layout, pair, interval, terrain, hull = _scene(ElementTree.tostring(root, encoding='unicode'), dtype)
    poses, refs = _snapshot(model, layout.pair_geom[pair], len(interval), dtype)
    tag = np.arange(1, count * layout.ncand + 1, dtype=dtype).reshape(count, -1)
    seeds = (-tag, tag[..., None] + np.arange(3, dtype=dtype),
             tag[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    fields = numpy_ref = seeds
    group = (count + 127) // 128
    if level != 'float64':
        from neuron_sim.contact.hfield import hfield_box_pair_candidates as device
        from neuron_sim.runtime import conv as _conv
        from tests.support import kernel_contract_checks as _testing

        kernel = device.build(loader.put_model(model).cast(dtype), group, layout, pair)
        assert kernel.sbuf_peak <= _conv.CAPACITY

    def host_compare(got, want):
        testing.assert_fields(got, want, 'narrowphase_hfield_box', dtype=dtype)

    def kernel_compare(got, want):
        _testing.assert_kernel_fields('narrowphase_hfield_box', '*', got, want)

    for step in range(2):
        kinds = (np.arange(count) + step) % 3
        local = write_interval(layout, pair, terrain, hull, poses[0][kinds, :, 0], poses[1][kinds],
                               poses[2][kinds, :, 0], poses[3][kinds], *numpy_ref)
        numpy_ref = tuple(local[name] for name in FIELDS)
        _check(numpy_ref, seeds, interval, refs, host_compare, kinds)
        if level == 'float64':
            continue
        padded = np.arange(128 * group) % count
        args = [value[padded].reshape(shape) for value, shape in zip(
            (*[pose[kinds] for pose in poses], *fields), kernel.shapes, strict=True)]
        if level == 'nki':
            with _testing.simulator_only():
                out = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(step)
            binary, out = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
            assert Path(binary).stat().st_size
        fields = tuple(value.reshape(-1, *seed.shape[1:])[:count] for value, seed in zip(out, seeds, strict=True))
        unique = kinds != 1
        kernel_compare({name: field[unique] for name, field in zip(FIELDS, fields, strict=True)},
                       {name: field[unique] for name, field in zip(FIELDS, numpy_ref, strict=True)})
