"""hfield_tetra_pair_candidates: the height-field pair candidates written into their resident slots, against MuJoCo C."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots
from tests.contact.hfield.test_hfield_convex_transition import _scene
from tests.contact.hfield.test_mesh_refresh import FIELDS, SEGMENT, _check
from tests.contact.hfield.test_hfield_mesh_pair_slots import _state, _tilted
from tests.support.cases.hfield_convex_c_cases import PENETRATING, SEPARATED, TETRA_XML
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism
from tests.support import compiled as compiler


def _snapshot(model, geoms, width, poses, dtype):
    states = [_state(model, pose, dtype) for pose in poses]
    rotation = np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]])
    moving = states[0]
    moving.geom_xmat[:] = (rotation @ moving.geom_xmat.reshape(-1, 3, 3)).reshape(-1, 9).astype(dtype)
    moving.geom_xpos[:] = (moving.geom_xpos @ rotation.T + [.125, -.25, .5]).astype(dtype)
    xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
    xmat = np.stack([state.geom_xmat for state in states]).reshape(len(states), -1, 3, 3).astype(dtype)
    refs = []
    for state in testing.staged(model, states, 'mj_collision'):
        mesh = geoms[1]
        solid = model.mesh_vert.astype(np.float64) @ state.geom_xmat[mesh].reshape(3, 3).T + state.geom_xpos[mesh]
        prisms = [_prism(model, state, slot) for slot in range(width)]
        active = [slot for slot, prism in enumerate(prisms) if _overlap(prism, solid)]
        records = {}
        for slot, contact in zip(active, state.contact, strict=True):
            np.testing.assert_array_equal(contact.geom, geoms)
            points = _parallel_candidates(prisms[slot], solid, contact) if dtype == np.float32 else [contact.pos]
            records[slot] = [dict(cand_dist=np.asarray(contact.dist, dtype), cand_pos=point.astype(dtype),
                                  cand_frame=contact.frame.astype(dtype).reshape(3, 3)) for point in points]
        refs.append(records)
    return xpos, xmat, refs


FRAMES = ((_tilted(0.), _tilted(0.), PENETRATING), (_tilted(.01), _tilted(.24), SEPARATED))


def test_reference_pair_candidates(tmp_path):
    _pair_candidates('float64', 3, tmp_path)


@pytest.mark.parametrize('level,count', [
                                         pytest.param('nki', 1, marks=pytest.mark.simulator),
                                         pytest.param('nki', 7, marks=pytest.mark.simulator),
                                         pytest.param('nki', 129, marks=pytest.mark.simulator),
                                         pytest.param('bir', 1, marks=pytest.mark.compiled),
                                         pytest.param('bir', 7, marks=pytest.mark.compiled),
                                         pytest.param('bir', 129, marks=pytest.mark.compiled)])
def test_pair_candidates(level, count, tmp_path):
    _pair_candidates(level, count, tmp_path)


def _pair_candidates(level, count, tmp_path):
    dtype = np.float64 if level == 'float64' else np.float32
    model, layout, pair, interval, terrain, hull = _scene(TETRA_XML, dtype)
    lanes = np.arange(count) % 3
    tags = np.arange(1, count * layout.ncand + 1, dtype=dtype).reshape(count, -1)
    seeds = (-tags, tags[..., None] + np.arange(3, dtype=dtype),
             tags[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    fields = numpy_ref = seeds
    group = (count + 127) // 128
    if level != 'float64':
        from neuron_sim.contact.hfield import hfield_tetra_pair_candidates as device
        from neuron_sim.runtime import conv as _conv
        from tests.support import kernel_contract_checks as _testing

        kernel = device.build(loader.put_model(model).cast(dtype), group, layout, pair)
        assert kernel.sbuf_peak <= _conv.CAPACITY
    for step, poses in enumerate(FRAMES):
        xpos, xmat, refs = _snapshot(model, layout.pair_geom[pair], len(interval), poses, dtype)
        assert set(refs[0]) == {19} and set(refs[1]) == {20 if step else 19}
        assert (not refs[2]) if step else len(refs[2]) > 1
        xpos, xmat = xpos[lanes], xmat[lanes]
        updated = pair_slots(layout, pair, terrain, hull, xpos, xmat, *numpy_ref)
        numpy_ref = tuple(updated[name] for name in FIELDS)
        _check(numpy_ref, seeds, interval, refs, lambda got, want: testing.assert_fields(got, want, SEGMENT, dtype=dtype),
               lanes)
        if level == 'float64':
            continue

        padded = np.arange(128 * group) % count
        args = [value[padded].reshape(shape) for value, shape in zip((xpos, xmat, *fields), kernel.shapes, strict=True)]
        if level == 'nki':
            with _testing.simulator_only():
                out = kernel.simulate_batch(*args)
        else:
            binary, out = compiler.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                                artifacts_dir=str(tmp_path / str(step)))
            assert Path(binary).stat().st_size > 0
        fields = tuple(value.reshape(-1, *seed.shape[1:])[:count] for value, seed in zip(out, seeds, strict=True))

        def compare(got, want):
            _testing.assert_kernel_fields(SEGMENT, '*', got, want)

        unique = np.zeros_like(tags, dtype=bool)
        unique[:, interval] = (lanes != 2)[:, None] & (numpy_ref[0][:, interval] < 0)
        compare({name: value[unique] for name, value in zip(FIELDS, fields, strict=True)},
                {name: value[unique] for name, value in zip(FIELDS, numpy_ref, strict=True)})
