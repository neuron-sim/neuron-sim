# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched prism SAT; batched witness recovery; resident pose selection and pair refresh.
"""Rebuild one tetrahedron's uncompressed terrain interval from full world pose tables."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.hfield import hfield_mesh_refresh as _hfield_mesh_refresh
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding, GeomType

OPERATOR = Operator(
    name="hfield_tetra_pair_candidates",
    summary="Uncompressed terrain candidate interval of one height-field/tetrahedron pair from world pose tables.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_CANDIDATES = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('_hfield_tetra_pair_candidates', ('geom_xpos', 'geom_xmat', *_CANDIDATES), _CANDIDATES)


def emit(cx, layout, pair, terrain, hull, geom_xpos, geom_xmat, cand_dist, cand_pos, cand_frame):
    """Borrow resident tables. Invoke the returned emitter at this point in the caller's schedule."""
    if not 0 <= pair < layout.npair:
        raise ValueError('invalid pair index')
    poses = []
    begin = len(cx.ops)
    for geom in layout.pair_geom[pair]:
        for table, width in ((geom_xpos, 1), (geom_xmat, 3)):
            selected = table.rows(int(geom), 1)
            pose = cx.temp(3, width)
            for axis in range(3):
                cx.issue('copy', pose.rows(axis, 1), selected.cols(axis * width, width))
            poses.append(pose)
    select_ops = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    refresh = _hfield_mesh_refresh.emit(cx, layout, pair, terrain, hull, poses, (cand_dist, cand_pos, cand_frame))
    for pose in poses:
        cx.release(pose)

    def candidates(slots):
        _conv.execute_ops(slots, select_ops)
        refresh(slots)

    return candidates


def _build(group, ngeom, layout, pair, terrain, hull):
    cx = _conv.Context(group)
    fields = [cx.temp(ngeom, width) for width in (3, 9)] + [cx.temp(layout.ncand, width) for width in (1, 3, 9)]
    candidates = emit(cx, layout, pair, terrain, hull, *fields)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    inputs = tuple(tile.slot for tile in fields)

    @nki.jit
    def kernel(geom_xpos, geom_xmat, cand_dist, cand_pos, cand_frame):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((geom_xpos, geom_xmat, cand_dist, cand_pos, cand_frame)):
            nisa.dma_copy(dst=slots[index], src=field)
        candidates(slots)
        outputs = []
        for index in inputs[2:]:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += 8
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:5])


def build(m, G=1, layout=None, pair=0):
    """Specialize on geometry and the reserved interval, never on poses or contact data."""
    standalone = layout is None
    layout = make_contact_layout(m) if standalone else layout
    if not 0 <= pair < layout.npair:
        raise ValueError('invalid pair index')
    ground, mesh = layout.pair_geom[pair]
    if tuple(m.geom_type[[ground, mesh]]) != (GeomType.HFIELD, GeomType.MESH):
        raise ValueError('expected a heightfield/mesh pair')
    assets = make_convex(m)
    terrain = assets.hfields[m.geom_dataid[ground]]
    hull_id = assets.geom_convex[mesh]
    if hull_id < 0:
        raise ValueError('mesh has no hull')
    rows, cols = terrain.hfield_data.shape
    width = 2 * (rows - 1) * (cols - 1)
    key = (*sorted((ground, mesh)), layout.pair_dim[pair])
    if standalone and layout.npair == 1:
        layout = replace(layout, candidates={key: ((pair, 0, width),)}, ncand=width)
    interval = next((entry[1:] for entry in layout.candidates[key] if entry[0] == pair), None)
    if interval is None or interval[1] != width:
        raise ValueError('expected one candidate slot per terrain prism')
    return m.cache((__name__, G, pair, int(ground), int(mesh), interval, layout.ncand),
                   lambda: _build(G, m.ngeom, layout, pair, terrain, assets.hulls[hull_id]))
