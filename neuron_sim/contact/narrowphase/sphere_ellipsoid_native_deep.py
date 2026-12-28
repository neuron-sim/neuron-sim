# Copyright 2024 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched simplices and horizons; batched support maps.
"""Native deep contact for one sphere–ellipsoid pair, at zero margin."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.capsule_ellipsoid_pair import _epa, _gjk, _Work
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="sphere_ellipsoid_native_deep",
    summary="Native deep contact for one sphere inside or touching an ellipsoid, at zero margin.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('sphere_ellipsoid_native_deep', ('sphere_pos', 'radius', 'ellipsoid_pos', 'mat', 'size'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))


def emit(cx, sphere_pos, radius, ellipsoid_pos, mat, size, *, ccd_iterations=35, ccd_tolerance=1e-6,
         interior=None):
    """Borrow one resident pair row; lower the resulting Context with execute_ops.

    A zero half-length capsule in ellipsoid axes has support radius * direction.
    Only full-radius GJK and EPA run; the point query and shallow path are absent.

    ``interior`` is an optional borrowed float 0/1 [1,1] tile that names the lanes to report, like the
    ``interior`` mask of the reference ``sphere_ellipsoid_epa``. By default a lane is reported when its
    center is strictly inside the ellipsoid. The candidate emitter passes the lanes that the shallow query
    does not cover: those inside, and those within ``ccd_tolerance`` outside the surface.
    """
    work = _Work(cx)
    center = work.op('sub', ellipsoid_pos, sphere_pos)
    local = work.own(_math.emit_mat_t_vec(cx, mat, center))
    if interior is None:
        scaled = work.own(emit_div(cx, local, size))
        inside = work.op('lt', work.own(_math.emit_dot3(cx, scaled, scaled)), 1.)
    elif interior.shape != (1, 1):
        raise ValueError('expected one interior flag per pair row')
    else:
        inside = interior
    identity = work.table((1, 0, 0, 0, 1, 0, 0, 0, 1))
    dimensions = work.own(_math._join(cx, radius, work.constant(0.)))
    work.keep(local, inside, identity, dimensions)
    poses = local, identity, dimensions, identity, size
    simplex, count = _gjk(cx, poses, ccd_tolerance, ccd_iterations)
    witness = _epa(cx, poses, simplex, count, ccd_tolerance, min(ccd_iterations, 1000))
    _math._release(cx, *simplex, count)
    work.keep(inside)
    direction = work.own(_math._join(cx, *witness[:3]))
    offset = work.own(_math._join(cx, *witness[3:6]))
    normal = work.own(_math.emit_mat_vec(cx, mat, direction))
    midpoint = work.own(_math.emit_mat_vec(cx, mat, offset))
    cx.issue('add', midpoint, midpoint, sphere_pos)
    distance = work.op('neg', witness[6])
    _math._release(cx, *witness)
    frame = work.own(_frame(cx, normal))
    valid = work.op('mul', inside, work.op('lt', distance, 0.))
    active = work.temp(1, 1, nl.int32)
    cx.issue('copy', active, valid)
    outputs = (active, *(work.choose(valid, field, 0.) for field in (distance, midpoint, frame)))
    work.keep(*outputs)
    return outputs


def build(m=None, G=1):
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, width) for width in (3, 1, 3, 9, 3))
    options = {} if m is None else dict(ccd_iterations=int(m.opt.ccd_iterations),
                                        ccd_tolerance=float(m.opt.ccd_tolerance))
    ports = tuple(tile.slot for tile in emit(cx, *inputs, **options))
    ops, shapes, types = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)

    @nki.jit
    def kernel(sphere_pos, radius, ellipsoid_pos, mat, size):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, field in enumerate((sphere_pos, radius, ellipsoid_pos, mat, size)):
            nisa.dma_copy(dst=slots[idx], src=field)
        execute_ops(slots, ops)
        results = []
        for port in ports:
            field = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[port])
            results.append(field)
        return tuple(results)

    cx.instructions['DMA'] += len(inputs) + len(ports)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)])
