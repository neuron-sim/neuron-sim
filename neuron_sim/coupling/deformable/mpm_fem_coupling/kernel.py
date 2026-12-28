"""One resident grid/triangle exchange followed by PIC and advection."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.mpm.core.mpm_grid_update.static import NODE_TINY
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "mpm_fem_coupling",
    ("grid_position", "grid_mass", "grid_velocity", "face_index", "barycentric", "fem_position",
     "fem_velocity", "inv_mass", "fixed", "friction", "distance", "particle_position", "node_index",
     "weight", "particle_valid", "neighbor_valid", "dt"),
    ("boundary_position", "normal", "boundary_velocity", "boundary_inv_mass", "effective_mass",
     "grid_impulse", "grid_velocity", "fem_impulse", "fem_position", "fem_velocity", "particle_velocity",
     "particle_position"),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _inverse_norm(cx, vector, zero):
    square = emit_dot3(cx, vector, vector)
    active = cx.binary("greater", square, zero)
    safe = cx.select(active, square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary("rsqrt_exact", value), steps=0)
    result = cx.select(active, inverse, 0.)
    _release(cx, square, safe, inverse)
    return result, active


def _inverse(cx, value, active):
    return emit_recip_or(cx, value, active, 0., seed=lambda ctx, arg: ctx.binary("recip_exact", arg), steps=0)


def _boundary(cx, faces, mobility, zero):
    fields = cx.fields
    index = fields["face_index"]
    masks = []
    for number in range(len(faces)):
        lower = cx.binary("ge", index, number)
        upper = cx.binary("lt", index, number + 1)
        cx.issue("mul", lower, lower, upper)
        cx.release(upper)
        masks.append(lower)
    bound = cx.binary("ge", index, 0)
    coeff = cx.temp(*fields["barycentric"].shape)
    cx.issue("fill", coeff, coeff, 0.)
    point, wall = (cx.binary("fill", coeff, 0.) for _ in range(2))
    inverse = cx.binary("fill", zero, 0.)
    vertices = []
    ones = cx.binary("fill", zero, 1.)
    scratch = cx.temp(*zero.shape)
    for corner in range(3):
        weight = coeff.cols(corner)
        cx.issue("copy_if", weight, fields["barycentric"].cols(corner), bound)
        vertex = cx.binary("fill", coeff, 0.)
        vertices.append(vertex)
        velocity = cx.binary("fill", coeff, 0.)
        local = cx.binary("fill", zero, 0.)
        for face, mask in zip(faces, masks, strict=True):
            node = face[corner]
            for source, dest in ((fields["fem_position"], vertex), (fields["fem_velocity"], velocity),
                                 (mobility, local)):
                for axis in range(dest.shape[1]):
                    cx.issue("mul_rows", scratch, ones, source.rows(node, 1).cols(axis))
                    cx.issue("copy_if", dest.cols(axis), scratch, mask)
        for dest, source in ((point, vertex), (wall, velocity)):
            term = _scale(cx, weight, source)
            cx.issue("add", dest, dest, term)
            cx.release(term)
        cx.issue("mul", scratch, weight, weight)
        cx.issue("mul", scratch, scratch, local)
        cx.issue("add", inverse, inverse, scratch)
        _release(cx, local, velocity)
    _release(cx, scratch, ones, bound)
    for edge in vertices[1:]:
        cx.issue("sub", edge, edge, vertices[0])
    area = emit_cross(cx, vertices[1], vertices[2])
    _release(cx, *vertices)
    factor, valid = _inverse_norm(cx, area, zero)
    normal = _scale(cx, factor, area)
    _release(cx, area, factor)
    fields.update(boundary_position=point, boundary_velocity=wall, boundary_inv_mass=inverse, normal=normal)
    return coeff, masks, valid


def _exchange(cx, valid, zero):
    fields = cx.fields
    mass, normal = fields["grid_mass"], fields["normal"]
    # a node at or below the smallest normal float32 is empty (mpm_grid_update.static.held): its reciprocal is inf
    occupied = cx.binary("gt", mass, NODE_TINY)
    inverse = _inverse(cx, mass, occupied)
    cx.issue("mul", valid, valid, occupied)
    total = cx.binary("add", inverse, fields["boundary_inv_mass"])
    effective = fields["effective_mass"] = _inverse(cx, total, valid)
    cx.release(total)
    velocity = cx.binary("fill", fields["grid_velocity"], 0.)
    for axis in range(3):
        cx.issue("copy_if", velocity.cols(axis), fields["grid_velocity"].cols(axis), occupied)
    fields["grid_velocity"] = velocity
    delta = cx.binary("sub", fields["grid_position"], fields["boundary_position"])
    gap = emit_dot3(cx, delta, normal)
    outside = cx.binary("greater", gap, fields["distance"])
    relative = cx.binary("sub", velocity, fields["boundary_velocity"])
    inward = emit_dot3(cx, relative, normal)
    cx.issue("neg", inward, inward)
    hit = cx.binary("greater", inward, zero)
    cx.issue("mul", hit, hit, valid)
    cx.issue("copy_if", hit, zero, outside)
    _release(cx, occupied, delta, gap, outside, valid)
    tangent = emit_scale_add(cx, relative, inward, normal)
    cx.release(relative)
    reciprocal, moving = _inverse_norm(cx, tangent, zero)
    fraction = cx.binary("mul", fields["friction"], inward)
    cx.issue("mul", fraction, fraction, reciprocal)
    sticking = cx.binary("ge", fraction, 1.)
    cx.issue("copy_if", fraction, moving, sticking)
    _release(cx, reciprocal, moving, sticking)
    impulse = fields["grid_impulse"] = cx.binary("fill", velocity, 0.)
    for axis in range(3):
        component = cx.binary("mul", inward, normal.cols(axis))
        drag = cx.binary("mul", fraction, tangent.cols(axis))
        cx.issue("sub", component, component, drag)
        cx.issue("mul", component, component, effective)
        cx.issue("copy_if", impulse.cols(axis), component, hit)
        cx.issue("mul", component, component, inverse)
        cx.issue("add", component, velocity.cols(axis), component)
        cx.issue("copy_if", velocity.cols(axis), component, hit)
        _release(cx, component, drag)
    _release(cx, inward, fraction, tangent, hit, inverse)


def _commit(cx, faces, masks, coeff, mobility):
    fields = cx.fields
    reaction = fields["fem_impulse"] = cx.binary("fill", fields["fem_velocity"], 0.)
    loads = []
    for face, mask in zip(faces, masks, strict=True):
        for corner, node in enumerate(face):
            weight = cx.select(mask, coeff.cols(corner), 0.)
            loads.append((reaction.rows(node, 1), _scale(cx, weight, fields["grid_impulse"])))
            cx.release(weight)
    for grid in range(coeff.shape[0]):
        for dest, load in loads:
            cx.issue("sub", dest, dest, load.rows(grid, 1))
    _release(cx, coeff, *masks, *(load for _, load in loads))
    velocity = emit_scale_add(cx, fields["fem_velocity"], mobility, reaction)
    position = cx.temp(*velocity.shape)
    for axis in range(3):
        speed, point = velocity.cols(axis), position.cols(axis)
        cx.issue("copy_if", speed, fields["fem_velocity"].cols(axis), fields["fixed"])
        cx.issue("mul_rows", point, speed, fields["dt"])
        cx.issue("add", point, fields["fem_position"].cols(axis), point)
        cx.issue("copy_if", point, fields["fem_position"].cols(axis), fields["fixed"])
    fields.update(fem_position=position, fem_velocity=velocity)


def emit(cx, faces):
    fields = cx.fields
    zero = cx.binary("fill", fields["grid_mass"], 0.)
    immobile = cx.binary("fill", fields["inv_mass"], 0.)
    mobility = cx.select(fields["fixed"], immobile, fields["inv_mass"])
    cx.release(immobile)
    coeff, masks, valid = _boundary(cx, faces, mobility, zero)
    _exchange(cx, valid, zero)
    cx.release(zero)
    _commit(cx, faces, masks, coeff, mobility)
    cx.release(mobility)
    fields["particle_velocity"] = cx.temp(*fields["particle_position"].shape)
    mpm_grid_to_particle.emit(cx)
    fields.update(position=fields["particle_position"], velocity_new=fields["particle_velocity"],
                  position_next=cx.temp(*fields["particle_position"].shape))
    mpm_particle_advection.emit(cx)
    fields["particle_position"] = fields["position_next"]


def build(faces, *, ngrid, nnode, nparticle, nneighbor, G=1):
    """Specialize topology and capacities; face_index is local to each runtime grid."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
        raise ValueError("expected integer triangles")
    if any(type(size) is not int or size < 1 for size in (ngrid, nnode, nparticle, nneighbor)):
        raise ValueError("expected positive capacities")
    topology = faces.tolist()
    if any(not 0 <= node < nnode for face in topology for node in face):
        raise IndexError("face node outside FEM mesh")
    cx = _conv.Context(G)
    grid, scalar = (ngrid, 3), (ngrid, 1)
    state, node = (nnode, 3), (nnode, 1)
    stencil = (nparticle, nneighbor)
    tails = (grid, scalar, grid, scalar, grid, state, state, node, node, scalar, scalar, (nparticle, 3),
             stencil, stencil, (nparticle, 1), stencil, (1, 1))
    integers = {"face_index", "fixed", "node_index", "particle_valid", "neighbor_valid"}
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in integers else nl.float32)
    emit(cx, topology)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] += len(tails) + len(outputs)

    @nki.jit
    def kernel(grid_position, grid_mass, grid_velocity, face_index, barycentric, fem_position, fem_velocity,
               inv_mass, fixed, friction, distance, particle_position, node_index, weight, particle_valid,
               neighbor_valid, dt):
        sources = (grid_position, grid_mass, grid_velocity, face_index, barycentric, fem_position, fem_velocity,
                   inv_mass, fixed, friction, distance, particle_position, node_index, weight, particle_valid,
                   neighbor_valid, dt)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        mpm_grid_to_particle.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes)


def mpm_fem_coupling(grid_position, grid_mass, grid_velocity, faces, face_index, barycentric, fem_position,
                     fem_velocity, inv_mass, fixed, friction, distance, particle_position, node_index, weight,
                     particle_valid, neighbor_valid, dt):
    """The reference's call on the kernel: the same arguments, broadcast as the reference broadcasts them.

    Returns ``{output: array}`` with the fields of the reference's result, in float32 and the reference's shapes.
    """
    grid_mass = np.asarray(grid_mass, np.float32)
    fem_position = np.asarray(fem_position, np.float32)
    weight = np.asarray(weight, np.float32)
    nenv, ngrid = grid_mass.shape
    nnode = fem_position.shape[1]
    nparticle, nneighbor = weight.shape[1:]

    def field(value, tail, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))

    fields = dict(
        grid_position=field(grid_position, (ngrid, 3)), grid_mass=grid_mass,
        grid_velocity=field(grid_velocity, (ngrid, 3)), face_index=field(face_index, (ngrid,), np.int32),
        barycentric=field(barycentric, (ngrid, 3)), fem_position=fem_position,
        fem_velocity=field(fem_velocity, (nnode, 3)), inv_mass=field(inv_mass, (nnode,)),
        fixed=field(fixed, (nnode,), bool), friction=field(friction, (ngrid,)), distance=field(distance, (ngrid,)),
        particle_position=field(particle_position, (nparticle, 3)),
        node_index=field(node_index, (nparticle, nneighbor), np.int32), weight=weight,
        particle_valid=field(particle_valid, (nparticle,), bool),
        neighbor_valid=field(neighbor_valid, (nparticle, nneighbor), bool), dt=field(dt, ()))
    tails = {"boundary_inv_mass": (ngrid,), "effective_mass": (ngrid,), "fem_impulse": (nnode, 3),
             "particle_velocity": (nparticle, 3)}
    for name in BINDING.writes:
        if name not in fields:
            fields[name] = np.empty((nenv, *tails.get(name, (ngrid, 3))), np.float32)
    kernel = build(np.asarray(faces), ngrid=ngrid, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor)
    result = kernel.simulate(_Data(nenv, np.float32, **fields))
    return {name: getattr(result, name) for name in BINDING.writes}
