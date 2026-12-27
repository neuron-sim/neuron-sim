"""Local polygon topology for the static USDA subset."""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry import usda_mesh
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_mesh_topology",
    summary="Read static USDA mesh polygons and triangulate simple planar faces with face mapping.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdMeshTopology", "parse_usd_mesh_topology"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, eq=False)
class UsdMeshTopology(usda_mesh.UsdaMesh):
    face_vertex_counts: np.ndarray
    face_vertex_indices: np.ndarray
    orientation: str
    triangle_to_face: np.ndarray


def _turn(start, end, point):
    edge = end - start
    offset = point - start
    return edge[0] * offset[1] - edge[1] * offset[0]


def _same_side(start, end, first, second):
    left = _turn(start, end, first)
    right = _turn(start, end, second)
    return (left > 0 and right > 0) or (left < 0 and right < 0)


def _check_boundary(vertices):
    size = len(vertices)
    if len(set(map(tuple, vertices))) != size:
        raise ValueError('repeated vertex')
    ends = np.roll(vertices, -1, axis=0)
    for index, (start, end) in enumerate(zip(vertices, ends, strict=True)):
        previous = vertices[index - 1]
        if _turn(previous, start, end) == 0 and (previous - start) @ (end - start) > 0:
            raise ValueError('overlapping adjacent edges')
    low, high = np.minimum(vertices, ends), np.maximum(vertices, ends)
    for index, (start, end) in enumerate(zip(vertices, ends, strict=True)):
        overlap = ((low <= high[index]) & (high >= low[index])).all(axis=1)
        for other in np.flatnonzero(overlap):
            if other <= index + 1 or (index == 0 and other == size - 1):
                continue
            first, second = vertices[other], ends[other]
            if not _same_side(start, end, first, second) and not _same_side(first, second, start, end):
                raise ValueError('self-intersecting face')


def _triangulate(points, face):
    local = points[face]
    exponent = np.frexp(np.abs(local).max(axis=0))[1]
    local = np.ldexp(local, -exponent)
    local -= local[0].copy()
    normal = np.cross(local, np.roll(local, -1, axis=0)).sum(axis=0)
    axis = np.argmax(np.abs(normal))
    if normal[axis] == 0:
        raise ValueError('zero area')
    if len(face) == 3:
        return [face]
    distance = np.abs(local @ (normal / abs(normal[axis])))
    if distance.max() > 16 * np.finfo(np.float32).eps * np.abs(local).max():
        raise ValueError('non-planar face')
    vertices = local[:, [(axis + 1) % 3, (axis + 2) % 3]]
    _check_boundary(vertices)
    sign = np.sign(normal[axis])
    ring = list(range(len(face)))
    triangles = []
    while len(ring) > 3:
        for position, middle in enumerate(ring):
            before, after = ring[position - 1], ring[(position + 1) % len(ring)]
            start, tip, end = vertices[[before, middle, after]]
            if sign * _turn(start, tip, end) <= 0:
                continue
            if any(
                sign * _turn(end, start, vertices[other]) >= 0
                and sign * _turn(start, tip, vertices[other]) >= 0
                and sign * _turn(tip, end, vertices[other]) >= 0
                for other in ring if other not in (before, middle, after)
            ):
                continue
            triangles.append([face[before], face[middle], face[after]])
            ring.pop(position)
            break
        else:
            raise ValueError('no valid ear')
    if sign * _turn(*vertices[ring]) <= 0:
        raise ValueError('degenerate final triangle')
    triangles.append([face[index] for index in ring])
    return triangles


def _convert(path, fields):
    missing = usda_mesh._FIELDS.keys() - fields.keys()
    if missing:
        raise ValueError(f'{path}: missing {sorted(missing)}')
    with np.errstate(over='ignore'):
        points = np.asarray(fields['points'], dtype=np.float32).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError(f'{path}: points must be finite in float32')
    counts, indices = fields['faceVertexCounts'], fields['faceVertexIndices']
    if any(width < 3 for width in counts) or sum(counts) != len(indices):
        raise ValueError(f'{path}: invalid faceVertexCounts or faceVertexIndices length')
    if any(index < 0 or index >= len(points) for index in indices):
        raise ValueError(f'{path}: faceVertexIndices out of range')
    orientation = fields.get('orientation', 'rightHanded')
    triangles, sources = [], []
    offset = 0
    for number, width in enumerate(counts):
        try:
            pieces = _triangulate(points, indices[offset:offset + width])
        except ValueError as error:
            raise ValueError(f'{path} face {number}: {error}') from error
        triangles.extend(pieces)
        sources.extend([number] * len(pieces))
        offset += width
    triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    if orientation == 'leftHanded':
        triangles[:, [1, 2]] = triangles[:, [2, 1]]
    return UsdMeshTopology(
        path.rsplit('/', 1)[1], path, points, triangles, np.asarray(counts, dtype=np.int32),
        np.asarray(indices, dtype=np.int32), orientation, np.asarray(sources, dtype=np.int32),
    )


class _TopologyParser(usda_mesh._Parser):
    def property(self, fields):
        if self.current == 'uniform':
            self.take()
        if self.current != 'token':
            if self.current == 'uniform':
                raise ValueError('duplicate uniform qualifier')
            return super().property(fields)
        self.take('token')
        self.take('orientation')
        self.take('=')
        value = self.take()
        if 'orientation' in fields or value not in ('"rightHanded"', '"leftHanded"'):
            raise ValueError('invalid or duplicate orientation')
        fields['orientation'] = value[1:-1]
        if self.current == ';':
            self.take()

    def scope(self, path='', fields=None):
        children = set()
        while self.current and self.current != '}':
            if self.current != 'def' and fields is not None:
                self.property(fields)
                continue
            self.take('def')
            kind = self.take()
            if kind not in ('Scope', 'Mesh', 'Xform'):
                raise NotImplementedError(f'unsupported USDA prim: {kind}')
            quoted = self.take()
            if not re.fullmatch(r'"[A-Za-z_][A-Za-z_0-9]*"', quoted) or quoted in children:
                raise ValueError(f'invalid or duplicate prim name: {quoted}')
            children.add(quoted)
            child = f'{path}/{quoted[1:-1]}'
            self.take('{')
            attributes = None
            if kind == 'Mesh':
                attributes = {}
                self.meshes.append((child, attributes))
            self.scope(child, attributes)
            self.take('}')


def parse_usd_mesh_topology(text: str) -> list[UsdMeshTopology]:
    """Read static USDA meshes in declaration order, without applying transforms.

    Original local point3f and face arrays are retained. Triangles use right-handed
    winding (swap the last two indices for leftHanded); triangle_to_face stores
    zero-based source face numbers. Empty topology is valid, individual faces
    must be simple planar polygons. Invalid input fails the entire call.
    """
    if isinstance(text, bytes | bytearray | memoryview):
        raise NotImplementedError('binary USD is unsupported')
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    if '\0' in text or text.lstrip().startswith('PXR-USDC'):
        raise NotImplementedError('binary USD is unsupported')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    parser = _TopologyParser(text[header.end():])
    parser.scope()
    if parser.current:
        raise ValueError('unexpected closing brace')
    return [_convert(path, fields) for path, fields in parser.meshes]
