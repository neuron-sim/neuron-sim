"""Read static analytic geometry from self-contained USDA 1.0 text."""

import math
import re
from dataclasses import dataclass

from neuron_sim.io.usd_geometry.usda_mesh import _NUMBER, _TOKEN
from neuron_sim.ops.operator import Operator
from neuron_sim.types import GeomType

OPERATOR = Operator(
    name="usd_analytic_shapes",
    summary="Read spheres, boxes, capsules and cylinders with composed scale and translation from USDA text.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdAnalyticShape", "parse_usda_analytic_shapes"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class UsdAnalyticShape:
    """Local geometry in metres, with MuJoCo size slots and the USD axis.

    Boxes use three half-extents. Round shapes use radius, half-height, 0;
    sphere half-height is 0 and capsule height excludes both hemispheres.
    Position is relative to the rigid body, or the stage for static geometry.
    """

    path: str
    body_path: str | None
    geom_type: GeomType
    geom_size: tuple[float, float, float]
    geom_pos: tuple[float, float, float]
    axis: str | None
    collision_enabled: bool


_TYPES = {'Sphere': GeomType.SPHERE, 'Cube': GeomType.BOX, 'Capsule': GeomType.CAPSULE, 'Cylinder': GeomType.CYLINDER}
_DIMENSIONS = {
    'Sphere': {'radius'}, 'Cube': {'size'}, 'Capsule': {'radius', 'height'}, 'Cylinder': {'radius', 'height'},
}
_SCALE = 'xformOp:scale'
_TRANSLATE = 'xformOp:translate'
_ZERO = (0., 0., 0.)


def _shape(path, body, kind, fields, scale, pos):
    axis = None
    if kind == 'Cube':
        size = tuple(fields.get('size', 2.) * factor / 2 for factor in scale)
    else:
        capsule = kind == 'Capsule'
        half_height = 0.
        radial = scale
        if kind != 'Sphere':
            axis = fields.get('axis', 'Z')
            index = 'XYZ'.index(axis)
            half_height = fields.get('height', 1. if capsule else 2.) * scale[index] / 2
            if not capsule:
                radial = scale[:index] + scale[index + 1:]
        if min(radial) != max(radial):
            raise NotImplementedError(f'{path}: {_SCALE} {scale} cannot preserve {kind} with axis {axis}')
        size = (fields.get('radius', .5 if capsule else 1.) * radial[0], half_height, 0.)
    active = {'Cube': 3, 'Sphere': 1}.get(kind, 2)
    if not all(math.isfinite(value) and value > 0 for value in size[:active]):
        raise ValueError(f'{path}: invalid converted {kind} dimensions')
    enabled = fields.get('physics:collisionEnabled', 'PhysicsCollisionAPI' in fields.get('apiSchemas', ()))
    return UsdAnalyticShape(path, body, _TYPES[kind], size, pos, axis, enabled)


def _transform(path, fields, scale, pos):
    order = fields.get('xformOpOrder', ())
    if len(set(order)) != len(order) or set(order) != fields.keys() & {_SCALE, _TRANSLATE}:
        raise NotImplementedError(f'{path}: inconsistent or unsupported xformOpOrder {order}')
    for op in order:
        if op == _SCALE:
            scale = tuple(factor * value for factor, value in zip(scale, fields[op], strict=True))
        else:
            pos = tuple(origin + factor * value for origin, factor, value in zip(pos, scale, fields[op], strict=True))
    if min(scale) <= 0 or not all(map(math.isfinite, scale + pos)):
        raise ValueError(f'{path}: invalid composed transform')
    return scale, pos


class _Reader:
    def __init__(self, text):
        tokens = (match.group() for match in _TOKEN.finditer(text))
        self.tokens = (token for token in tokens if not token.isspace() and not token.startswith(('#', '//')))
        self.current = next(self.tokens, '')
        self.path = '/'
        self.prims = {}

    def take(self, expected=None):
        token = self.current
        if not token or (expected is not None and token != expected):
            raise ValueError(f'{self.path}: expected {expected or "token"}, got {token or "end of input"}')
        self.current = next(self.tokens, '')
        return token

    def string(self, field):
        token = self.take()
        if not token.startswith('"') or len(token) < 2:
            raise ValueError(f'{self.path}: expected quoted {field}, got {token}')
        return token[1:-1]

    def strings(self, field):
        self.take('[')
        names = []
        while self.current != ']':
            names.append(self.string(field))
            if self.current != ']':
                self.take(',')
        self.take(']')
        return names

    def number(self, field):
        token = self.take()
        if not _NUMBER.fullmatch(token) or not math.isfinite(value := float(token)):
            raise ValueError(f'{self.path}: invalid {field}: {token}')
        if field != _TRANSLATE and value <= 0:
            raise ValueError(f'{self.path}: {field} must be positive, got {token}')
        return value

    def metadata(self, stage=False):
        fields = {}
        if self.current != '(':
            return fields
        self.take('(')
        while self.current != ')':
            if not stage and self.current in ('prepend', 'append'):
                self.take()
            key = self.take()
            if key in fields:
                raise ValueError(f'{self.path}: duplicate {key}')
            self.take('=')
            if stage and key == 'metersPerUnit':
                fields[key] = self.number(key)
            elif stage and key in ('upAxis', 'defaultPrim'):
                fields[key] = self.string(key)
                if key == 'upAxis' and fields[key] not in ('Y', 'Z'):
                    raise ValueError(f'/: invalid upAxis {fields[key]}')
            elif not stage and key == 'apiSchemas':
                fields[key] = self.strings(key)
                unknown = set(fields[key]) - {'PhysicsRigidBodyAPI', 'PhysicsCollisionAPI'}
                if unknown:
                    raise NotImplementedError(f'{self.path}: unsupported apiSchemas {sorted(unknown)}')
            else:
                raise NotImplementedError(f'{self.path}: unsupported metadata {key}')
            if self.current == ';':
                self.take()
        self.take(')')
        return fields

    def attribute(self, kind, fields):
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        if self.current == '[':
            self.take('[')
            self.take(']')
            dtype += '[]'
        key = self.take()
        if key in fields:
            raise ValueError(f'{self.path}: duplicate {key}')
        self.take('=')
        if key in _DIMENSIONS.get(kind, ()):
            if dtype not in ('float', 'double'):
                raise ValueError(f'{self.path}: invalid type {dtype} for {key}')
            fields[key] = self.number(key)
        elif key == 'axis' and kind in ('Capsule', 'Cylinder') and dtype == 'token':
            axis = self.string(key)
            if axis not in ('X', 'Y', 'Z'):
                raise ValueError(f'{self.path}: invalid axis {axis}')
            fields[key] = axis
        elif key in ('physics:collisionEnabled', 'physics:rigidBodyEnabled') and dtype == 'bool':
            value = self.take()
            if value not in ('true', 'false', '0', '1'):
                raise ValueError(f'{self.path}: invalid {key}: {value}')
            fields[key] = value in ('true', '1')
        elif kind != 'Scope' and key == 'xformOpOrder' and dtype == 'token[]':
            fields[key] = self.strings(key)
        elif kind != 'Scope' and key in (_SCALE, _TRANSLATE) and dtype in ('float3', 'double3'):
            self.take('(')
            values = [self.number(key)]
            for _ in range(2):
                self.take(',')
                values.append(self.number(key))
            self.take(')')
            fields[key] = values
        else:
            raise NotImplementedError(f'{self.path}: unsupported {kind} property {dtype} {key}')
        if self.current == ';':
            self.take()

    def prim(self, parent):
        self.take('def')
        kind = self.take()
        name = self.string('prim name')
        if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', name):
            raise ValueError(f'{self.path}: invalid prim name {name!r}')
        path = self.path = f'{parent}/{name}'
        if path in self.prims:
            raise ValueError(f'{path}: duplicate prim')
        if kind not in _TYPES and kind not in ('Xform', 'Scope'):
            raise NotImplementedError(f'{path}: unsupported prim {kind}')
        fields = self.metadata()
        schemas = fields.get('apiSchemas', ())
        if kind == 'Scope' and schemas:
            raise NotImplementedError(f'{path}: unsupported Scope apiSchemas {schemas}')
        self.prims[path] = (parent, kind, fields)
        self.take('{')
        while self.current and self.current != '}':
            if self.current == 'def':
                self.prim(path)
            else:
                self.attribute(kind, fields)
        self.take('}')
        if kind not in _TYPES and ('PhysicsCollisionAPI' in schemas or 'physics:collisionEnabled' in fields):
            raise NotImplementedError(f'{path}: collision on a {kind} container is unsupported')
        if kind == 'Scope' and 'physics:rigidBodyEnabled' in fields:
            raise NotImplementedError(f'{path}: rigid body on a Scope is unsupported')
        self.path = parent or '/'


def parse_usda_analytic_shapes(text: str) -> list[UsdAnalyticShape]:
    """Return all shapes in declaration order, including disabled and visual prims.

    The stage defaults to centimetres. Only ordered translations and positive
    scales are supported. Collision defaults on only with PhysicsCollisionAPI;
    an explicit collisionEnabled overrides it. The nearest enabled rigid body
    owns each shape. Invalid data raises ValueError, unsupported USD features
    raise NotImplementedError. No composition, file access or axis remapping.
    """
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    reader = _Reader(text[header.end():])
    units = reader.metadata(stage=True).get('metersPerUnit', .01)
    while reader.current:
        reader.prim('')
    frames = {'': (None, (units,) * 3, _ZERO)}
    shapes = []
    for path, (parent, kind, fields) in reader.prims.items():
        body, scale, pos = frames[parent]
        scale, pos = _transform(path, fields, scale, pos)
        if fields.get('physics:rigidBodyEnabled', 'PhysicsRigidBodyAPI' in fields.get('apiSchemas', ())):
            body, pos = path, _ZERO
        frames[path] = body, scale, pos
        if kind in _TYPES:
            shapes.append(_shape(path, body, kind, fields, scale, pos))
    return shapes
