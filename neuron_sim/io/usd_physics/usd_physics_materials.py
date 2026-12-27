"""Static physics materials for the self-contained USDA triangle subset."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.io.usd_geometry import usda_mesh
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_physics_materials",
    summary="Read USDA physics material coefficients and the material bound to each mesh.",
    reference=(),
    kernel=(),
    static=(),
    host=("PhysicsMaterial", "MaterialTable", "read_materials"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True)
class PhysicsMaterial:
    path: str
    static_friction: float = 0.0
    dynamic_friction: float = 0.0
    restitution: float = 0.0
    density: float = 0.0


@dataclass(frozen=True)
class MaterialTable:
    materials: tuple[PhysicsMaterial, ...]
    geom_matid: Mapping[str, int]
    diagnostics: tuple[str, ...]


_ATTRS = {
    'physics:staticFriction': 'static_friction',
    'physics:dynamicFriction': 'dynamic_friction',
    'physics:restitution': 'restitution',
    'physics:density': 'density',
}
_BINDINGS = ('material:binding:physics', 'material:binding')
_NAME = r'[A-Za-z_][A-Za-z_0-9]*'


class _MaterialParser(usda_mesh._Parser):
    def __init__(self, text):
        super().__init__(text)
        self.materials = {}
        self.bindings = {}
        self.diagnostics = []

    def schemas(self):
        self.take('(')
        if self.current == 'prepend':
            self.take()
        self.take('apiSchemas')
        self.take('=')
        self.take('[')
        while self.current != ']':
            schema = self.take()
            if schema not in ('"PhysicsMaterialAPI"', '"MaterialBindingAPI"', '"PhysicsCollisionAPI"'):
                raise NotImplementedError(f'unsupported USDA schema: {schema}')
            if self.current != ']':
                self.take(',')
        self.take(']')
        self.take(')')

    def target(self):
        bracketed = self.current == '['
        if bracketed:
            self.take('[')
        self.take('<')
        parts = []
        while self.current == '/':
            self.take('/')
            name = self.take()
            if not re.fullmatch(_NAME, name):
                raise ValueError(f'invalid binding path component: {name}')
            parts.append(name)
        if not parts:
            raise ValueError('expected absolute material path')
        self.take('>')
        if bracketed:
            self.take(']')
        return '/' + '/'.join(parts)

    def unsupported_value(self):
        if self.current == '<':
            self.target()
            return
        pairs = {'[': ']', '(': ')'}
        token = self.take()
        if token in pairs:
            while self.current != pairs[token]:
                self.unsupported_value()
                if self.current != pairs[token]:
                    self.take(',')
            self.take(pairs[token])
        elif token == 'def' or not re.fullmatch(r'"[^"\r\n]*"|[\w.+:-]+', token):
            raise ValueError(f'invalid USDA value: {token}')

    def read_property(self, path, kind, fields, seen):
        if self.current == 'custom':
            self.take()
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        if self.current == '[':
            self.take('[')
            self.take(']')
            dtype += '[]'
        name = self.take()
        if name in seen:
            raise ValueError(f'{path}: duplicate property {name}')
        seen.add(name)
        self.take('=')
        if name in _BINDINGS:
            if dtype != 'rel':
                raise ValueError(f'{path}: expected rel for {name}')
            self.bindings[path][name] = self.target()
        elif kind == 'Mesh' and name in usda_mesh._FIELDS:
            if dtype != usda_mesh._FIELDS[name] + '[]':
                raise ValueError(f'{path}: invalid type for {name}')
            fields[name] = self.array(name)
        elif kind == 'Material' and name in _ATTRS:
            token = self.take()
            if dtype not in ('float', 'double') or not usda_mesh._NUMBER.fullmatch(token):
                raise ValueError(f'{path}: invalid {name}: {dtype} {token}')
            value = float(token)
            if dtype == 'float' and value > float(np.finfo(np.float32).max):
                raise ValueError(f'{path}: {name} overflows float32: {token}')
            if not math.isfinite(value) or value < 0 or (name == 'physics:restitution' and value > 1):
                raise ValueError(f'{path}: invalid {name}: {token}')
            fields[_ATTRS[name]] = value
        else:
            self.diagnostics.append(f'{path}: unsupported property {name}')
            self.unsupported_value()
        if self.current == ';':
            self.take()

    def read_prim(self, parent):
        self.take('def')
        kind = self.take()
        if kind not in ('Scope', 'Xform', 'Mesh', 'Material'):
            raise NotImplementedError(f'unsupported USDA prim: {kind}')
        quoted = self.take()
        if not re.fullmatch(f'"{_NAME}"', quoted):
            raise ValueError(f'invalid prim name: {quoted}')
        name = quoted[1:-1]
        path = f'{parent}/{name}'
        if path in self.bindings:
            raise ValueError(f'duplicate prim: {path}')
        self.bindings[path] = {}
        fields = {}
        if kind == 'Material':
            self.materials[path] = fields
        elif kind == 'Mesh':
            self.meshes.append(path)
        if self.current == '(':
            self.schemas()
        self.take('{')
        seen = set()
        while self.current and self.current != '}':
            if self.current == 'def':
                self.read_prim(path)
            else:
                self.read_property(path, kind, fields, seen)
        self.take('}')
        if kind == 'Mesh':
            usda_mesh._mesh(name, path, fields)

    def table(self):
        ids = {path: index for index, path in enumerate(self.materials)}
        resolved = {'': {}}
        for path, local in self.bindings.items():
            for target in local.values():
                if target not in ids:
                    raise ValueError(f'{path}: missing Material target {target}')
            parent = path.rpartition('/')[0]
            resolved[path] = resolved[parent] | local
        geom_matid = {}
        for path in self.meshes:
            targets = resolved[path]
            geom_matid[path] = next((ids[targets[key]] for key in _BINDINGS if key in targets), -1)
        rows = tuple(PhysicsMaterial(path, **fields) for path, fields in self.materials.items())
        return MaterialTable(rows, MappingProxyType(geom_matid), tuple(self.diagnostics))


def read_materials(text: str) -> MaterialTable:
    """Read USDA 1.0 text, retaining all Material and Mesh paths in declaration order.

    Each purpose inherits the nearest binding; physics takes precedence over
    all-purpose. Unbound meshes have id -1. Missing coefficients default to
    zero (density zero means unspecified). Values use authored scene units.
    Unknown static properties produce diagnostics; invalid values, topology
    or dangling bindings raise ValueError. No composition or transforms.
    """
    if not isinstance(text, str):
        if isinstance(text, bytes | bytearray | memoryview):
            raise NotImplementedError('binary USD is unsupported')
        raise TypeError('expected USDA text')
    if '\0' in text or text.lstrip().startswith('PXR-USDC'):
        raise NotImplementedError('binary USD is unsupported')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    parser = _MaterialParser(text[header.end():])
    while parser.current:
        parser.read_prim('')
    return parser.table()
