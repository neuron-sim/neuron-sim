"""Static collision filtering for self-contained USDA scenes."""

import re
from bisect import bisect_left
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_collision_groups",
    summary="Read USD collision groups and collections into a table of filtered geometry pairs.",
    reference=(),
    kernel=(),
    static=(),
    host=("CollisionGroups", "resolve_collision_groups", "parse_usda_collision_groups"),
    device_entry=None,
    status="reference",
    internal=False,
)

_GEOMETRY = {'Mesh', 'Cube', 'Sphere', 'Cylinder', 'Capsule', 'Cone', 'Plane'}
_GROUP = 'PhysicsCollisionGroup'
_COLLIDERS = '.collection:colliders'
_TOKEN = re.compile(r'\s+|#[^\r\n]*|//[^\r\n]*|"[^"\r\n]*"|<[^<>\r\n]*>|[\w.:+-]+|.')


@dataclass(frozen=True)
class CollisionGroups:
    """Geometry IDs are indices in geom_paths; pairs use canonical absolute paths."""

    geom_paths: tuple[str, ...]
    members: dict[str, tuple[str, ...]]
    filtered_groups: dict[str, tuple[str, ...]]
    filtered_pairs: tuple[tuple[str, str], ...]

    def is_filtered(self, first: str, second: str) -> bool:
        for path in (first, second):
            index = bisect_left(self.geom_paths, path)
            if index == len(self.geom_paths) or self.geom_paths[index] != path:
                raise KeyError(path)
        pair = (min(first, second), max(first, second))
        index = bisect_left(self.filtered_pairs, pair)
        return index < len(self.filtered_pairs) and self.filtered_pairs[index] == pair


class _Scene:
    def __init__(self, text):
        self.tokens = (
            token for token in _TOKEN.findall(text) if not token.isspace() and not token.startswith(('#', '//'))
        )
        self.current = next(self.tokens, '')
        self.prims = set()
        self.geoms = set()
        self.collections = {}
        self.groups = {}

    def take(self, expected=None):
        token = self.current
        if not token or (expected is not None and token != expected):
            raise ValueError(f'expected {expected or "token"}, got {token or "end of input"}')
        self.current = next(self.tokens, '')
        return token

    def values(self):
        if self.current != '[':
            return [self.take()]
        self.take('[')
        values = []
        while self.current != ']':
            values.append(self.take())
            if self.current != ']':
                self.take(',')
        self.take(']')
        return values

    def schemas(self, path):
        self.take('(')
        if self.current == 'prepend':
            self.take()
        self.take('apiSchemas')
        self.take('=')
        for schema in self.values():
            if match := re.fullmatch(r'"CollectionAPI:([\w:]+)"', schema):
                self.collections.setdefault(f'{path}.collection:{match[1]}', {})
            elif not re.fullmatch(r'"\w+"', schema):
                raise ValueError(f'invalid schema: {schema}')
        self.take(')')

    def property(self, path, seen):
        if self.current in ('uniform', 'prepend'):
            self.take()
        dtype = self.take()
        if self.current == '[':
            self.take('[')
            self.take(']')
            dtype += '[]'
        name = self.take()
        if name in seen:
            raise ValueError(f'duplicate property: {path}.{name}')
        seen.add(name)
        self.take('=')
        if name in ('points', 'faceVertexCounts', 'faceVertexIndices'):
            self.take('[')
            while self.current != ']':
                if self.current in ('{', '}', '[', 'def', 'rel'):
                    raise ValueError(f'invalid mesh array: {name}')
                self.take()
            self.take(']')
            return
        if name in ('size', 'height', 'radius', 'axis'):
            self.take()
            return
        if name == 'physics:filteredGroups' and path in self.groups:
            destination = self.groups
            field = path
        elif match := re.fullmatch(r'(collection:[\w:]+):(includes|excludes|expansionRule|includeRoot)', name):
            destination = self.collections.setdefault(f'{path}.{match[1]}', {})
            field = match[2]
            if field == 'expansionRule' and dtype == 'token':
                rule = self.take()
                if rule not in ('"explicitOnly"', '"expandPrims"', '"expandPrimsAndProperties"'):
                    raise ValueError(f'invalid expansionRule: {rule}')
                destination[field] = rule[1:-1]
                return
            if field == 'includeRoot' and dtype == 'bool':
                value = self.take()
                if value not in ('true', 'false'):
                    raise ValueError(f'invalid includeRoot: {value}')
                destination[field] = value == 'true'
                return
        else:
            raise NotImplementedError(f'unsupported USDA property: {path}.{name}')
        if dtype != 'rel' or field in ('includeRoot', 'expansionRule'):
            raise ValueError(f'invalid type for {name}: {dtype}')
        targets = set()
        for token in self.values():
            if not re.fullmatch(r'</[^<>\s]*>', token):
                raise ValueError(f'expected absolute target: {token}')
            targets.add(token[1:-1])
        destination[field] = tuple(sorted(targets))

    def prim(self, parent):
        self.take('def')
        kind = self.take()
        if kind not in _GEOMETRY and kind not in ('Scope', 'Xform', _GROUP):
            raise NotImplementedError(f'unsupported USDA prim: {kind}')
        name = self.take()
        if not re.fullmatch(r'"[A-Za-z_]\w*"', name):
            raise ValueError(f'invalid prim name: {name}')
        path = f'{parent}/{name[1:-1]}'
        if path in self.prims:
            raise ValueError(f'duplicate prim: {path}')
        self.prims.add(path)
        if kind in _GEOMETRY:
            self.geoms.add(path)
        elif kind == _GROUP:
            self.groups[path] = ()
            self.collections[path + _COLLIDERS] = {}
        if self.current == '(':
            self.schemas(path)
        self.take('{')
        seen = set()
        while self.current != '}':
            if self.current == 'def':
                self.prim(path)
            else:
                self.property(path, seen)
            if self.current == ';':
                self.take()
        self.take('}')

    def table(self):
        return resolve_collision_groups(self.prims, self.geoms, self.collections, self.groups)


def _expand(prims, geoms, collections):
    graph = TopologicalSorter()
    for name, fields in sorted(collections.items()):
        graph.add(name)
        for field in ('includes', 'excludes'):
            for target in fields.get(field, ()):
                if target in collections:
                    graph.add(name, target)
                elif target not in prims and target != '/':
                    raise ValueError(f'dangling {name}:{field} target: {target}')
    resolved = {}
    try:
        for name in graph.static_order():
            fields = collections[name]
            expand = fields.get('expansionRule') != 'explicitOnly'
            members = set(geoms) if expand and fields.get('includeRoot') else set()
            for field, update in (('includes', members.update), ('excludes', members.difference_update)):
                for target in fields.get(field, ()):
                    if target in resolved:
                        update(resolved[target])
                    elif expand:
                        prefix = target.rstrip('/') + '/'
                        update(path for path in geoms if path == target or path.startswith(prefix))
                    elif target in geoms:
                        update((target,))
            resolved[name] = members
    except CycleError as error:
        raise ValueError('collection cycle: ' + ' -> '.join(error.args[1])) from error
    return resolved


def resolve_collision_groups(prims, geoms, collections, groups) -> CollisionGroups:
    """Resolve collections and PhysicsCollisionGroup relations already read from a stage into a pair table.

    ``prims`` holds every prim path and ``geoms`` the geometry prim paths. ``collections`` maps
    ``<prim>.collection:<name>`` to its authored fields: ``includes`` and ``excludes`` (tuples of absolute paths,
    prims or other collections), ``expansionRule`` (``explicitOnly``, ``expandPrims`` or
    ``expandPrimsAndProperties``) and ``includeRoot``. ``groups`` maps each group path to the group paths it filters;
    the members of a group are its collection ``<group>.collection:colliders``. ``parse_usda_collision_groups`` and
    ``ns.usd.compile`` both resolve through this function.
    """
    resolved = _expand(prims, geoms, collections)
    groups = dict(sorted(groups.items()))
    members = {group: tuple(sorted(resolved.get(group + _COLLIDERS, ()))) for group in groups}
    pairs = set()
    for group, targets in groups.items():
        for target in targets:
            if target not in groups:
                raise ValueError(f'invalid filtered group: {group} -> {target}')
            for first in members[group]:
                for second in members[target]:
                    if first != second:
                        pairs.add((min(first, second), max(first, second)))
    return CollisionGroups(tuple(sorted(geoms)), members, groups, tuple(sorted(pairs)))


def parse_usda_collision_groups(text: str) -> CollisionGroups:
    """Read static USDA 1.0 prims, named collections and PhysicsCollisionGroup relations.

    All supported shape prims are geometry identities. Includes form a union,
    then exclusions subtract from it. Group declarations retain their direction;
    any matching relation filters the unordered pair of distinct geometries.
    """
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    scene = _Scene(text[header.end():])
    while scene.current:
        scene.prim('')
    return scene.table()
