"""Static USDA rigid scenes for the ordinary Sim plan, without a second step implementation."""

import math
import re
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import loader
from neuron_sim.runtime.device_names import canonical
from neuron_sim.io.usd_physics import usd_physics_scene as physics
from neuron_sim.io.usd_physics.usd_collision_groups import resolve_collision_groups
from neuron_sim.io.usd_physics.usd_compound_mass import LocalPose, UsdBody, UsdShape, load_usd_compound_mass
from neuron_sim.io.usd_physics.usd_dof_limits import usd_dof_limits
from neuron_sim.io.usd_physics.usd_joint_drives import read_usd_joint_drives
from neuron_sim.io.usd_physics.usd_six_axis_joint import AXES
from neuron_sim.io.usd.usd_xform_declarations import read_xform_declarations
from neuron_sim.io.usd_physics.usda_joint_scene import UsdaJoint, UsdaJointLimit, UsdaJointScene
from neuron_sim.sim import Sim, _real_dtype
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="usd_step_extension",
    summary="Compiles static USDA rigid scenes into models for the ordinary Sim plan.",
    reference=(),
    kernel=(),
    static=(),
    host=("compile_usd", "compile_for", "load_usd"),
    device_entry=None,
    status="chip",
    internal=False,
)

_SHAPES = {'Sphere': 'sphere', 'Cube': 'box', 'Cylinder': 'cylinder'}
# Prims the other readers read (ns.usd.tet_meshes, particles, curves, meshes): the rigid scene skips them.
_DEFORMABLE = ('TetMesh', 'Points', 'BasisCurves', 'Mesh')
_JOINTS = {'PhysicsJoint', 'PhysicsFixedJoint', 'PhysicsRevoluteJoint', 'PhysicsPrismaticJoint'}
# A collision group: its colliders collection and the groups it filters, resolved by usd_collision_groups into
# body-pair contact excludes.
_GROUP = 'PhysicsCollisionGroup'
_GROUP_RELATIONS = ('physics:filteredGroups', 'collection:colliders:includes', 'collection:colliders:excludes')
_EXPANSION_RULES = ('explicitOnly', 'expandPrims', 'expandPrimsAndProperties')
_GROUP_FIELDS = frozenset((*_GROUP_RELATIONS, 'collection:colliders:expansionRule', 'collection:colliders:includeRoot'))
# Every prim type a rigid stage may hold. Any other type (a camera, a light, a material) is not read.
_KINDS = frozenset(('Scope', 'Xform', 'PhysicsScene', _GROUP, *_SHAPES, *_JOINTS, *_DEFORMABLE))
# Prims the rigid scene reads: inside a skipped deformable prim they are refused, not dropped.
_READ_INSIDE = frozenset(('Scope', 'Xform', 'PhysicsScene', _GROUP, *_SHAPES, *_JOINTS))
# Transform operations the reader knows but does not apply: refused as not read, not as malformed.
_UNREAD_OPS = frozenset(('transform', *(f'{kind}{axis}' for kind in ('translate', 'scale') for axis in 'XYZ')))
_APIS = {'PhysicsRigidBodyAPI', 'PhysicsMassAPI', 'PhysicsCollisionAPI'}
_MASS = {'physics:mass', 'physics:density', 'physics:centerOfMass', 'physics:diagonalInertia', 'physics:principalAxes'}
# PhysicsDriveAPI instances: the attributes read, and the instances each joint type takes (a generic joint takes one
# per degree of freedom). usd_joint_drives converts them to SI; compile_usd emits one actuator per drive.
_DRIVE = 'PhysicsDriveAPI:'
_DRIVE_ATTRIBUTES = ('type', 'targetPosition', 'targetVelocity', 'stiffness', 'damping', 'maxForce')
_DRIVE_KEY = re.compile(r'drive:(\w+):physics:(\w+)')
_DRIVE_AXES = {'PhysicsRevoluteJoint': ('angular',), 'PhysicsPrismaticJoint': ('linear',), 'PhysicsJoint': AXES}
_IDENTITY = np.array([1., 0., 0., 0.])
_ZERO = np.zeros(3)


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(r'"[^"\\]+"', value):
        raise ValueError(f'expected quoted token: {value}')
    return value[1:-1]


class _Layer(physics._Reader):
    """Retain typed prim properties while the scene reader resolves gravity and owners."""

    def __init__(self, source, stack=()):
        if isinstance(source, Path):
            source = source.resolve()
            if source in stack:
                raise ValueError(f'sublayer cycle: {source}')
            stack = (*stack, source)
            source = source.read_text(encoding='utf-8')
        if not isinstance(source, str):
            raise TypeError('expected USDA text or pathlib.Path')
        if not re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', source):
            raise ValueError('expected #usda 1.0 header')
        super().__init__(source)
        self.stack = stack
        self.seen = set()
        self.kilograms = 1.

    def metadata(self):
        fields = {}
        if self.current == '(':
            self.take()
            while self.current != ')':
                name = self.take()
                if name == 'subLayers' and self.stack and name not in fields:
                    self.take('=')
                    self.take('[')
                    layers = fields[name] = []
                    while self.current != ']':
                        self.take('@')
                        parts = []
                        while self.current != '@':
                            parts.append(self.take())
                        self.take('@')
                        asset = (self.stack[-1].parent / ''.join(parts)).resolve()
                        if not asset.is_relative_to(self.stack[0].parent) or asset.suffix != '.usda':
                            raise ValueError(f'unsupported sublayer: {asset}')
                        layers.append(asset)
                        if self.current != ']':
                            self.take(',')
                    self.take(']')
                    if self.current == ';':
                        self.take()
                elif name in ('upAxis', 'metersPerUnit', 'kilogramsPerUnit', 'defaultPrim',
                              'framesPerSecond', 'timeCodesPerSecond'):
                    self.assignment(fields, name)
                else:
                    raise NotImplementedError(f'unsupported layer metadata: {name}')
            self.take(')')
        self.kilograms = physics._positive(fields.get('kilogramsPerUnit', '1'), 'kilogramsPerUnit')
        for asset in reversed(fields.get('subLayers', [])):
            layer = _Layer(asset, self.stack)
            layer.prims = self.prims
            layer.metadata()
            while layer.current:
                layer.prim('')
        return fields

    def prim(self, parent):
        spec = self.take()
        if spec not in ('def', 'over'):
            raise NotImplementedError(f'unsupported specifier {spec}')
        kind = self.take() if spec == 'def' else None
        name = _token(self.take())
        path = self.path = f'{parent}/{name}'
        if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', name) or path in self.seen:
            raise ValueError(f'invalid or duplicate prim: {path}')
        self.seen.add(path)
        previous, schemas, base = self.prims.get(path, (None, [], {}))
        if (spec == 'over' and previous is None) or (previous and kind and previous != kind):
            raise ValueError(f'unresolved or conflicting prim: {path}')
        kind = kind or previous
        if kind not in _KINDS:
            raise NotImplementedError(f'{path}: unsupported prim type {kind}')
        metadata = super().metadata()
        if metadata.keys() - {'apiSchemas'} or previous and metadata:
            raise NotImplementedError(f'{path}: unsupported metadata or schema override')
        schemas = metadata.get('apiSchemas', schemas)
        if not isinstance(schemas, list) or len(set(map(_token, schemas))) != len(schemas):
            raise ValueError(f'{path}: invalid or duplicate schema')
        fields = {}
        self.prims[path] = kind, schemas, base
        self.take('{')
        if kind in _DEFORMABLE:
            # The deformable readers of ns.usd read these prims; the rigid scene skips their bodies.
            self._skip_body(path, kind)
            return
        while self.current != '}':
            if self.current in ('def', 'over'):
                self.prim(path)
                self.path = path
                continue
            # a prepend list op on a collision group relation composes over the weaker layers' targets
            prepended = self.current == 'prepend' and kind == _GROUP
            if self.current == 'uniform' or prepended:
                self.take()
            dtype = self.take()
            if self.current == '[':
                self.take()
                self.take(']')
                dtype += '[]'
            key = self.take()
            if '.' in key:
                # timeSamples, connections and splines: only static values are read.
                raise NotImplementedError(f'{path}: unsupported non-static property: {key}')
            self.assignment(fields, key)
            value = fields[key]
            if key in physics._TYPES:
                if dtype not in physics._TYPES[key] or (key == physics._OWNER) == (kind == 'PhysicsScene'):
                    raise ValueError(f'{path}: invalid {dtype} {key}')
                continue
            fields[key] = _decode(dtype, key, value)
            if prepended:
                if key not in _GROUP_RELATIONS:
                    raise NotImplementedError(f'{path}: prepend on {key}; only collision group relations compose')
                fields[key] = tuple(dict.fromkeys((*fields[key], *base.get(key, ()))))
        self.take('}')
        base.update(fields)

    def _skip_body(self, path, kind):
        """Skip the body of the ``kind`` prim at ``path`` (its ``{`` taken), refusing a prim the rigid scene reads.

        A shape, joint, ``PhysicsScene``, ``Scope`` or ``Xform`` prim, or an ``over``, inside the skipped body
        would be lost without a word, so it raises NotImplementedError naming its path. Other nested prims (for
        example a ``GeomSubset`` of a ``Mesh``) stay skipped: the deformable readers read them.
        """
        depth, parens, names, pending = 1, 0, [], None
        while depth:
            token = self.take()
            if token in ('def', 'over'):
                nested = self.take() if token == 'def' else None
                if token == 'over' or nested in _READ_INSIDE:
                    name = self.current[1:-1] if self.current.startswith('"') else self.current
                    inner = '/'.join(item for item in (*names, name) if item)
                    what = f'a {nested}' if nested else 'an over'
                    raise NotImplementedError(
                        f'{path}/{inner}: {what} prim inside a {kind} is not read by the rigid scene; author it '
                        'under a plain Scope or Xform')
                pending = self.current[1:-1] if self.current.startswith('"') else None
            elif token == '(':
                parens += 1
            elif token == ')':
                parens -= 1
            elif token == '{':
                depth += 1
                # a prim body takes the name of its def; a dictionary value keeps no name
                names.append(pending if parens == 0 else None)
                if parens == 0:
                    pending = None
            elif token == '}':
                depth -= 1
                if names:
                    names.pop()


def _decode(dtype, key, value):
    if key in ('physics:body0', 'physics:body1') and dtype == 'rel':
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if value == 'None' or value == []:
            return None
        if isinstance(value, str) and value.startswith('<'):
            return value[1:-1]
    elif key == 'xformOpOrder' and dtype == 'token[]' and isinstance(value, list):
        return [_token(item) for item in value]
    elif key in ('axis', 'physics:axis') and dtype == 'token' and _token(value) in ('X', 'Y', 'Z'):
        return _token(value)
    elif key.endswith('Enabled') and dtype == 'bool' and value in ('true', 'false', '0', '1'):
        return value in ('true', '1')
    elif key in _GROUP_RELATIONS and dtype == 'rel':
        targets = value if isinstance(value, list) else [] if value == 'None' else [value]
        if all(isinstance(item, str) and re.fullmatch(r'</[^<>\s]*>', item) for item in targets):
            return tuple(item[1:-1] for item in targets)
    elif key == 'collection:colliders:expansionRule' and dtype == 'token' and _token(value) in _EXPANSION_RULES:
        return _token(value)
    elif key == 'collection:colliders:includeRoot' and dtype == 'bool' and value in ('true', 'false', '0', '1'):
        return value in ('true', '1')
    elif (match := _DRIVE_KEY.fullmatch(key)) and match[2] in _DRIVE_ATTRIBUTES:
        if match[2] == 'type' and dtype == 'token':
            return _token(value)
        if match[2] != 'type' and dtype == 'float':
            if match[2] == 'maxForce' and value in ('inf', '+inf'):
                return math.inf
            return physics._number(value, key)
    elif key.startswith('xformOp:') or key in _MASS or re.fullmatch('physics:local(Pos|Rot)[01]', key):
        op = key.split(':')[1]
        if key.startswith('xformOp:') and op in _UNREAD_OPS:
            raise NotImplementedError(f'unsupported transform operation: {key}')
        if op in ('mass', 'density') or re.fullmatch('rotate[XYZ]', op):
            if dtype in ('float', 'double'):
                return physics._number(value, key)
        elif op in ('principalAxes', 'orient', 'localRot0', 'localRot1'):
            if dtype in ('quatf', 'quatd') and isinstance(value, tuple) and len(value) == 4:
                quat = np.array([physics._number(item, key) for item in value])
                norm = math.hypot(*quat)
                if norm and math.isfinite(norm):
                    return quat / norm
        elif dtype in ('float3', 'double3', 'point3f') and isinstance(value, tuple) and len(value) == 3:
            return np.array([physics._number(item, key) for item in value])
    elif (dtype == 'float' and (key.startswith('limit:') or key in ('physics:lowerLimit', 'physics:upperLimit'))
          or dtype in ('float', 'double') and key in ('size', 'height', 'radius')):
        if (key.startswith('limit:') or key.endswith('Limit')) and value in ('inf', '+inf', '-inf'):
            return float(value)
        return physics._number(value, key)
    raise ValueError(f'invalid {dtype} {key}: {value}')


def _pose(parent, fields):
    attrs = {key: value for key, value in fields.items() if key.startswith('xformOp')}
    stack = read_xform_declarations(attrs)
    if attrs.keys() - {'xformOpOrder', *(op.source for op in stack.operations)}:
        raise ValueError('unordered xform operation')
    pos, quat = (_ZERO, _IDENTITY) if stack.reset_index is not None else parent
    scale = np.ones(3)
    for op in stack.operations:
        value = attrs[op.source]
        inverse = op.inverse_of is not None
        if op.kind == 'translate':
            pos = pos + _math.rotate(-value if inverse else value, quat)
        elif op.kind == 'scale' and op == stack.operations[-1] and np.all(value > 0):
            scale = value
        elif op.kind == 'orient' or op.kind.startswith('rotate'):
            rotation = value
            if op.kind != 'orient':
                rotation = _IDENTITY
                for axis in op.kind[6:]:
                    index = 'XYZ'.index(axis)
                    angle = value[index] if np.ndim(value) else value
                    turn = _math.axis_angle_to_quat(np.eye(3)[index], np.deg2rad(angle))
                    rotation = _math.quat_mul(turn, rotation)
            quat = _math.quat_mul(quat, _math.quat_inv(rotation) if inverse else rotation)
        else:
            raise NotImplementedError(f'unsupported operation: {op.name}')
    return (pos, quat), scale, stack.reset_index is not None


def _relative(parent, child):
    inverse = _math.quat_inv(parent[1])
    return _math.rotate(child[0] - parent[0], inverse), _math.quat_mul(inverse, child[1])


def _values(values):
    if not np.isfinite(values).all():
        raise ValueError('nonfinite model constant')
    return ' '.join(map(str, values))


def _joint(path, kind, schemas, fields, unit):
    """The degree-of-freedom rows of one joint prim and its drives as ``(row axis, JointDrive)`` pairs in SI units.

    A ``PhysicsDriveAPI:<instance>`` names ``angular`` on a revolute joint, ``linear`` on a prismatic joint and one
    of ``AXES`` on a generic ``PhysicsJoint``; a fixed joint takes none. Its attributes are converted by
    ``usd_joint_drives.read_usd_joint_drives`` at the stage's ``metersPerUnit``.
    """
    allowed = {'physics:body0', 'physics:body1', 'physics:jointEnabled', 'physics:localPos1', 'physics:localRot1',
               'physics:localPos0', 'physics:localRot0'}
    instances = [api.removeprefix(_DRIVE) for api in schemas if api.startswith(_DRIVE)]
    schemas = [api for api in schemas if not api.startswith(_DRIVE)]
    for instance in instances:
        if instance not in _DRIVE_AXES.get(kind, ()):
            raise ValueError(f'{path}: invalid drive API {_DRIVE}{instance} on a {kind}')
        allowed.update(f'drive:{instance}:physics:{name}' for name in _DRIVE_ATTRIBUTES)
    limits = []
    selected = None
    if kind == 'PhysicsJoint':
        for api in schemas:
            axis = api.removeprefix('PhysicsLimitAPI:')
            if api == axis or axis not in AXES:
                raise ValueError(f'{path}: invalid joint API {api}')
            keys = [f'limit:{axis}:physics:{side}' for side in ('low', 'high')]
            allowed.update(keys)
            limits.append(UsdaJointLimit(axis, *map(fields.get, keys)))
    elif schemas:
        raise ValueError(f'{path}: unexpected joint schemas')
    elif kind != 'PhysicsFixedJoint':
        allowed.update(('physics:axis', 'physics:lowerLimit', 'physics:upperLimit'))
        selected = ('rot' if kind == 'PhysicsRevoluteJoint' else 'trans') + fields.get('physics:axis', 'X')
        if fields.get('physics:lowerLimit', -math.inf) > fields.get('physics:upperLimit', math.inf):
            raise ValueError(f'{path}: inverted scalar limits')
        limits.append(UsdaJointLimit(selected, fields.get('physics:lowerLimit'), fields.get('physics:upperLimit')))
    if fields.keys() - allowed or not fields.get('physics:jointEnabled', True):
        raise ValueError(f'{path}: unsupported or unapplied joint property {fields.keys() - allowed}')
    table, = usd_dof_limits(UsdaJointScene(unit, (UsdaJoint(path, tuple(limits)),)))
    rows = [row for row in table.axes if kind == 'PhysicsJoint' or row.axis == selected]
    descriptions = [{'joint_path': path, 'axis': instance,
                     **{name: fields[key] for name in _DRIVE_ATTRIBUTES
                        if (key := f'drive:{instance}:physics:{name}') in fields}} for instance in instances]
    drives = [(selected or drive.axis, drive) for drive in read_usd_joint_drives(descriptions, meters_per_unit=unit)]
    order = [row.axis for row in table.axes]
    return rows, sorted(drives, key=lambda item: order.index(item[0]) if item[0] in order else len(order))


def _actuator(parent, key, drive, kilograms):
    """Emit the actuator of one force drive on the MJCF joint ``key``: force = kp (tp + ctrl - q) + kd (tv - qdot).

    With ``ctrl = 0`` it is the authored drive. ``ctrl`` moves the position target; on a drive without stiffness it
    moves the velocity target (gain kd). A drive without stiffness and damping exerts no force and emits nothing.
    ``maxForce`` limits the actuator force. Acceleration drives scale by the joint inertia, which an actuator does not
    express: they raise NotImplementedError. Stiffness, damping and force scale with ``kilogramsPerUnit``.
    """
    if drive.mode == 'acceleration':
        raise NotImplementedError(f'{drive.joint_path}: acceleration drive {drive.axis}; author type "force"')
    if drive.enabled is False:
        return
    kp, kd = (kilograms * float(value or 0.) for value in (drive.stiffness, drive.damping))
    if not kp and not kd:
        return
    target = sum(gain * float(value or 0.) for gain, value in ((kp, drive.target_position), (kd, drive.target_velocity)))
    node = ET.SubElement(parent, 'general', name=f'{key}:drive', joint=key, gaintype='fixed', gainprm=str(kp or kd),
                         biastype='affine', biasprm=_values([target, -kp, -kd]))
    if drive.max_force is not None and math.isfinite(drive.max_force):
        limit = kilograms * float(drive.max_force)
        node.set('forcelimited', 'true')
        node.set('forcerange', _values([-limit, limit]))


def _frame(fields, relative, path):
    anchor = fields.get('physics:localPos1', _ZERO)
    frame = fields.get('physics:localRot1', _IDENTITY)
    pos, quat = relative
    tolerance = 16 * np.finfo(np.float32).eps
    if 'physics:localPos0' in fields:
        expected = pos + _math.rotate(anchor, quat)
        if not np.allclose(fields['physics:localPos0'], expected, rtol=tolerance, atol=tolerance):
            raise ValueError(f'{path}: anchors disagree at joint zero')
    if 'physics:localRot0' in fields:
        expected = _math.quat_mul(quat, frame)
        if not np.allclose(_math.quat_to_mat(fields['physics:localRot0']), _math.quat_to_mat(expected),
                           rtol=tolerance, atol=tolerance):
            raise ValueError(f'{path}: rotations disagree at joint zero')
    return anchor, frame


def _shape(path, kind, fields, scale, local):
    pos, quat = local
    if kind == 'Cube':
        dims = scale * fields.get('size', 2.)
    elif kind == 'Sphere':
        if not np.all(scale == scale[0]):
            raise ValueError(f'{path}: nonuniform sphere')
        dims = np.array([fields.get('radius', 1.) * scale[0]])
    else:
        index = 'XYZ'.index(fields.get('axis', 'Z'))
        radial = np.delete(scale, index)
        if radial[0] != radial[1]:
            raise ValueError(f'{path}: elliptical cylinder')
        dims = np.array([fields.get('radius', 1.) * radial[0], fields.get('height', 2.) * scale[index]])
        if index != 2:
            turn = _math.axis_angle_to_quat(np.eye(3)[1 - index], (1 - 2 * index) * math.pi / 2)
            quat = _math.quat_mul(quat, turn)
    if np.any(dims <= 0):
        raise ValueError(f'{path}: invalid dimensions')
    pose = LocalPose(pos, _math.quat_to_mat(quat))
    return UsdShape(path, _SHAPES[kind], dims, (pose,), fields.get('physics:mass'), fields.get('physics:density')), quat


def _objects(prims, unit):
    poses = {'': (_ZERO, _IDENTITY)}
    owners = {'': None}
    scaled = set()
    bodies, joints, shapes, groups = {}, {}, defaultdict(list), {}
    for path, (kind, raw, fields) in prims.items():
        schemas = list(map(_token, raw))
        if kind == _GROUP:
            if set(schemas) - {'CollectionAPI:colliders'} or fields.keys() - _GROUP_FIELDS:
                raise NotImplementedError(f'{path}: unsupported collision group schemas {schemas} or properties '
                                          f'{sorted(fields.keys() - _GROUP_FIELDS)}')
            groups[path] = fields
            continue
        if kind == 'PhysicsScene':
            if schemas or fields.keys() - physics._TYPES.keys():
                raise ValueError(f'{path}: invalid scene properties')
            continue
        if kind in _DEFORMABLE:
            if schemas:
                raise NotImplementedError(f'{path}: schemas {schemas} on a {kind}; the rigid scene reads none')
            continue
        if kind in _JOINTS:
            rows, drives = _joint(path, kind, schemas, fields, unit)
            child = fields.get('physics:body1')
            if not child or child in joints:
                raise ValueError(f'{path}: expected unique body1')
            joints[child] = path, rows, fields, drives
            continue
        if kind not in ('Scope', 'Xform', *_SHAPES) or set(schemas) - _APIS:
            raise NotImplementedError(f'{path}: unsupported {kind} or schemas {schemas}')
        parent = path.rpartition('/')[0]
        if parent not in poses:
            raise ValueError(f'{path}: invalid parent')
        poses[path], scale, reset = _pose(poses[parent], fields)
        if parent in scaled and not reset:
            raise NotImplementedError(f'{path}: inherited scale')
        if not np.all(scale == 1):
            scaled.add(path)
        owner = None if reset else owners[parent]
        allowed = {physics._OWNER, *(key for key in fields if key.startswith('xformOp'))}
        if 'PhysicsRigidBodyAPI' in schemas:
            allowed.update(('physics:rigidBodyEnabled', 'physics:kinematicEnabled'))
            if not fields.get('physics:rigidBodyEnabled', True) or fields.get('physics:kinematicEnabled'):
                raise NotImplementedError(f'{path}: disabled or kinematic body')
            bodies[path] = fields
            owner = path
        owners[path] = owner
        if 'PhysicsMassAPI' in schemas:
            allowed.update(_MASS if owner == path else {'physics:mass', 'physics:density'})
            if owner is None or owner != path and kind not in _SHAPES:
                raise ValueError(f'{path}: unbound mass')
        if kind in _SHAPES:
            allowed.update({'Cube': ('size',), 'Sphere': ('radius',), 'Cylinder': ('radius', 'height', 'axis')}[kind])
            collision = 'PhysicsCollisionAPI' in schemas
            if collision:
                allowed.add('physics:collisionEnabled')
            local = _relative(poses[owner or ''], poses[path])
            shape, quat = _shape(path, kind, fields, scale, local)
            shapes[owner].append((shape, quat, collision and fields.get('physics:collisionEnabled', True)))
        elif 'PhysicsCollisionAPI' in schemas or path in scaled:
            raise NotImplementedError(f'{path}: expected geometry for scale or collider')
        if fields.keys() - allowed:
            raise ValueError(f'{path}: unsupported properties {fields.keys() - allowed}')
    if not bodies or joints.keys() - bodies.keys():
        raise ValueError('missing rigid body or unresolved body1')
    return poses, bodies, joints, shapes, groups


def _excludes(prims, shapes, groups):
    """Body pairs ``(body, body)`` (None for the world) whose contacts the collision groups filter.

    ``usd_collision_groups.resolve_collision_groups`` gives the filtered pairs of shape prims. A body pair becomes a
    contact exclude when every pair of its colliders is filtered; a body pair with some filtered and some unfiltered
    collider pairs raises NotImplementedError, since an exclude acts on whole bodies. Pairs on one body never touch.
    """
    if not groups:
        return []
    owners = {shape.path: owner for owner, items in shapes.items() for shape, _, _ in items}
    colliders = defaultdict(int)
    for owner, items in shapes.items():
        colliders[owner] += sum(bool(collision) for _, _, collision in items)
    enabled = {shape.path for items in shapes.values() for shape, _, collision in items if collision}
    collections = {f'{path}.collection:colliders': {
        'includes': fields.get('collection:colliders:includes', ()),
        'excludes': fields.get('collection:colliders:excludes', ()),
        'expansionRule': fields.get('collection:colliders:expansionRule', 'expandPrims'),
        'includeRoot': fields.get('collection:colliders:includeRoot', False)} for path, fields in groups.items()}
    table = resolve_collision_groups(set(prims), set(owners), collections,
                                     {path: fields.get('physics:filteredGroups', ()) for path, fields in groups.items()})
    filtered = defaultdict(int)
    for first, second in table.filtered_pairs:
        pair = owners[first], owners[second]
        if first in enabled and second in enabled and pair[0] != pair[1]:
            filtered[tuple(sorted(pair, key=lambda owner: owner or ''))] += 1
    excludes = []
    for (first, second), count in sorted(filtered.items(), key=lambda item: (item[0][0] or '', item[0][1] or '')):
        if count != colliders[first] * colliders[second]:
            raise NotImplementedError(f'collision groups filter {count} of the {colliders[first] * colliders[second]} '
                                      f'collider pairs of {first or "the world"} and {second or "the world"}; a '
                                      'contact exclude acts on whole bodies')
        excludes.append((first, second))
    return excludes


def compile_usd(source):
    """Compile USDA text or a local .usda Path. Body poses define joint zero.

    Joint edges point from body0 (omitted for world) to body1. Generic joints
    use intrinsic XYZ slides then hinges in the child joint frame. An unbound
    rigid body is free. Paths, including joint axis suffixes, are MJCF names.
    A PhysicsCollisionGroup that filters every collider pair of two bodies
    becomes a contact exclude of those bodies (see ``_excludes``).
    Each force drive (PhysicsDriveAPI) becomes one actuator named
    ``<joint>:<axis>:drive``, in joint order; ``ctrl = 0`` holds the authored
    targets (see ``_actuator``).
    """
    layer = _Layer(source)
    stage = layer.read(str(source) if isinstance(source, Path) else '<memory>')
    if len(stage.scenes) > 1:
        raise NotImplementedError('multiple physics scenes')
    unit = stage.meters_per_unit
    poses, bodies, joints, shapes, groups = _objects(layer.prims, unit)
    root = ET.Element('mujoco')
    ET.SubElement(root, 'compiler', angle='radian')
    option = ET.SubElement(root, 'option', solver='CG', iterations='10', ls_iterations='4')
    ET.SubElement(option, 'flag', island='disable')
    if stage.scenes:
        scene, = stage.scenes
        option.set('gravity', _values(scene.gravity))
        if scene.timestep:
            option.set('timestep', str(scene.timestep))
    world = ET.SubElement(root, 'worldbody')
    up = _IDENTITY if stage.up_axis == 'Z' else np.array([1., 1., 0., 0.]) / math.sqrt(2)
    children = defaultdict(list)
    for path in bodies:
        parent = joints[path][2].get('physics:body0') if path in joints else None
        if parent is not None and parent not in bodies:
            raise ValueError(f'{path}: unresolved body0 {parent}')
        children[parent].append(path)
    equal = {}
    nodes = {None: world}
    driven = []

    def emit(parent):
        for path in children[parent]:
            relative = _relative(poses[parent or ''], poses[path])
            pos, quat = relative
            if parent is None:
                pos, quat = _math.rotate(pos, up), _math.quat_mul(up, quat)
            node = nodes[path] = ET.SubElement(nodes[parent], 'body', name=path, pos=_values(pos * unit),
                                              quat=_values(quat))
            if path not in joints:
                ET.SubElement(node, 'freejoint', name=path)
            else:
                name, rows, fields, drives = joints[path]
                anchor, frame = _frame(fields, relative, name)
                axes = {row.axis for row in rows if row.state != 'locked'}
                for axis, drive in drives:
                    if axis not in axes:
                        raise ValueError(f'{name}: drive {drive.axis} on a locked or missing axis {axis}')
                    driven.append((f'{name}:{axis}', drive))
                for row in rows:
                    if row.state == 'locked':
                        continue
                    axis = _math.rotate(np.eye(3)['XYZ'.index(row.axis[-1])], frame)
                    key = f'{name}:{row.axis}'
                    joint = ET.SubElement(node, 'joint', name=key, axis=_values(axis), pos=_values(anchor * unit),
                                          type='slide' if row.axis.startswith('trans') else 'hinge')
                    if row.state != 'free':
                        if row.low == row.high:
                            equal[key] = row.low
                            joint.set('range', f'{row.low} {math.nextafter(row.high, math.inf)}')
                        else:
                            joint.set('range', f'{row.low} {row.high}')
            fields = bodies[path]
            axes = fields.get('physics:principalAxes', _IDENTITY)
            body = UsdBody(fields.get('physics:mass'), fields.get('physics:density'),
                           fields.get('physics:centerOfMass'), fields.get('physics:diagonalInertia'),
                           _math.quat_to_mat(axes) if 'physics:principalAxes' in fields else None)
            mass = load_usd_compound_mass(body, [item[0] for item in shapes[path]], meters_per_unit=unit,
                                          kilograms_per_unit=layer.kilograms)
            tensor = mass.body_inertia
            ET.SubElement(node, 'inertial', pos=_values(mass.body_ipos), mass=str(mass.body_mass),
                          fullinertia=_values(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
            emit(path)

    emit(None)
    if len(nodes) != len(bodies) + 1:
        raise ValueError('cyclic body joints')
    for owner, items in shapes.items():
        for shape, quat, collision in items:
            size = shape.dimensions * unit
            size[0 if shape.kind == 'box' else 1:] *= .5
            pos = shape.poses[0].translation * unit
            if owner is None:
                pos, quat = _math.rotate(pos, up), _math.quat_mul(up, quat)
            ET.SubElement(nodes[owner], 'geom', type=shape.kind, name=shape.path, size=_values(size),
                          pos=_values(pos), quat=_values(quat),
                          contype=str(int(collision)), conaffinity=str(int(collision)))
    excludes = _excludes(layer.prims, shapes, groups)
    if excludes:
        contact = ET.SubElement(root, 'contact')
        for first, second in excludes:
            ET.SubElement(contact, 'exclude', body1=first or 'world', body2=second or 'world')
    if driven:
        actuators = ET.SubElement(root, 'actuator')
        for key, drive in driven:
            _actuator(actuators, key, drive, layer.kilograms)
    model = loader.compile_source(ET.tostring(root, encoding='unicode'))
    for key, value in equal.items():
        model.joint(key).range[:] = value
    return model


def compile_for(source, dtype):
    """Compile like compile_usd, then make joint ranges usable at the simulation dtype.

    The two-sided row builder multiplies inactive distances by zero. For
    float32 and float64, infinite range sides become the outermost
    representable coordinates of dtype to avoid inf * 0. A range that the
    dtype cannot represent, or collapses to a point, raises ValueError.
    Other dtypes return the compile_usd result unchanged.
    """
    model = compile_usd(source)
    if np.dtype(dtype) in (np.dtype(np.float32), np.dtype(np.float64)):
        bounds = model.jnt_range
        maximum = float(np.finfo(dtype).max)
        bounds[np.isposinf(bounds)] = maximum
        bounds[np.isneginf(bounds)] = -maximum
        with np.errstate(over='ignore'):
            rounded = bounds.astype(dtype)
        if (not np.isfinite(rounded).all() or np.any((bounds != 0) & (rounded == 0)) or
                np.any((bounds[:, 0] != bounds[:, 1]) & (rounded[:, 0] == rounded[:, 1]))):
            raise ValueError('joint range not representable at simulation precision')
    return model


def load_usd(source, nenv=1, device='reference', dtype=np.float32):
    """Return a reset Sim with the ordinary loader, plan and device dispatch.

    The model comes from compile_for, so missing range sides hold the
    outermost representable coordinates of dtype. The standalone
    compile_usd result retains IEEE infinities. ``dtype`` follows Sim:
    None means float32, and a dtype other than float32 or float64 raises
    InvalidTypeError before the stage is read.
    """
    device = canonical(device)
    # The same dtype rule as Sim: None is float32, anything else but float32 or float64 is InvalidTypeError.
    dtype = _real_dtype(dtype)
    model = compile_for(source, dtype)
    if not model.nv and device in ('sim', 'trn'):
        raise NotImplementedError('the NKI step requires at least one moving degree of freedom')
    return Sim(model, nenv=nenv, device=device, dtype=dtype)
