"""One resident cloth update on a validated cloth snapshot."""

from dataclasses import replace

import nki
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.loads.cloth_aero_load import kernel as cloth_aero_load
from neuron_sim.cloth.core.cloth_full_step import kernel as cloth_full_step
from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_step_entry import host

BINDING = replace(state.BINDING, segment='cloth_step_entry')
_FACE = ('wind', 'density', 'normal_coeff', 'tangent_coeff', 'lame_lambda', 'lame_mu')


def bind(model, **parameters):
    """Freeze shared material-order parameters (``host.bind_material``) for the device launch."""
    return batch.Bound(host.bind_material(model, **parameters))


def _reference_tables(model):
    """The material rest shape the face kernels read, float32 columns: ``reference_faces`` (3 F,) the material
    vertex of each face corner and ``reference_vertices`` (3 V,) the rest position of each material vertex."""
    return dict(reference_faces=np.asarray(model.binding.initial.faces, np.float32).reshape(-1),
                reference_vertices=np.asarray(model.reference, np.float32).reshape(-1))


def _face_pass(cx, model, chunk=None, live=None, store=None):
    """Membrane and air forces of the faces in storage order, at their corners: ``({'corners', 'air'},
    endpoints, ids)``, both (3 F, 3) with corner j of face slot s at row 3 s + j, the corner node slots as one
    column and the stored identities.

    The face parameters are gathered by ``face_id``, the rest corners through the material face table and the
    corner states by ``faces`` (``batch._gather``), so the faces need a few bytes each in a partition, not a
    face x node table; any of these fields may be a table in HBM (``batch.Table``). ``chunk`` evaluates the faces
    that many at a time (``batch._chunks``); no value changes. ``live``, a (F, 1) material-order mask, scales the
    moduli and the air density of each face. ``store`` as ``batch._blocks``'s."""
    fields = cx.fields
    ids = fields['face_id']
    references = fields['faces']
    endpoints = batch._endpoints(cx, references)

    def emit(start, count):
        # the corners as private nodes in corner-major order (``batch._corner_ends``): corner j of face s at row
        # j count + s, so the emitters read and sum each corner as one run of rows
        virtual = np.arange(3 * count).reshape(3, count).T
        part = batch._rows(cx, ids, start, count)
        ends = batch._corner_ends(cx, references, start, count)
        # the gathers by one row tile from tables of one row count share their block masks (batch._gather_many)
        gathered = batch._gather_many(cx, [fields[name] for name in _FACE] + ([] if live is None else [live]), part)
        cx.fields = dict(zip(_FACE, gathered, strict=False))
        if live is not None:
            mask = gathered[-1]
            for name in ('lame_lambda', 'lame_mu', 'density'):
                cx.issue('mul', cx.fields[name], cx.fields[name], mask)
            cx.release(mask)
        corners = batch._corner_major(cx, batch._gather(cx, fields['reference_faces'], part, 3))
        cx.fields['reference'] = batch._gather(cx, fields['reference_vertices'], corners, 3)
        cx.fields.update(zip(('position', 'velocity'),
                             batch._gather_many(cx, [fields['position'], fields['velocity']], ends), strict=True))
        # the (F, 9) corner forces of each face are the (3 F, 3) rows in storage order: one reshape
        corners = batch._flat(cx, cloth_full_step._membrane_forces(cx, virtual), 3)
        cx.fields['active'] = cx.binary('fill', cx.fields['density'], 1.)
        for name in cloth_aero_load.BINDING.writes:
            cx.fields[name] = cx.temp(3 * count if name == 'node_force' else count,
                                      1 if name in ('area', 'valid') else 3)
        cloth_aero_load.emit(cx, virtual.tolist())
        air = batch._interleave(cx, cx.fields['node_force'], 3)
        cx.fields = fields
        return dict(corners=corners, air=air)

    return batch._blocks(cx, model.nface, chunk, emit, store), endpoints, ids


def _faces(cx, model, nodes, chunk=None, live=None):
    """``_face_pass``, its corner forces summed onto the node slots ``nodes`` (all of them) over the material
    fans (``batch._fan_sums``): ``(corners, wind, membrane)``."""
    outputs, endpoints, ids = _face_pass(cx, model, chunk, live)
    corners, air = outputs['corners'], outputs['air']
    known = cx.binary('ge', cx.fields['node_id'].cols(0), 0.)
    vertex = cx.select(known, cx.fields['node_id'].cols(0), 0.)
    slots = batch._inverse(cx, ids)
    wind, membrane = batch._fan_sums(cx, model.binding, 'face', (air, corners), endpoints, slots, vertex, known,
                                     nodes)
    batch._release(cx, known, vertex, slots)
    return corners, wind, membrane


def emit(cx, model, chunk=None):
    """Gather the current fans before evaluating any load or advancing any node; ``chunk`` as in ``_faces``."""
    fields = cx.fields
    nodes = batch._index(cx, model.nnode)
    live = batch._prefix(cx, nodes, fields['count'])
    loads = batch._emit_loads(cx, model.binding, batch._STEP_LOADS, chunk)
    result = {}
    if model.nface:
        result['triangle_force'], external, membrane = _faces(cx, model, nodes, chunk)
    else:
        external = cx.binary('fill', fields['position'], 0.)
    if model.nseam:
        result.update(point_force=loads['seam_point_force'], seam_active=loads['seam_active'],
                      seam_damage=loads['seam_damage'])
        cx.issue('add', external, external, loads['seam_node_force'])
    result['external_force'] = external
    total = cx.binary('add', external, membrane) if model.nface else external
    if model.nhinge:
        result.update(bending_force=loads['hinge_force'], rest_angle=loads['hinge_rest_angle'])
        total = cx.binary('add', total, loads['hinge_node_force'])
    cx.fields = dict(fields, external_force=total, fixed=cx.select(live, fields['fixed'], 1.),
                     velocity=batch._choose(cx, live, fields['velocity'], 0.), target_position=fields['position'],
                     target_velocity=cx.binary('fill', fields['velocity'], 0.))
    empty = np.empty((0, 3), int)
    motion = cloth_node_step.emit(cx, (model.nnode, empty, empty))
    result.update(zip(cloth_node_step.BINDING.writes, motion, strict=True))
    result['velocity'] = batch._choose(cx, live, result['velocity'], fields['velocity'])
    cx.fields = fields
    return result


def build_resident(m, G=1):
    """Adapt the model-local material binding to the public device schedule."""
    from neuron_sim.runtime.plan import declarations
    from neuron_sim.cloth.core import cloth_resident

    material = next((item.material for item in declarations(m) if getattr(item, 'binding', None) == BINDING
                     and hasattr(item, 'material')), None)
    plan = cloth_resident.build(batch.Bound(material if material is not None else m.stat[BINDING.segment]), G)
    return cloth_resident.public_plan(plan)


def build(m, G=1, *, applied=False):
    """LocalPlan of the resident cloth leaves (``cloth_resident.build``), launched on each physical batch.

    The simulator runs the very kernels of the trainium program (faces, history, nodes) on host arrays, so the two
    devices give the same bits. ``run(data, launch, applied=None)`` advances ``data``; with ``applied`` the plan
    takes ``cloth_applied_force`` (nenv, nnode, 3), as the wired cloth step does, and ``run`` returns the advanced
    data and the committed field (zero)."""
    from neuron_sim.cloth.core import cloth_resident

    bound = m if isinstance(m, batch.Bound) else bind(m)
    model = bound.model[0]
    if not model.nnode:
        raise ValueError('cloth advancement requires node capacity')
    plan = cloth_resident.build(bound, G, applied=applied)
    program = plan.program

    def run(data, launch=None, applied=None):
        if type(data) is not model.data_class or data.dtype != np.float32 or not data.nenv:
            raise ValueError('expected nonempty float32 data from this cloth binding')
        if (applied is None) == (cloth_resident.APPLIED in plan.binding.reads):
            raise ValueError('cloth_applied_force is given exactly when the plan is built with applied=True')
        if launch is None:
            def launch(kernel, *args):
                return nki.simulate(kernel.function)(*args)
        values = {name: getattr(data, name) for name in state.STATE}
        for name, array in plan.parameters.items():
            values[name] = np.broadcast_to(array, (data.nenv, *array.shape))
        if model.nface:
            values['face_live'] = np.ones((data.nenv, model.nface), np.int32)
        if applied is not None:
            values[cloth_resident.APPLIED] = np.asarray(applied, np.float32).reshape(data.position.shape)
        rows = np.arange(data.nenv + (-data.nenv) % 128).reshape(-1, 128)
        rows[rows >= data.nenv] = 0
        for leaf in program.steps:
            kernel = leaf.kernel
            parts = {port: [] for port in kernel.writes}
            for indices in rows:
                args = tuple(np.ascontiguousarray(values[leaf.inputs[port]][indices], dtype).reshape(shape)
                             for port, shape, dtype in zip(kernel.input_names, kernel.shapes, kernel.dtypes,
                                                           strict=True))
                outputs = launch(kernel, *args)
                repair = getattr(kernel, 'repair', None)
                if repair is not None and np.any(np.asarray(outputs[kernel.writes.index(repair[0])]) != 0):
                    # the block schedule left out rows of this batch: the leaf's full version, same inputs
                    # (resident_plan.repair_of)
                    redone = dict(zip(repair[1].writes, launch(repair[1], *args), strict=True))
                    outputs = tuple(redone.get(port, output) for port, output in zip(kernel.writes, outputs,
                                                                                       strict=True))
                for port, output in zip(kernel.writes, outputs, strict=True):
                    parts[port].append(np.asarray(output).reshape(128, -1))
            for port, chunks in parts.items():
                value = leaf.outputs[port]
                values[value] = np.concatenate(chunks)[:data.nenv].reshape(data.nenv, *program.specs[value].shape)
        committed = {}
        for name in BINDING.writes:
            old = getattr(data, name)
            committed[name] = (values[program.commits[name]].reshape(old.shape).astype(old.dtype, copy=False)
                               if name in program.commits else old.copy())
        result = data.replace(**committed)
        if applied is None:
            return result
        return result, values[program.commits[cloth_resident.APPLIED]].astype(np.float32, copy=False)

    return _conv.LocalPlan(run)
