"""Gas leaking through the gaps of failed stitches between closed cloth chambers: a cloth term that runs
after each step, on the stitch damage the step wrote.

Constants ``sides`` (as for cloth_chamber_exchange), ``openings`` ((S, 2) chamber pair of each material
seam, -1 the exterior), ``width`` (strip width per seam: one value or one per material seam),
``permeability`` (conductance per unit area: one value or one per material seam) and
``external_pressure``. Stitch points are the seam edges at the model's seam coordinates; only fully
failed stitches (``seam_damage`` 1) open. Needs the field ``cloth_gas`` (the amount pV per chamber).
Writes the gas and adds the pressure loads to ``cloth_applied_force``, which the next step applies.

With ``cloth_chamber_exchange`` among the terms too, the vent writes the gas only: the exchange adds the
pressure load of the gas before the next step, so the shell carries one pressure load per step, not two.

The operator runs on the Sim's device: on ``"cpu"`` its NumPy reference, one environment at a time; elsewhere its
kernel, which has no array-level entry: it is built once per slot topology (the live faces, chamber sides, seam
edges, openings, stitch coordinates and widths of a row, kept on the model) and launched with ``ops.launch`` on the
rows that share it.
"""

import hashlib
from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, seam_id, seam_edges, position, gas, damage, total, sides, openings, width,
        permeability, external_pressure):
    model, options = _glue.cloth(sim)
    press = not _exchanged(options)
    dt = _glue.timestep(sim)
    gas = np.array(gas)
    rows = [_topology(model, face_id[row], faces[row], seam_id[row], seam_edges[row], sides, openings, width)
            for row in range(len(count))]
    if sim._device != 'reference':
        results = _launch(sim, rows, count, position, gas, damage, permeability, dt, external_pressure, seam_id, model)
    for row, topology in enumerate(rows):
        live, seams = count[row], seam_id[row]
        if sim._device != 'reference':
            row_gas, node_force = results[row]
        else:
            result = ops.reference('cloth_seam_vent')(
                position[row:row + 1, :live], gas[row], damage[row:row + 1],
                _glue.by_id(permeability, seams, model.nseam), dt, external_pressure, **topology)
            row_gas, node_force = result.gas[0], result.node_force
        gas[row] = row_gas
        if press:
            total = _glue.add_force(total, row, live, node_force)
    return {'gas': gas, 'total': total}


def _topology(model, order, faces, seams, edges, sides, openings, width):
    """The slot topology of one row, as the operator's keyword arguments."""
    return dict(faces=faces, sides=_glue.by_id(sides, order, model.nface), edges=edges,
                coordinate=model.binding.coordinate[seams], width=_glue.by_id(width, seams, model.nseam),
                openings=_glue.by_id(openings, seams, model.nseam))


class _Topology(SimpleNamespace):
    """The model the kernel's ``build`` specialises on; its programs are kept on the Sim's model."""

    def cache(self, key, factory):
        return factory()


def _kernel(sim, topology, nvertex):
    arrays = {name: np.ascontiguousarray(value) for name, value in topology.items()}
    digest = hashlib.sha256(repr(nvertex).encode())
    for name, value in arrays.items():
        digest.update(f'{name}{value.dtype}{value.shape}'.encode())
        digest.update(value.tobytes())
    return sim._model.cache(('cloth_seam_vent', digest.hexdigest()), lambda: ops.build(
        'cloth_seam_vent', _Topology(nvertex=int(nvertex), **arrays)))


def _launch(sim, rows, count, position, gas, damage, permeability, dt, external_pressure, seam_id, model):
    """``{row: (gas (chamber,), node_force (1, live, 3))}`` from the kernel, one launch per shared topology."""
    dtype = position.dtype
    groups = {}
    for row, topology in enumerate(rows):
        kernel = _kernel(sim, topology, count[row])
        groups.setdefault(id(kernel), (kernel, int(count[row]), topology, []))[3].append(row)
    results = {}
    for kernel, live, topology, members in groups.values():
        members = np.asarray(members)
        nface, nseam = len(topology['faces']), len(topology['edges'])
        ports = {'position': position[members, :live], 'gas': gas[members],
                 'damage': np.asarray(damage[members], dtype),
                 'permeability': np.stack([np.broadcast_to(np.asarray(_glue.by_id(
                     permeability, seam_id[row], model.nseam), dtype), (nseam,)) for row in members]),
                 'dt': np.full((len(members), 1), dt, dtype),
                 'external_pressure': np.broadcast_to(np.asarray(external_pressure, dtype), (len(members), 1)),
                 'active': np.ones((len(members), nface), bool)}
        names = kernel.input_names or kernel.reads
        outputs = ops.launch(kernel, device=sim._device, **{name: ports[name] for name in names})
        for index, row in enumerate(members):
            results[row] = (outputs['gas'][index].reshape(gas.shape[1:]).astype(dtype),
                            outputs['node_force'][index].reshape(1, live, 3).astype(dtype))
    return results


def _exchanged(options):
    """Whether ``cloth_chamber_exchange`` is among the terms of the cloth ``options`` (names or ``ops.Use``)."""
    for item in getattr(options, 'terms', ()) or ():
        name = item.name if isinstance(item, ops.Use) else item
        if isinstance(name, str) and ops.get(name).name == 'cloth_chamber_exchange':
            return True
    return False
