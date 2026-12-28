"""Fatigue membrane in the cloth step: ``Options(membrane='cyclic_damage')``.

The membrane force replaces the SVK force; the strain-reversal history is read from and written to the
step's ``previous``, ``direction``, ``reversal`` and ``damage`` fields. Parameters ``warp``, ``weft`` and
``shear`` (one value or (F,)), ``rate`` and optionally ``residual`` (one value, (3,) per strain mode
Euu, Evv, 2Euv, (F,) per face, or (F, 1) or (F, 3)). Arrays with a leading face axis are in material face
order. A 1-D array of length three is always per mode; on a mesh of three faces give a per-face value as
(F, 1).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft', 'shear', 'rate')
ACCEPTED = ('residual',)
HISTORY = ('previous', 'direction', 'reversal', 'damage')
MODES = ('rate', 'residual')


def _per_mode(value, order, nface):
    """``rate`` or ``residual`` in the slot order ``order``, shaped to broadcast to (face, 3).

    A (F,) value is per face and gains a trailing axis; (3,) is per mode and is never reordered."""
    array = np.asarray(value)
    if array.ndim == 1 and array.shape[0] == nface and nface != 3:
        array = array[:, None]
    return _glue.by_face(array, order, nface, rank=1)


def step(mesh, wiring, data, result, fields, row):
    count, order = data.count[row], data.face_id[row]
    values = {key: _per_mode(value, order, mesh.nface) if key in MODES else _glue.by_id(value, order, mesh.nface)
              for key, value in wiring.parameters_of('cloth_cyclic_damage').items()}
    history = ops.reference('cloth_cyclic_damage', 'CyclicHistory')(
        *(getattr(data, name)[row:row + 1] for name in HISTORY))
    membrane = ops.run(
        'cloth_cyclic_damage', _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count],
        data.faces[row], values.pop('warp'), values.pop('weft'), values.pop('shear'), values.pop('rate'), history,
        **values, device=wiring.device)
    result.triangle_force[row] = membrane.face_force[0]
    for name, value in zip(HISTORY, membrane.history, strict=True):
        getattr(result, name)[row] = value[0]
