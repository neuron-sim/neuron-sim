"""Camera clip planes for the raster (``Options.clip``): raster_clip replaces raster.

With ``clip`` set, the raster pass of the Sim's step on the host (the render chain's lit and textured frame,
and the shadow step's frame) renders through raster_clip; ``camera.render()`` and
``sim.query('batch_camera')`` ignore clip. In the step a primitive or curved hit counts only when its axial
depth lies in the camera's closed [near, far] interval, so what lies behind a clipped surface shows through.
The published images keep their layout. On every device the raster pass runs on the host (``RenderChain.host``;
on trainium between the resident passes), and on cpu and the simulator the shadow step its host form (trainium
refuses clip next to shadows); on cpu it renders with raster_clip's NumPy reference, on the simulator and trainium
it launches the raster_clip kernel.

``clip`` is (C,2): per camera the near and far axial distances in world units, ``0 <= near <= far``.
"""

from neuron_sim import ops
from neuron_sim.render.core.raster_clip.static import make_raster_clip
from neuron_sim.render.wiring import statics


def table(value, model):
    """``clip`` checked against ``model``: a read-only (C,2) float64 table."""
    from neuron_sim.errors import OptionsError

    try:
        return make_raster_clip(model, value, 'float64')
    except ValueError as error:
        raise OptionsError(f'render Options.clip: clip: {error}') from None


def run(m, d, clip):
    """The raster frame of ``d`` rendered with the clip table ``clip``, on the device the selections were attached
    on (``statics.device``): the NumPy reference on ``"reference"``; on a device the operator's kernel (an image
    leaf with no array-level entry), built for ``m`` and the table and launched there on the frame's batch."""
    device = statics.device(m)
    if device == 'reference':
        return ops.reference('raster_clip')(m, d, clip)
    from neuron_sim.runtime import executor

    kernel = ops.build('raster_clip', m.cast(d.dtype), clip)
    with executor.using(device) as scope:
        result = kernel.simulate(d)
    if device == 'trn' and not scope.launches:
        raise ops.DeviceUnavailable('raster_clip: device="trainium" was asked for but no kernel launch reached the '
                                    'device')
    return result
