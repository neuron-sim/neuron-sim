"""Path traced images and passes of every model camera: the batched wavefront driver behind sim.query('pathtrace')."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace',
    summary='Path trace every camera of a batch of environments (diffuse, glossy, metal, smooth and rough glass '
            'and textured surfaces with normal maps and alpha cutouts; point, spot, directional, sun, emissive '
            'area and environment lights) and return linear and sRGB images, albedo, normal, depth and '
            'segmentation passes, and denoised and tone-mapped images.',
    reference=('render',),
    kernel=('render', 'resident'),
    static=(),
    host=('Stages', 'trace', 'finish', 'compact', 'nearest'),
    device_entry='render',
    reference_entry='render',
    status='chip',
    internal=False,
)
