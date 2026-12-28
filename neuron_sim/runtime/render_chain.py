"""Model-local, ordered raster passes for a whole simulation step."""

from dataclasses import dataclass, field

from neuron_sim.render.core.raster import static as raster
from neuron_sim.render.lighting.render_light_step import static as render_light_step
from neuron_sim.render.texture.render_texture_step import static as render_texture_step
from neuron_sim.types import Binding

IMAGES = ('raster_depth', 'raster_geomid', 'raster_normal', 'raster_rgb')
DIAGNOSTICS = ('flags', 'overflow_count')
UV = render_texture_step.FIELDS[1]
_PASSES = {module.BINDING.segment: module.BINDING for module in (raster, render_light_step, render_texture_step)}


@dataclass(frozen=True)
class RenderChain:
    """Pass original bindings to step_extension.enable, raster first.

    Texture requires an explicit raster_uv batch at enable/bind_batch time.
    It is an input, not a raster output. Only the last versions of outputs
    are published, once per whole step, never on forward-only calls.

    ``host`` names passes that run their reference on the host on devices
    ``"simulator"`` and ``"trainium"`` (the record says ``execution="host"``)
    instead of their kernel: passes whose model statics select an insert or a
    variant that only the reference composes (the operators it calls launch
    their kernels on the Sim's device). On trainium the pass reads a host copy
    of the resident batch and its images go back into the frame between the
    kernels of the other passes (``launcher._run_host_pass``).
    """

    bindings: tuple[Binding, ...]
    outputs: tuple[str, ...] = IMAGES
    host: tuple[str, ...] = field(default=(), kw_only=True)

    @property
    def inputs(self):
        return (UV,) if render_texture_step.BINDING in self.bindings else ()

    def validate(self, model):
        if not model.ncam:
            raise ValueError('render chain requires a camera')
        if not isinstance(self.bindings, tuple) or not self.bindings or self.bindings[0] != raster.BINDING:
            raise ValueError('render chain requires the original raster producer first')
        seen = set()
        for binding in self.bindings:
            if not isinstance(binding, Binding) or _PASSES.get(binding.segment) != binding:
                raise ValueError(f'invalid render binding: {binding}')
            if binding.segment in seen:
                raise ValueError(f'duplicate render pass: {binding.segment}')
            seen.add(binding.segment)
        if not isinstance(self.outputs, tuple) or not self.outputs or set(self.outputs) - set(IMAGES):
            raise ValueError(f'invalid render outputs: {self.outputs}')
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError('duplicate commit in render chain')
        if not isinstance(self.host, tuple) or set(self.host) - seen:
            raise ValueError(f'host passes outside the render chain: {self.host}')
