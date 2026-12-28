"""Tabulated angular intensity of point lights inside the lighting step (``Options.light_profiles``).

The light_profile intensity toward each surface point scales that light's contribution in the step's shading
(its visibility weight in material_lighting), so the step's attenuation, diffuse and highlight stay as they
are. A light has a position and a direction only: the profile's local +Z is the light direction and its
azimuth zero lies along cross(world Y, direction), or cross(world Z, direction) when the light points along Y.
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.render.lighting.render_shadow_step.static import POINT
from neuron_sim.render.wiring import tiles


def table(value, model):
    """``{light index: profile (H,W)}`` checked against ``model``: read-only ``lights`` and ``profiles``."""
    from neuron_sim.errors import OptionsError

    lights, profiles = [], []
    for light, profile in value.items():
        if isinstance(light, (bool, np.bool_)) or not isinstance(light, (int, np.integer)) \
                or not 0 <= light < model.nlight:
            raise OptionsError('render Options.light_profiles: light_profiles keys are light indices below '
                               f'{model.nlight}')
        if model.light_type[light] != POINT:
            raise OptionsError(f'render Options.light_profiles: light_profiles: light {light} is not a point light')
        try:
            profile = np.array(profile, float)
        except (TypeError, ValueError):
            raise OptionsError(f'render Options.light_profiles: light_profiles: light {light} needs a finite (H,W) '
                               'float profile') \
                from None
        if profile.ndim != 2 or not all(profile.shape) or not np.isfinite(profile).all():
            raise OptionsError(f'render Options.light_profiles: light_profiles: light {light} needs a finite (H,W) '
                               'profile')
        if np.any(profile < 0):
            raise OptionsError(f'render Options.light_profiles: light_profiles: light {light} needs nonnegative '
                               'intensities, got '
                               f'{profile[profile < 0].flat[0]!r}')
        # the step casts the profile to the Sim dtype, float32 by default: 1e39 would become an inf intensity
        with np.errstate(over='ignore'):
            bad = ~np.isfinite(profile.astype(np.float32))
        if bad.any():
            raise OptionsError(f'render Options.light_profiles: light_profiles: light {light} profile value '
                               f'{profile[bad].flat[0]!r} '
                               f'overflows float32; the largest value is {float(np.finfo(np.float32).max):g}')
        profile.setflags(write=False)
        lights.append(int(light))
        profiles.append(profile)
    return MappingProxyType({'lights': tuple(lights), 'profiles': tuple(profiles)})


def axes(direction):
    """Right-handed local-to-world rotations (...,3,3) whose local +Z is ``direction`` (...,3)."""
    forward = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    helper = np.where(np.abs(forward[..., 1:2]) < 0.99, [0., 1, 0], [0., 0, 1]).astype(forward.dtype)
    right = np.cross(helper, forward)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    return np.stack((right, np.cross(forward, right), forward), -1)


def run(chosen, light_xpos, light_xdir, position, normal, valid, visibility, device='reference'):
    """``visibility`` (E,...,L) with each profiled light scaled by its light_profile intensity, computed on
    ``device`` (the NumPy reference on ``'reference'``, else the kernel on tiles of pixels: ``tiles.run``)."""
    dtype = position.dtype
    visibility = visibility.copy()
    for light, profile in zip(chosen['lights'], chosen['profiles'], strict=True):
        rotation = axes(np.asarray(light_xdir, dtype)[:, [light]])
        shaded = tiles.run('light_profile', device, valid, position, normal, valid,
                           light_xpos=np.asarray(light_xpos, dtype)[:, [light]], light_xmat=rotation,
                           profile=profile[None].astype(dtype), env=('light_xpos', 'light_xmat'))
        visibility[..., light] *= shaded.intensity[..., 0]
    return visibility
