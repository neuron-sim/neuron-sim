"""Texture lookups of the texture step, switched on with ``Options.texture_lookup`` (model statics).

With a lookup other than 'mip' selected, render_texture_step takes the colour of each hit pixel, and whether
it was sampled, from :func:`run` instead of texture_mip_sample over the model's own textures; the step then
modulates its frame as it always does (misses black, unsampled hits unchanged). The tables come from
``Options.texture_tables``. On the host only: on reference, and on sim and trn, where render_texture_step runs its
reference on the host (``RenderChain.host``; on trn between the resident passes) and the lookup launches its kernel
on tiles of pixels (``tiles.run``), with the tables in on-chip memory of every partition (a table larger than a
partition raises ``CapacityError`` at attach, ``neuron_sim.render.wiring.capacity``).

atlas        material_atlas: per-material bindings into a packed multi-level atlas at ``raster_uv`` (the
             colour channel).
anisotropic  texture_anisotropic: per-geom atlas rectangles filtered along the footprint of the UV
             derivatives given with the tables.
triplanar    texture_triplanar: three world-axis projections of the surface the frame shows (its depth,
             normals and camera poses); ``raster_uv`` is not read.
sequence     texture_sequence: the frames of a texture sequence at the time of the step, on the chosen geoms.
tile_set     texture_tile_set: sparse UV tiles, each with its own mip chain, filtered with a fixed footprint.
"""

from neuron_sim.render.wiring import material_atlas as wiring_material_atlas
from neuron_sim.render.wiring import statics
from neuron_sim.render.wiring import texture_anisotropic as wiring_texture_anisotropic
from neuron_sim.render.wiring import texture_sequence as wiring_texture_sequence
from neuron_sim.render.wiring import texture_tile_set as wiring_texture_tile_set
from neuron_sim.render.wiring import texture_triplanar as wiring_texture_triplanar

# Options.texture_lookup value -> the operator that replaces the step's lookup
OPERATORS = {'atlas': 'material_atlas', 'anisotropic': 'texture_anisotropic', 'triplanar': 'texture_triplanar',
             'sequence': 'texture_sequence', 'tile_set': 'texture_tile_set'}
_MODULES = {'atlas': wiring_material_atlas, 'anisotropic': wiring_texture_anisotropic,
            'triplanar': wiring_texture_triplanar, 'sequence': wiring_texture_sequence,
            'tile_set': wiring_texture_tile_set}


# the lookups whose tables hold per-environment entries, checked against the Sim's environment count
_BATCHED = ('anisotropic', 'sequence')


def selection(options, model, nenv=None):
    """Model statics of the selected lookup: ``texture_lookup`` and its checked ``texture_tables``.

    ``nenv``, the Sim's environment count, checks the per-environment entries of the anisotropic and sequence
    tables when the options are attached instead of at the first step."""
    lookup = getattr(options, 'texture_lookup', 'mip')
    if lookup == 'mip':
        return {}
    tables = getattr(options, 'texture_tables', None) or {}
    build = _MODULES[lookup].table
    return {'texture_lookup': lookup,
            'texture_tables': build(tables, model, nenv) if lookup in _BATCHED else build(tables, model)}


def selected(model):
    """True when a texture lookup other than the step's own is switched on."""
    return statics.selected(model, 'texture_lookup') is not None


def run(m, d, hit):
    """``(rgb (E,C,H,W,3), sampled (E,C,H,W))`` of the selected lookup for the ``hit`` pixels of the frame."""
    lookup = statics.selected(m, 'texture_lookup')
    return _MODULES[lookup].run(statics.selected(m, 'texture_tables'), m, d, hit)
