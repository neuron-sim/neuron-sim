"""Trainium: the restore of a 64 x 64 sheet (``cloth_batch_state.build`` splits it into leaf kernels,
``cloth_batch_state._leaves``) on a NeuronCore, against the reference: the same bits.

The leaves read their tables a block at a time from HBM with DMA copies, search identities with Vector searches
(``nisa.nc_find_index8``) and gather with GpSimd gathers (``nisa.nc_n_gather``). Each leaf is compiled and launched
on its own (``device._launch``), its outputs read back for the leaves after it. On the simulator the 64 x 64
restore gave the reference's bits (by hand, about ten minutes; ``tests/cloth/core/test_cloth_sheet_sizes.py``
runs 21 x 21 and 24 x 24).

Written before a chip run: this case has not run on a NeuronCore yet.
"""

import numpy as np
import pytest

from tests.cloth.core.test_cloth_sheet_sizes import LARGEST, restored

pytestmark = pytest.mark.chip


class _Owner:
    """The executable cache ``device._launch`` asks its model for."""

    def __init__(self):
        self.tables = {}

    def cache(self, key, factory):
        if key not in self.tables:
            self.tables[key] = factory()
        return self.tables[key]


def _chip(owner):
    from neuron_sim.runtime import device as _device

    def launch(leaf, *args):
        data = _device.DeviceData(len(args[0]), np.float32, {}, {}, {})
        # the compiled program names its inputs by ``input_names`` (a leaf's ``reads`` are arg0, arg1, ...), as
        # ``device._compile`` binds them
        names = leaf.reads if leaf.input_names is None else leaf.input_names
        for name, array in zip(names, args, strict=True):
            data.fields[name] = (array.shape[1:], array.dtype)
            data.tensors[name] = [_device._upload_batch(array, name, None)]
        for name in leaf.writes:
            if name in data.tensors:
                # an input the leaf also writes (``old_labels``): device._launch writes it into a spare tensor
                # and swaps, as for a resident field
                continue
            rows, width, integer = leaf.cloth_outputs[name]
            data.fields[name] = ((1, rows, width), np.dtype(np.int32 if integer else np.float32))
            data.tensors[name] = [None]
        launches = []
        _device._launch(owner, data, leaf, launches)
        assert launches and all(event['executed'] == 'chip' for event in launches)
        return tuple(_device.read_field(data, name) for name in leaf.writes)

    return launch


def test_restore_of_the_largest_sheet_on_trainium():
    restored(LARGEST, _chip(_Owner()))
