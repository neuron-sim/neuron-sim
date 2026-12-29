"""Progressive closure of compliant material stitches on reference curves."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_zip_front",
    summary="Zipper front that progressively closes compliant midpoint stitches between two reference curves, carrying multiplier history.",
    reference=("ZipFront", "pbd_zip_front"),
    kernel=("build", "ZipHistory", "ZipFront", "Model", "BINDING", "emit", "prepare", "unpack", "pbd_zip_front"),
    static=("ZipHistory",),
    host=(),
    device_entry="pbd_zip_front",
    status="chip",
    internal=False,
)
