"""Every registered kernel built twice with the same configuration has the same build key.

``conv.Kernel.build_key`` names the compiled program, and every device compile cache is keyed by it. Built from a
new ``nki.jit`` function on every call, a kernel whose key held the function object compiled and loaded its program
again on every launch: on the chip 1.6 to 1.9 s a host-stage step (2026-12-29, speed1) and 3.8 s a cable material
transport step. The key now names the function by what its trace reads (``executor.program_key``).

The guard builds the kernel of every registered operator whose ``build`` takes the engine model (on the first of a
few shipped models it builds for), only counts (all 2) or nothing (its defaults), twice, with the model's cache
emptied in between so that the second build runs again: both builds have one key. Operators whose ``build`` needs other arguments, or builds that
do not give a ``conv.Kernel``, are not covered here; the per-step check of the simulated trainium runs
(``simulated_trainium.Runtime.recompiled``) covers the host-stage operators as they are launched.
"""

import inspect
import warnings
from types import SimpleNamespace
from unittest import mock

import pytest

MODELS = ('humanoid', 'constraints', 'sensor', 'actuator', 'tendon', 'convex')
_PROGRAM = SimpleNamespace(sbuf_allocated=None)


def _arguments(build, models):
    required = [item for item in inspect.signature(build).parameters.values()
                if item.default is item.empty and item.kind in (item.POSITIONAL_ONLY, item.POSITIONAL_OR_KEYWORD)]
    if not required:
        return [()]
    if required[0].name in ('m', 'model'):
        return [(model,) for model in models] if len(required) == 1 else []
    if required[0].name.startswith('n') and all(item.annotation in (int, item.empty) for item in required):
        return [(2,) * len(required)]
    return []


@pytest.mark.simulator
def test_every_kernel_built_twice_compiles_once():
    from neuron_sim.runtime import device, loader
    from tests.support import fixtures
    from tests.support.simulated_trainium import trainium

    models = [loader.put_model(fixtures.model(name)) for name in MODELS]
    covered, changed, compiles = [], [], []
    with trainium(), mock.patch.object(device, '_compile', lambda kernel: compiles.append(kernel) or _PROGRAM):
        _build_all(models, covered, changed, compiles)
    assert not changed, f'{len(changed)} kernels compile again when built again: {changed}'
    assert len(covered) >= 300 and 'cable_material_transport' in covered, len(covered)


def _build_all(models, covered, changed, compiles):
    """Build each covered kernel twice and pass both builds through the standalone launch's program cache
    (``executor._compiled``), the compile itself replaced by a count."""
    from neuron_sim import ops
    from neuron_sim.runtime import conv, executor

    for name in ops.names(internal=True):
        try:
            module = ops.locate(name, 'kernel')
        except ops.MissingOperator:
            continue
        build = getattr(module, 'build', None)
        if not callable(build):
            continue
        for arguments in _arguments(build, models):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    first = build(*arguments)
                    for model in arguments:
                        if hasattr(model, '_tables'):
                            model._tables.clear()
                    second = build(*arguments)
            except Exception:  # noqa: BLE001 - a build that refuses this configuration is not covered
                continue
            if isinstance(first, conv.Kernel):
                covered.append(name)
                compiles.clear()
                executor._compiled(first)
                executor._compiled(second)
                if first.build_key != second.build_key or len(compiles) > 1:
                    changed.append(name)
            break


@pytest.mark.simulator
@pytest.mark.parametrize('name', ('pbd_area_step', 'pbd_shear', 'pbd_triangle_conformal', 'pbd_face_orientation',
                                  'pbd_vector_angle_limits', 'pbd_isometric_bend', 'pbd_strain_limit', 'pbd_dihedral',
                                  'pbd_volume_step', 'pbd_tet_shear', 'pbd_principal_limits',
                                  'pbd_orientation_barrier'))
def test_an_operator_called_again_on_trainium_compiles_nothing(name):
    """The PBD operators of tests/pbd/core/test_pbd_term_trajectory.py, two steps of its scene on the simulated
    trainium (each step one call through ``ns.ops`` or the term glue): every program is compiled in the first step,
    and the second compiles none. Each of them built a new kernel per call, so each chip step compiled again (90
    minutes for the fifty steps of ``pbd_tet_shear``)."""
    from tests.pbd.core.test_pbd_term_trajectory import scene
    from tests.support.simulated_trainium import trainium

    with trainium() as runtime:
        position, velocity, step, _ = scene(name, 'trainium')
        position, velocity = step(position, velocity)
        first = len(runtime.compiles)
        step(position, velocity)
    assert first and runtime.operators >= 2, (first, runtime.operators)
    assert len(runtime.compiles) == first, [signature[0] for signature, _ in runtime.compiles[first:]]


@pytest.mark.simulator
def test_a_kernel_built_from_keywords_compiles_once_per_mesh():
    """``cloth_mass_load`` (built per environment and step by the cloth weight term, from keyword arguments the
    registry guard above does not make): the same faces build one program, other faces another (5.7 s a step on the
    chip for an 11 x 11 sheet while each build compiled)."""
    import numpy as np

    from neuron_sim import ops

    module = ops.locate('cloth_mass_load', 'kernel')
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    first, second = (module.build(faces=value, nvertex=4) for value in (faces, faces.copy()))
    assert first.function is not second.function and first.build_key == second.build_key
    assert module.build(faces=faces[:, [0, 2, 1]], nvertex=4).build_key != first.build_key
