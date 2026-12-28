"""Several environments per SBUF partition in the whole fused step."""

import re

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.sim import Sim
from tests.runtime.fused.test_fused_collision import scene
from tests.runtime.fused.test_fused_step import identical, validation
from tests.support import fixtures as testing

FOOTPRINT_KEYS = {'envs_per_partition', 'substeps', 'sbuf_bytes', 'identity_bytes', 'capacity', 'bytes_per_env',
                  'packed', 'slots', 'constants_bytes', 'state_bytes', 'largest', 'early_stores'}


@pytest.fixture(autouse=True)
def enable_fusion():
    with plan.fused():
        yield


def short(name):
    """The validation model with one solver iteration and a short line search."""
    source = validation(name)
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    return source


def prepare(name, size):
    source = short(name)
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, testing.states(source, size, 14), model, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('name,size,K', [('humanoid', 7, 1), ('humanoid', 300, 1), ('boxstack', 3, 1),
                                         ('pendula', 129, 1), ('humanoid', 7, 2)])
def test_two_per_partition_matches_one(name, size, K):
    """Packing two environments per partition gives the same bytes as one."""
    from neuron_sim.runtime.fused import fused_step

    model, data = prepare(name, size)
    if fused_step.max_envs_per_partition(model, K, limit=2) < 2:
        pytest.skip(f'{name}: two environments per partition do not fit SBUF with substeps={K}')
    single = fused_step.build(model, K=K)
    double = fused_step.build(model, G=2, K=K)
    assert (double.G, double.reads, double.writes) == (2, single.reads, single.writes)
    identical(vars(single.simulate(data)), vars(double.simulate(data)), single.writes)


@pytest.mark.simulator
@pytest.mark.parametrize('name,G', [('humanoid', 64), ('mujoco_humanoid', 2)])
def test_refusal_names_largest_fit(name, G):
    """A count that does not fit is refused with the largest count that does."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    _, model = scene(name)
    with pytest.raises(_conv.CapacityError) as caught:
        fused_step.build(model, G=G)
    best = fused_step.max_envs_per_partition(model, limit=G - 1)
    assert 1 <= best < G
    message = str(caught.value)
    assert message.startswith(f'envs_per_partition={G} does not fit SBUF (')
    assert re.search(rf'the largest that fits this step with substeps=1 is {best}$', message), message
    assert isinstance(caught.value.__cause__, _conv.CapacityError)
    assert fused_step.build(model, G=best).G == best


@pytest.mark.simulator
def test_one_per_partition_keeps_message(monkeypatch):
    """With one environment per partition the capacity error is unchanged."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('pendula', 1)
    monkeypatch.setattr(_conv, 'CAPACITY', 1)
    with pytest.raises(_conv.CapacityError) as caught:
        fused_step.build(model)
    assert 'envs_per_partition' not in str(caught.value)


@pytest.mark.simulator
def test_largest_fit_is_consistent():
    """The largest count builds, the next one does not, and smaller limits cap the answer."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('humanoid', 1)
    best = fused_step.max_envs_per_partition(model)
    assert 1 <= best <= 8
    kernel = fused_step.build(model, G=best)
    assert kernel.footprint['sbuf_bytes'] + kernel.footprint['identity_bytes'] <= _conv.CAPACITY
    if best < 8:
        with pytest.raises(_conv.CapacityError):
            fused_step.build(model, G=best + 1)
    assert fused_step.max_envs_per_partition(model, limit=1) == 1
    assert fused_step.max_envs_per_partition(model, limit=best) == best
    assert fused_step.max_envs_per_partition(model, limit=best + 4) == best


@pytest.mark.simulator
def test_capsule_box_hand_fits_two_per_partition():
    """The hand's capsule-box narrowphase ends its scratch lifetimes early enough for two environments per
    partition (it peaked at 213,464 bytes before)."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model = loader.put_model(testing.model('arm')).cast(np.float32)
    kernel = fused_step.build(model, G=2)
    assert kernel.sbuf_peak <= 200_000
    assert kernel.footprint['sbuf_bytes'] + kernel.footprint['identity_bytes'] <= _conv.CAPACITY


@pytest.mark.simulator
def test_unpacked_slots_retry_with_smaller_products():
    """Boxstack with island Newton at two per partition, on an SBUF held to 195,000 bytes/partition, fits only
    after the packing retry: every temporary fits, the first packing does not, and the matrix-vector scratch is
    held back on the next build.

    At the real capacity the step packs at the first try (189,720 bytes per partition since the island solve's
    smaller incidence tiles, 2026-12-27), so the capacity is lowered to put the build back where the retry is
    needed: at 182,000 the first packings do not fit and the retried build packs in 180,064 (measured 2026-12-28;
    the retry starts below 187,664). Early stores are switched off here, since they are tried before this retry
    and would make the step fit without it.
    """
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step
    from neuron_sim.solver.newton import hessian_matrix_engine

    def boxstack():
        source = testing.model('boxstack')
        source.opt.iterations, source.opt.ls_iterations = 2, 3
        return loader.put_model(source).cast(np.float32)

    packings = []
    allocate = hessian_matrix_engine.slot_allocation

    def record(cx):
        if isinstance(cx, fused_step._Step):
            packings.append(cx.reserve)
        return allocate(cx)

    kernel = fused_step.build(boxstack(), G=2)
    assert kernel.footprint['sbuf_bytes'] + kernel.footprint['identity_bytes'] <= _conv.CAPACITY
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hessian_matrix_engine, 'slot_allocation', record)
        patch.setattr(_conv, 'CAPACITY', 182_000)
        patch.setattr(fused_step, '_early_stores', lambda cx: {})
        kernel = fused_step.build(boxstack(), G=2)
        assert packings[0] == 0 and packings[-1] > 0
        assert kernel.footprint['early_stores'] == 0
        assert kernel.footprint['sbuf_bytes'] + kernel.footprint['identity_bytes'] <= _conv.CAPACITY


@pytest.mark.simulator
@pytest.mark.parametrize('limit', [0, -1, True, 2.0, None])
def test_limit_must_be_positive_integer(limit):
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('pendula', 1)
    with pytest.raises(ValueError, match='limit must be a positive integer'):
        fused_step.max_envs_per_partition(model, limit=limit)


@pytest.mark.simulator
@pytest.mark.parametrize('G', [0, -2, True, 1.0])
def test_count_must_be_positive_integer(G):
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('pendula', 1)
    with pytest.raises(ValueError, match='G must be a positive integer'):
        fused_step.build(model, G=G)


@pytest.mark.simulator
def test_footprint():
    """The footprint report describes the allocation and grows with the count."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('humanoid', 1)
    one, two = (fused_step.footprint(model, G=G) for G in (1, 2))
    assert one is fused_step.build(model).footprint
    for G, report in ((1, one), (2, two)):
        assert set(report) == FOOTPRINT_KEYS
        assert (report['envs_per_partition'], report['substeps']) == (G, 1)
        assert report['capacity'] == _conv.CAPACITY
        assert report['identity_bytes'] in (0, 512)
        assert report['sbuf_bytes'] > 0
        assert report['sbuf_bytes'] + report['identity_bytes'] <= report['capacity']
        assert report['bytes_per_env'] == -(-report['sbuf_bytes'] // G)
        assert isinstance(report['packed'], bool) and report['slots'] > 0
        assert report['constants_bytes'] > 0 and report['state_bytes'] > 0
        assert 0 < len(report['largest']) <= 8
        sizes = [entry[3] for entry in report['largest']]
        assert sizes == sorted(sizes, reverse=True)
        assert all(size == 4 * G * rows * width for _slot, rows, width, size in report['largest'])
    assert two['constants_bytes'] > one['constants_bytes']
    assert two['state_bytes'] > one['state_bytes']
    assert two['sbuf_bytes'] > one['sbuf_bytes']
    assert fused_step.footprint(model, K=2)['substeps'] == 2


@pytest.mark.simulator
def test_sim_with_two_per_partition():
    """A whole simulation with two environments per partition matches the fused step with one."""
    from neuron_sim.runtime.fused import fused_step

    source = short('humanoid')
    velocity = np.random.default_rng(3).normal(size=(7, source.nv)).astype(np.float32)
    with launcher.envs_per_partition(2):
        packed = Sim(source, 7, device='simulator')
        packed.write(qvel=velocity)
        start = packed._data
        start = start.replace(**{name: np.array(value) for name, value in vars(start).items()
                                 if isinstance(value, np.ndarray)})
        packed.step(3)
        route = launcher.last_run()
    assert route['path'] == 'step' and route['envs_per_partition'] == 2
    assert route['convergence_exit'] is False and route['balance_engines'] is False
    single = fused_step.build(packed._model)
    expected = start
    for _ in range(3):
        expected = single.simulate(expected)
    identical(vars(expected), vars(packed._data), single.writes)


@pytest.mark.simulator
def test_early_stores_match_one_per_partition():
    """Two boxstacks per partition fit with the matrix-engine Hessian only by storing outputs early; the bytes
    are the same as with one per partition, which stores nothing early."""
    from neuron_sim.runtime.fused import fused_step

    model, data = prepare('boxstack', 3)
    single = fused_step.build(model, matrix_engine_hessian=True)
    double = fused_step.build(model, G=2, matrix_engine_hessian=True)
    assert single.footprint['early_stores'] == 0 < double.footprint['early_stores']
    assert double.footprint['sbuf_bytes'] + double.footprint['identity_bytes'] <= double.footprint['capacity']
    assert (double.reads, double.writes) == (single.reads, single.writes)
    identical(vars(single.simulate(data)), vars(double.simulate(data)), single.writes)
