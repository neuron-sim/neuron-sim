# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/inverse_test.py (MuJoCo 4.1.0).
# Changes: C reference, final-stage reference forcing.
"""Final-stage MJX inverse cases, using MuJoCo 4.1.0 as the reference, then the kernel against the reference.

The last part replays only inverse from self-contained, paired post-forward packets.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.inverse import reference as inverse
from neuron_sim.rigid.core.inverse import reference as numpy_ref
from neuron_sim.rigid.core.inverse import static as contract
from neuron_sim.rigid.core.inverse.static import BINDING
from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.types import DisableBit, EnableBit, IntegratorType
from tests.rigid.integrators.test_deriv import affine_model, coupled_model
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def load_model(mjm, dtype):
    flags = mjm.opt.enableflags
    mjm.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE)
    try:
        model = loader.put_model(mjm)
    finally:
        mjm.opt.enableflags = flags
    return replace(model, opt=replace(model.opt, enableflags=EnableBit(flags))).cast(dtype)


def check_inverse(mjm, nenv, dtype, *, finite_difference=False, forced=False, sources=None, model_name="*"):
    sources = testing.states(mjm, nenv, seed=826) if sources is None else sources
    prepared = testing.staged(mjm, sources, "mj_forward")
    if finite_difference:
        step = "mj_Euler" if mjm.opt.integrator == IntegratorType.EULER else "mj_implicit"
        advanced = testing.staged(mjm, prepared, step)
        for before, after in zip(prepared, advanced, strict=True):
            before.qacc[:] = (after.qvel - before.qvel) / mjm.opt.timestep
    reference = testing.staged(mjm, prepared, "mj_inverse")
    model = load_model(mjm, dtype)
    data = loader.put_data(mjm, prepared if forced else reference, model, dtype=dtype)
    data = data.replace(qfrc_inverse=np.full_like(data.qfrc_inverse, np.nan))
    originals = {field.name: getattr(data, field.name).copy() for field in fields(data)
                 if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "inverse", device="reference")
    testing.assert_fields(
        {"qfrc_inverse": output.qfrc_inverse},
        {"qfrc_inverse": np.stack([source.qfrc_inverse for source in reference])},
        "inverse", model=model_name, dtype=dtype,
    )
    if mjm.opt.enableflags & mujoco.mjtEnableBit.mjENBL_INVDISCRETE:
        continuous = []
        for source in reference:
            inertia = np.empty((mjm.nv, mjm.nv))
            mujoco.mj_fullM(mjm, source, inertia)
            force = source.qfrc_inverse + source.qfrc_passive + source.qfrc_constraint - source.qfrc_bias
            continuous.append(np.linalg.solve(inertia, force))
        converted = inverse.discrete_acc(model, data)
        assert converted.qacc.dtype == dtype
        testing.assert_fields(
            {"qacc_smooth": converted.qacc}, {"qacc_smooth": np.stack(continuous)},
            "solve_m", model=model_name, dtype=dtype,
        )
    assert inverse.BINDING is BINDING
    assert output is not data
    assert output.qfrc_inverse.dtype == dtype
    for name, original in originals.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name not in BINDING.writes:
            assert getattr(output, name) is getattr(data, name)
    return model, data, output


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "constraints"])
def test_reference_forced_last_step(name, nenv, dtype):
    check_inverse(testing.model(name), nenv, dtype, forced=True, model_name=name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("integrator,invdiscrete,eulerdamp", [
    (IntegratorType.EULER, False, False),
    (IntegratorType.EULER, False, True),
    (IntegratorType.EULER, True, False),
    (IntegratorType.EULER, True, True),
    (IntegratorType.IMPLICITFAST, False, False),
    (IntegratorType.IMPLICITFAST, True, False),
])
def test_forward_inverse_match(dtype, integrator, invdiscrete, eulerdamp):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><option timestep=".005" gravity="-1 -1 -10"/>
        <worldbody><geom type="plane" size="10 10 .001"/>
          <body pos="0 0 1"><geom size=".1" pos=".1 .2 .3"/>
            <joint name="jnt1" axis="0 1 0" stiffness=".25" damping=".125"/>
            <body pos="0 0 1"><geom size=".1" pos=".1 .2 .3"/>
              <joint name="jnt2" axis="0 1 0" stiffness=".6" damping=".3"/>
            </body></body></worldbody>
        <actuator><motor joint="jnt1"/></actuator>
        <equality><joint joint1="jnt1" joint2="jnt2"/></equality>
      </mujoco>''')
    mjm.opt.integrator = integrator
    if invdiscrete:
        mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    if not eulerdamp:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    check_inverse(mjm, 7, dtype, finite_difference=invdiscrete)


EQUALITY = '''
      <mujoco><option timestep=".005" gravity="-1 -1 -10"/>
        <worldbody><geom type="plane" size="10 10 .001"/>
          <body pos="0 0 1"><geom size=".1" pos=".1 .2 .3"/>
            <joint name="jnt1" axis="0 1 0" stiffness=".25" damping=".125"/>
            <body pos="0 0 1"><geom size=".1" pos=".1 .2 .3"/>
              <joint name="jnt2" axis="0 1 0" stiffness=".6" damping=".3"/>
            </body></body></worldbody>
        <actuator><motor joint="jnt1"/></actuator>
        <equality><joint joint1="jnt1" joint2="jnt2"/></equality>
      </mujoco>'''
REACTION_CASES = [(IntegratorType.EULER, False, True), (IntegratorType.EULER, True, True),
                  (IntegratorType.EULER, True, False), (IntegratorType.IMPLICITFAST, False, False),
                  (IntegratorType.IMPLICITFAST, True, False)]
REACTION_IDS = ['euler', 'euler-discrete-damped', 'euler-discrete', 'implicitfast', 'implicitfast-discrete']


def requested(integrator, discrete, eulerdamp):
    """The EQUALITY model forwarded, then given random accelerations, and MuJoCo's inverse at them.

    The equality row is active, so its reaction at the requested acceleration differs from the forward pass's.
    """
    mjm = mujoco.MjModel.from_xml_string(EQUALITY)
    mjm.opt.integrator = integrator
    if discrete:
        mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    if not eulerdamp:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    prepared = testing.staged(mjm, testing.states(mjm, 7, seed=826), "mj_forward")
    rng = np.random.default_rng(3)
    for state in prepared:
        state.qacc[:] = rng.normal(size=mjm.nv)
    expected = np.stack([state.qfrc_inverse for state in testing.staged(mjm, prepared, "mj_inverse")])
    return mjm, prepared, expected


def _relative(actual, expected):
    # The floor of the inverse tolerance table.
    return np.max(np.abs(actual - expected) / (np.abs(expected) + 0.222))


# Accelerations of order one, forces of order one: a few dozen roundings in float32 (2.4e-7 measured, 1e-5 is
# about 80 ulp); float64 measures 2e-16.
REACTION_TOLERANCE = {np.float64: 1e-12, np.float32: 1e-5}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("integrator,discrete,eulerdamp", REACTION_CASES, ids=REACTION_IDS)
def test_constraint_reaction_at_the_requested_acceleration(integrator, discrete, eulerdamp, dtype):
    """mj_inverse evaluates the constraint rows at the requested (continuous) acceleration, not at the forward
    pass's; the forward reaction misses MuJoCo by about 1.1 here."""
    mjm, prepared, expected = requested(integrator, discrete, eulerdamp)
    model = load_model(mjm, dtype)
    data = loader.put_data(mjm, prepared, model, dtype=dtype)
    assert data.efc_active.any()
    assert _relative(inverse.run(model, data).qfrc_inverse, expected) <= REACTION_TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("discrete", [False, True])
def test_inverse_tendon_armature(dtype, discrete):
    mjm = testing.model("tendon/armature.xml")
    mjm.opt.integrator = IntegratorType.IMPLICITFAST
    if discrete:
        mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    check_inverse(mjm, 7, dtype, finite_difference=discrete, model_name="tendon")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["coupled", "affine", "dynamic", "free"])
def test_discrete_implicit_derivatives(dtype, kind):
    if kind == "coupled":
        mjm = coupled_model()
    elif kind in ("affine", "dynamic"):
        mjm = affine_model(kind == "dynamic")
    else:
        mjm = mujoco.MjModel.from_xml_string('''
          <mujoco><option timestep=".01"/><worldbody>
            <body pos="0 0 2"><freejoint/>
              <geom type="box" size=".1 .2 .3" pos=".12 -.03 .08"/>
              <body pos=".2 -.1 .3"><geom type="box" size=".1 .2 .3"/></body>
            </body></worldbody></mujoco>''')
    mjm.opt.integrator = IntegratorType.IMPLICITFAST
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    sources = testing.states(mjm, 7, seed=739)
    if kind == "free":
        for source in sources:
            source.qvel[:] *= 30
    check_inverse(mjm, 7, dtype, finite_difference=True, sources=sources)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("disabled", [DisableBit.DAMPER, DisableBit.EULERDAMP, 0])
def test_euler_no_damping(dtype, disabled):
    mjm = testing.model("pendula")
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    mjm.opt.disableflags |= disabled
    if not disabled:
        mjm.dof_damping[:] = 0
    model, data, _ = check_inverse(mjm, 7, dtype, finite_difference=True)
    assert inverse.discrete_acc(model, data) is data


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_velocity_and_limit(dtype):
    mjm = testing.model("constraints")
    sources = testing.states(mjm, 7, seed=312)
    for source in sources:
        source.qvel[:] = 0
        for joint in np.flatnonzero(mjm.jnt_limited):
            source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, 0]
    check_inverse(mjm, 7, dtype, sources=sources)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_environment_permutation(dtype):
    model, data, output = check_inverse(testing.model("pendula"), 7, dtype)
    order = np.random.default_rng(134).permutation(data.nenv)
    shuffled = data.replace(**{field.name: getattr(data, field.name)[order]
                              for field in fields(data) if field.name not in ("nenv", "dtype")})
    actual = inverse.run(model, shuffled)
    np.testing.assert_array_equal(actual.qfrc_inverse, output.qfrc_inverse[order])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_empty_models_and_batches(dtype):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    model = loader.put_model(mjm).cast(dtype)
    for nenv in (0, 7):
        data = loader.make_data(model, nenv, dtype=dtype)
        output = inverse.run(model, data)
        np.testing.assert_array_equal(output.qfrc_inverse, np.zeros((nenv, 0), dtype=dtype))


@pytest.mark.parametrize("integrator,error,match", [
    (IntegratorType.RK4, RuntimeError, "RK4"),
    (IntegratorType.IMPLICIT, NotImplementedError, "integrator"),
    (IntegratorType.DISCRETE, NotImplementedError, "DISCRETE"),
])
def test_unsupported_discrete_integrator(integrator, error, match):
    model = loader.put_model(testing.model("pendula"))
    model = replace(model, opt=replace(model.opt, integrator=integrator, enableflags=EnableBit.INVDISCRETE))
    with pytest.raises(error, match=match):
        inverse.run(model, loader.make_data(model, 1))


def test_unsupported_euler_damping():
    mjm = testing.model("pendula")
    mjm.dof_dampingpoly[0, 0] = 1
    model = loader.put_model(mjm)
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.INVDISCRETE))
    with pytest.raises(NotImplementedError, match="polynomial"):
        inverse.run(model, loader.make_data(model, 1))


SEGMENT = 'inverse'
MODELS = ('pendula', 'humanoid', 'constraints')


@pytest.mark.simulator
def test_binding():
    from neuron_sim.rigid.core.inverse import kernel as inverse

    assert inverse.BINDING is contract.BINDING is numpy_ref.BINDING
    assert contract.STAGES == ('mj_forward',)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_reference_and_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, 7, 4, 123)
    _testing.check_padding(SEGMENT, name)


def _compiled(kernel, data, tmp_path):
    compiler = compiled_support.fresh()
    neff, result = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return result.reshape(-1, result.shape[-1])[:data.nenv]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compilation(name, tmp_path):
    from neuron_sim.rigid.core.inverse import kernel as inverse
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0
    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, name, group) > 0
    model, data = _testing.fixture(SEGMENT, name, 7, 123)
    kernel = inverse.build(model)
    reference = numpy_ref.run(model, data).qfrc_inverse
    for _label, force in [('NKI', kernel.simulate(data).qfrc_inverse), ('compiled', _compiled(kernel, data, tmp_path))]:
        _testing.assert_kernel_fields(SEGMENT, name, {'qfrc_inverse': force}, {'qfrc_inverse': reference})


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('integrator', [IntegratorType.EULER, IntegratorType.IMPLICITFAST])
def test_discrete_single_dof(integrator, tmp_path):
    from neuron_sim.rigid.core.inverse import kernel as inverse
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".125"/><worldbody><body>
        <joint type="slide" damping="4"/><geom size=".1" mass="2"/></body></worldbody></mujoco>''')
    mjm.opt.integrator = integrator
    mjm.opt.enableflags |= EnableBit.INVDISCRETE
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.staged(mjm, testing.states(mjm, 7, 123), *contract.STAGES)
    data = loader.put_data(mjm, states, model, np.float32)
    acceleration = np.arange(-3, 4, dtype=np.float32)[:, None]
    data = data.replace(qacc=acceleration, qfrc_bias=acceleration + 1, qfrc_passive=acceleration - 2,
                        qfrc_constraint=2 * acceleration)
    expected = 3 + .5 * acceleration
    kernel = inverse.build(model)
    with _testing.simulator_only():
        actual = kernel.simulate(data)
    assert actual.qacc is data.qacc
    np.testing.assert_array_equal(actual.qfrc_inverse, expected)
    np.testing.assert_array_equal(_compiled(kernel, data, tmp_path), expected)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('free', [False, True])
def test_implicit_derivatives(free, tmp_path):
    from neuron_sim.rigid.core.inverse import kernel as inverse
    from tests.support import kernel_contract_checks as _testing

    mjm = (mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><freejoint/>
        <geom type="box" size=".1 .2 .3" pos=".2 .1 -.1"/></body></worldbody></mujoco>''') if free else coupled_model())
    mjm.opt.integrator = IntegratorType.IMPLICITFAST
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.staged(mjm, testing.states(mjm, 7, 739), *contract.STAGES)
    data = loader.put_data(mjm, states, model, np.float32)
    baseline = numpy_ref.run(model, data).qfrc_inverse
    mjm.opt.enableflags |= EnableBit.INVDISCRETE
    discrete = loader.put_model(mjm).cast(np.float32)
    reference = numpy_ref.run(discrete, data).qfrc_inverse
    with _testing.simulator_only():
        kernel = inverse.build(discrete)
        simulated = kernel.simulate(data).qfrc_inverse
    for force in (simulated, _compiled(kernel, data, tmp_path)):
        _testing.assert_kernel_fields(SEGMENT, '*', {'qfrc_inverse': force}, {'qfrc_inverse': reference})
        assert np.linalg.norm(force - reference) < np.linalg.norm(reference - baseline)


@pytest.mark.simulator
@pytest.mark.parametrize("integrator,discrete,eulerdamp", REACTION_CASES, ids=REACTION_IDS)
def test_kernel_constraint_reaction(integrator, discrete, eulerdamp):
    """The kernel evaluates the reaction at the requested acceleration as the reference does: both against MuJoCo
    (the Euler conversion with damping solves for the continuous acceleration first)."""
    from neuron_sim.rigid.core.inverse import kernel as inverse_kernel
    from tests.support import kernel_contract_checks as _testing

    mjm, prepared, expected = requested(integrator, discrete, eulerdamp)
    model = load_model(mjm, np.float32)
    data = loader.put_data(mjm, prepared, model, dtype=np.float32)
    kernel = inverse_kernel.build(model)
    assert {'efc_J', 'efc_aref', 'efc_D', 'efc_active'} <= set(kernel.input_names)
    assert 'qfrc_constraint' not in kernel.input_names
    with _testing.simulator_only():
        actual = kernel.simulate(data).qfrc_inverse
    assert _relative(actual, expected) <= REACTION_TOLERANCE[np.float32]


@pytest.fixture(scope="module", params=[IntegratorType.EULER, IntegratorType.IMPLICITFAST],
                ids=["euler", "implicitfast"])
def integrator(request):
    return request.param


@pytest.fixture(scope="module", params=[1, 7, 129])
def packets(request, tmp_path_factory, integrator):
    nenv = request.param
    folder = tmp_path_factory.mktemp(f"inverse_{integrator.name}_{nenv}")
    mjm = testing.model("pendula")
    mjm.opt.integrator = integrator
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    states = testing.staged(mjm, testing.states(mjm, min(nenv, 7), seed=123), "mj_forward")
    rows = np.arange(nenv) % len(states)
    paths = []
    for discrete in (False, True):
        if discrete:
            mjm.opt.enableflags |= EnableBit.INVDISCRETE
        model = loader.put_model(mjm).cast(np.float32)
        data = loader.put_data(mjm, [states[row] for row in rows], model, np.float32)
        expected = numpy_ref.run(model, data).qfrc_inverse
        c_force = np.stack([state.qfrc_inverse for state in testing.staged(mjm, states, "mj_inverse")])
        testing.assert_fields({"qfrc_inverse": expected}, {"qfrc_inverse": c_force[rows]},
                              "inverse", "pendula", np.float32)
        binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
        mujoco.mj_saveModel(mjm, buffer=binary)
        path = folder / f"discrete_{int(discrete)}.npz"
        np.savez_compressed(path, model=binary, nenv=nenv, expected_qfrc_inverse=expected,
                            **{name: getattr(data, name) for name in layout.table(model)})
        paths.append(path)
    return paths


def restore(path):
    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("inverse.mjb", {"inverse.mjb": archive["model"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        data = layout.data_class()(archive["nenv"].item(), np.float32,
                                   **{name: archive[name] for name in layout.table(model)})
        return model, data, {"qfrc_inverse": archive["expected_qfrc_inverse"]}


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    forces = []
    for index, args in enumerate(kernel.batches(data)):
        neff, tile = compiler.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                           artifacts_dir=str(folder / f"batch{index}"))
        assert Path(neff).stat().st_size > 0
        assert tile.shape == (128, 1, data.qacc.shape[1])
        forces.append(tile[:, 0, :])
    return {"qfrc_inverse": np.concatenate(forces)[:data.nenv]}


@pytest.mark.parametrize("discrete", [False, True], ids=["off", "on"])
@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
def test_replay(packets, integrator, discrete, backend, tmp_path):
    from neuron_sim.rigid.core.inverse import kernel as inverse
    from tests.support import kernel_contract_checks as _testing

    model, data, expected = restore(packets[discrete])
    assert model.opt.integrator == integrator
    assert bool(model.opt.enableflags & EnableBit.INVDISCRETE) == discrete
    kernel = inverse.build(model, G=1)
    assert kernel.writes == BINDING.writes == ("qfrc_inverse",)
    if backend == "nki":
        with _testing.simulator_only():
            result = kernel.simulate(data)
        actual = {name: getattr(result, name) for name in kernel.writes}
    else:
        actual = compiled(kernel, data, tmp_path)
    _testing.assert_kernel_fields("inverse", "pendula", actual, expected)
    if data.nenv > 1:
        copied = actual["qfrc_inverse"].copy()
        copied[-1] = copied[-2]
        with pytest.raises(AssertionError, match="qfrc_inverse:"):
            _testing.assert_kernel_fields("inverse", "pendula", {"qfrc_inverse": copied}, expected)


@pytest.mark.simulator
def test_reject_unconverted(packets):
    from tests.support import kernel_contract_checks as _testing

    _, baseline, unconverted = restore(packets[0])
    _, discrete, converted = restore(packets[1])
    for name in layout.table(None):
        np.testing.assert_array_equal(getattr(baseline, name), getattr(discrete, name), strict=True, err_msg=name)
    with pytest.raises(AssertionError, match="qfrc_inverse:"):
        _testing.assert_kernel_fields("inverse", "pendula", unconverted, converted)
