"""
Smoke tests for spring_mass_synthesis: each module should import and run on
a tiny input (INTEGRATION.md's stated "first milestone" for these files),
plus regression coverage for two real bugs found while wiring them up:

  * explicit_system.ExplicitSystem registered `self.b` on the default
    (CPU) device regardless of what device `positions` was already on, so
    constructing it from CUDA positions crashed inside __init__ (mixed
    CPU/CUDA tensors reaching torch.bucketize), before .to(DEV) ever ran.
  * jax_modal_fit's demo stacked two Protocols from different `f_e` values
    directly with jax.tree_util.tree_map(jnp.stack, ...); different f_e
    values produce different strike counts (n_strikes = int(DUR * f_e)),
    so the shapes never matched and jnp.stack always raised.

torch and jax are both optional/heavy -- each test group skips cleanly if
its dependency isn't installed.
"""
import pytest

torch = pytest.importorskip("torch")

from spring_mass_synthesis.explicit_system import ExplicitSystem  # noqa: E402


def test_explicit_system_buffers_match_input_device():
    positions = torch.linspace(0.0, 1.0, 20)
    region = ExplicitSystem(positions, boundaries=[0.3, 0.6])
    assert region.b.device == positions.device
    assert region.rid_node.device == positions.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_explicit_system_construction_on_cuda():
    # Reproduces the original crash with the exact call pattern every real
    # call site uses (ExplicitSystem(x_nodes, ...).to(DEV), e.g.
    # modal_synthesis_fit.make_target/main): __init__ used to call
    # torch.bucketize on `positions` (already cuda, since x_nodes is built
    # with device=DEV at module scope) against `self.b` (always cpu
    # regardless of `positions`'s device) -- a crash that happened before
    # the trailing .to(DEV) below ever got a chance to fix anything.
    positions = torch.linspace(0.0, 1.0, 20, device="cuda")
    region = ExplicitSystem(positions, boundaries=[0.3, 0.6]).to("cuda")
    m, k = region.fields()
    assert m.is_cuda and k.is_cuda


def test_explicit_system_fields_shapes_and_values():
    positions = torch.linspace(0.0, 1.0, 10)
    region = ExplicitSystem(positions, boundaries=[0.3, 0.6],
                            init_m=torch.tensor([1.0, 2.0, 3.0]),
                            init_k=torch.tensor([10.0, 20.0, 30.0]))
    m, k = region.fields()
    assert m.shape == (10,)
    assert k.shape == (9,)
    torch.testing.assert_close(m[0], torch.tensor(1.0))   # x=0 -> region 0
    torch.testing.assert_close(m[-1], torch.tensor(3.0))  # x=1 -> region 2


def test_modal_synthesis_fit_forward_pass_is_finite():
    from spring_mass_synthesis.modal_synthesis_fit import make_target
    y_ref, gt = make_target()
    assert torch.isfinite(y_ref).all()
    assert y_ref.abs().max().item() == pytest.approx(1.0, rel=1e-4)


def test_modal_synthesis_fit_one_optimizer_step_runs():
    import math
    from spring_mass_synthesis.modal_synthesis_fit import (
        ExplicitSystem as ExplicitSystem_, Excitation, synthesize, mr_stft_loss,
        make_target, x_nodes, DEV, BOUNDARIES,
    )
    y_ref, _ = make_target()
    region = ExplicitSystem_(x_nodes, boundaries=BOUNDARIES).to(DEV)
    exc = Excitation(f_e=25.0, v=0.45, trainable=False).to(DEV)
    log_alpha = torch.nn.Parameter(torch.tensor(math.log(1.0), device=DEV))
    log_beta = torch.nn.Parameter(torch.tensor(math.log(1e-5), device=DEV))
    opt = torch.optim.Adam([region.log_m, region.log_k, log_alpha, log_beta], lr=2e-2)

    y, _ = synthesize(region, exc, log_alpha, log_beta)
    loss = mr_stft_loss(y / (y.abs().max() + 1e-9), y_ref)
    opt.zero_grad(); loss.backward(); opt.step()
    assert torch.isfinite(loss)


def test_siren_pinn_residual_is_finite():
    from spring_mass_synthesis.siren_pinn_fit import Siren, Physics, residual, N_NODES, DEV
    model = Siren(hidden=16, layers=2, omega_first=50.0).to(DEV)
    phys = Physics().to(DEV)
    idx = torch.randint(0, N_NODES, (16,), device=DEV)
    t = torch.rand(16, device=DEV) * 0.1
    r = residual(model, phys, idx, t)
    assert torch.isfinite(r).all()


def test_stability_analysis_control_stability():
    from spring_mass_synthesis.stability_analysis import control_stability
    import numpy as np
    omega = 2 * np.pi * np.array([100.0, 500.0, 2000.0])
    zeta = np.array([1e-3, 2e-3, 5e-3])
    result = control_stability(omega, zeta)
    assert result["stable"]
    assert result["t60_s"] > 0


def test_render_and_analyze_save_wav(tmp_path):
    import numpy as np
    from spring_mass_synthesis.render_and_analyze import save_wav
    y = np.sin(np.linspace(0, 10, 1000))
    out = tmp_path / "demo.wav"
    save_wav(str(out), y, sr=8000)
    assert out.exists() and out.stat().st_size > 0


jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def test_jax_stack_protocols_pads_mismatched_strike_counts():
    from spring_mass_synthesis.jax_modal_fit import make_spec, make_protocol, stack_protocols, N_NODES
    positions = jnp.linspace(0.0, 1.0, N_NODES)
    spec = make_spec(positions, [0.30, 0.62])
    short = make_protocol(spec, f_e=12.0, v=0.30)   # 24 strikes over DUR=2s
    long_ = make_protocol(spec, f_e=40.0, v=0.80)   # 80 strikes over DUR=2s
    assert short.strike_samp.shape[0] != long_.strike_samp.shape[0]

    batched = stack_protocols(short, long_)
    assert batched.strike_samp.shape[0] == 2
    assert batched.strike_samp.shape[1] == long_.strike_samp.shape[0]
    # padding rows on the short protocol must carry zero node-weight, so
    # they contribute nothing to `gain = strike_w @ phi` regardless of
    # where they're scattered to.
    pad_rows = batched.strike_w[0, short.strike_samp.shape[0]:]
    assert bool(jnp.all(pad_rows == 0.0))


def test_jax_modal_fit_forward_and_loss_are_finite():
    from spring_mass_synthesis.jax_modal_fit import make_spec, make_protocol, init_params, synthesize, mr_stft_loss, N_NODES
    positions = jnp.linspace(0.0, 1.0, N_NODES)
    spec = make_spec(positions, [0.30, 0.62])
    proto = make_protocol(spec, f_e=12.0, v=0.30)
    gt = init_params(3, init_m=jnp.array([1.0, 1.42, 0.82]),
                     init_k=jnp.array([9900.0, 4450.0, 18000.0]))
    y = synthesize(gt, spec, proto)
    assert bool(jnp.isfinite(y).all())
    loss = mr_stft_loss(synthesize(init_params(3), spec, proto), y)
    assert bool(jnp.isfinite(loss))
