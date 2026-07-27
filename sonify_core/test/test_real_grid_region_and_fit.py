"""
Unit tests for spring_mass_synthesis.real_grid_region (per-tissue-class
trainable region field for the real grid topology) and fit_real_topology
(the training loop). Synthetic/explicit configs only -- no real image data
or real recordings, per project convention; the real-data validation
(fitting against an actual injection_000 recording) is a manual run, not
part of this suite.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from spring_mass_parity.processing_model import build_system
from spring_mass_synthesis.real_grid_region import init_region_params, region_fields
from spring_mass_synthesis.fit_real_topology import (
    system_to_static_kwargs, render, mr_stft_loss, fit,
)


def _demo_config(dx=6, dy=6, dz=1):
    return {
        "model": "3D", "global_friction": 0.08,
        "geometry": {
            "numLayers": 1, "numNodesPerLayer": [dy], "distance": 3.2,
            "dx": dx, "dy": dy, "dz": dz, "interactionType": "SECOND",
        },
        "parameters": {"K": [1.4, 1.4, 5.0], "M": [96.15, 96.15, 96.15], "C": [0.01, 1, 0.5]},
        "sonification_set_up": {
            "drivers": [f"m_{dx // 2}_{j}_0" for j in range(dy)],
            "listeners": [f"m_1_{dy - 1}_0", f"m_{dx - 2}_{dy - 1}_0"],
        },
    }


def _small_system_and_classes():
    sys = build_system(_demo_config())
    N, S = len(sys.pos0), len(sys.springs_i)
    node_class = np.zeros(N, dtype=int)
    node_class[N // 2:] = 1
    spring_class = np.zeros(S, dtype=int)
    spring_class[S // 2:] = 1
    return sys, node_class, spring_class


def _impulse_excitation(n_drivers, n_steps, f_e_steps=50, amp=5.0):
    F = np.zeros((n_steps, n_drivers))
    F[::f_e_steps, :] = amp
    return jnp.asarray(F)


def test_region_fields_shapes_and_broadcast_values():
    node_class = np.array([0, 2, 0, 3, 2])
    spring_class = np.array([0, 2, 3])
    params = init_region_params(4, init_m=jnp.array([1.0, 2.0, 3.0, 4.0]),
                                init_k=jnp.array([10.0, 20.0, 30.0, 40.0]),
                                init_c=jnp.array([0.1, 0.2, 0.3, 0.4]))
    inv_mass, K, C = region_fields(params, node_class, spring_class)

    assert inv_mass.shape == (5,)
    assert K.shape == (3,) and C.shape == (3,)
    np.testing.assert_allclose(np.asarray(inv_mass), 1.0 / np.array([1.0, 3.0, 1.0, 4.0, 3.0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(K), [10.0, 30.0, 40.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(C), [0.1, 0.3, 0.4], atol=1e-6)


def test_render_is_finite_and_peak_normalized_with_reasonable_init():
    sys, node_class, spring_class = _small_system_and_classes()
    static_kwargs = system_to_static_kwargs(sys, chunk_size=500)
    exc = _impulse_excitation(len(sys.drivers), 2000)
    # Same-order-of-magnitude init as the real grid's own masses/stiffness
    # (see real_grid_region.init_region_params's stability warning) --
    # the naive neutral default (m=1) is NOT stable for this topology.
    params = init_region_params(2, init_m=jnp.array([80.0, 80.0]),
                                init_k=jnp.array([2.0, 2.0]), init_c=jnp.array([0.015, 0.015]))
    y = render(params, node_class, spring_class, static_kwargs, exc)
    assert y.shape == (2000,)
    assert bool(jnp.isfinite(y).all())
    assert float(jnp.abs(y).max()) == pytest.approx(1.0, abs=1e-6)


def test_mr_stft_loss_zero_for_identical_signals():
    y = jnp.sin(jnp.linspace(0, 50, 4000))
    assert float(mr_stft_loss(y, y)) == pytest.approx(0.0, abs=1e-6)


def test_one_fit_step_produces_finite_loss_and_updates_params():
    sys, node_class, spring_class = _small_system_and_classes()
    static_kwargs = system_to_static_kwargs(sys, chunk_size=500)
    n_steps = 4000  # must exceed mr_stft_loss's largest fft_size (2048) with margin
    exc = _impulse_excitation(len(sys.drivers), n_steps)

    gt_params = init_region_params(2, init_m=jnp.array([96.15, 50.0]),
                                   init_k=jnp.array([1.4, 3.0]), init_c=jnp.array([0.01, 0.02]))
    y_ref = render(gt_params, node_class, spring_class, static_kwargs, exc)
    assert bool(jnp.isfinite(y_ref).all())

    params = init_region_params(2, init_m=jnp.array([80.0, 80.0]),
                                init_k=jnp.array([2.0, 2.0]), init_c=jnp.array([0.015, 0.015]))
    fitted, step_times, losses = fit(params, node_class, spring_class, static_kwargs, exc, y_ref,
                                     n_steps=2, log_every=100)

    assert np.isfinite(losses).all()
    assert (step_times > 0).all()
    # params actually changed (gradient flowed and Adam applied an update)
    assert not np.allclose(np.asarray(fitted["log_m"]), np.asarray(params["log_m"]))
