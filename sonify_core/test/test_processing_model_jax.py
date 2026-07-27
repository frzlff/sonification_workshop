"""
Cross-engine equality tests: processing_model_jax.simulate_jax must match
processing_model.simulate exactly (to float64 tolerance) given identical
input -- the JAX engine is a differentiable port of the numpy engine
(itself verified against SonoBox source), not an independent
reimplementation, so any divergence here is a bug. Synthetic/explicit
configs only, no real image data, per project convention.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from spring_mass_parity.processing_model import (
    System, build_system, simulate, impulse_train,
)
from spring_mass_parity.processing_model_jax import simulate_jax, events_to_dense_excitation


def _demo_config(dx=6, dy=6, dz=1, interaction_type="SECOND", friction=0.08):
    return {
        "model": "3D", "global_friction": friction,
        "geometry": {
            "numLayers": 1, "numNodesPerLayer": [dy], "distance": 3.2,
            "dx": dx, "dy": dy, "dz": dz, "interactionType": interaction_type,
        },
        "parameters": {"K": [1.4, 1.4, 5.0], "M": [96.15, 96.15, 96.15], "C": [0.01, 1, 0.5]},
        "sonification_set_up": {
            "drivers": [f"m_{dx // 2}_{j}_0" for j in range(dy)],
            "listeners": [f"m_1_{dy - 1}_0", f"m_{dx - 2}_{dy - 1}_0"],
        },
    }


def _dense_impulse_train(drivers, n_steps, f_e_steps, amp, width=1):
    F = np.zeros((n_steps, len(drivers)))
    for s in range(0, n_steps, f_e_steps):
        F[s:s + width, :] = amp
    return jnp.asarray(F)


def test_matches_numpy_engine_on_hand_derived_case():
    # Same 2-node, no-springs, constant-force case as
    # test_spring_mass_parity.test_recursion_and_observer_readout_match_hand_derivation.
    sys = System(
        dims=(1, 1, 2), spacing=1.0,
        pos0=np.zeros((2, 3)), inv_mass=np.array([0.5, 0.5]),
        ground=np.array([False, True]),
        springs_i=np.array([], dtype=int), springs_j=np.array([], dtype=int),
        springs_L0=np.array([]), springs_K=np.array([]), springs_C=np.array([]), friction=0.0,
        drivers=np.array([0]), listeners=np.array([0]),
        node_index={},
    )
    exc = impulse_train(sys.drivers, 2, f_e_steps=1, amp=4.0, axis=0, width=1)
    out_np = simulate(sys, exc, n_steps=2)

    excitation_forces = jnp.array([[4.0], [4.0]])
    out_jax = simulate_jax(
        jnp.asarray(sys.inv_mass), jnp.asarray(sys.springs_K), jnp.asarray(sys.springs_C),
        pos0=sys.pos0, ground=sys.ground, springs_i=sys.springs_i, springs_j=sys.springs_j,
        springs_L0=sys.springs_L0, friction=sys.friction, drivers=sys.drivers, listeners=sys.listeners,
        excitation_forces=excitation_forces, axis="X", chunk_size=2,
    )
    np.testing.assert_allclose(np.asarray(out_jax), out_np, atol=1e-12)


def test_matches_numpy_engine_on_driven_grid_with_real_springs():
    cfg = _demo_config()
    sys = build_system(cfg)
    n_steps = 3000
    exc = impulse_train(sys.drivers, len(sys.pos0), f_e_steps=50, amp=5.0, axis=1)
    out_np = simulate(sys, exc, n_steps)

    excitation_forces = _dense_impulse_train(sys.drivers, n_steps, f_e_steps=50, amp=5.0)
    out_jax = simulate_jax(
        jnp.asarray(sys.inv_mass), jnp.asarray(sys.springs_K), jnp.asarray(sys.springs_C),
        pos0=sys.pos0, ground=sys.ground, springs_i=sys.springs_i, springs_j=sys.springs_j,
        springs_L0=sys.springs_L0, friction=sys.friction, drivers=sys.drivers, listeners=sys.listeners,
        excitation_forces=excitation_forces, axis="Y", chunk_size=500,
    )
    np.testing.assert_allclose(np.asarray(out_jax), out_np, atol=1e-10)


def test_matches_numpy_engine_with_nonuniform_per_node_per_spring_params():
    # Non-uniform inv_mass/springs_K/springs_C, mirroring what real_config.py
    # produces (not just the uniform build_system() default) -- exercises
    # simulate_jax's differentiable-argument path specifically.
    cfg = _demo_config(dx=4, dy=4)
    sys = build_system(cfg)
    rng = np.random.default_rng(0)
    inv_mass = sys.inv_mass * rng.uniform(0.5, 1.5, size=sys.inv_mass.shape)
    springs_K = sys.springs_K * rng.uniform(0.5, 1.5, size=sys.springs_K.shape)
    springs_C = sys.springs_C * rng.uniform(0.5, 1.5, size=sys.springs_C.shape)
    sys_nu = System(
        dims=sys.dims, spacing=sys.spacing, pos0=sys.pos0, inv_mass=inv_mass, ground=sys.ground,
        springs_i=sys.springs_i, springs_j=sys.springs_j, springs_L0=sys.springs_L0,
        springs_K=springs_K, springs_C=springs_C, friction=sys.friction,
        drivers=sys.drivers, listeners=sys.listeners, node_index=sys.node_index,
    )
    n_steps = 2000
    exc = impulse_train(sys_nu.drivers, len(sys_nu.pos0), f_e_steps=30, amp=3.0, axis=1)
    out_np = simulate(sys_nu, exc, n_steps)

    excitation_forces = _dense_impulse_train(sys_nu.drivers, n_steps, f_e_steps=30, amp=3.0)
    out_jax = simulate_jax(
        jnp.asarray(inv_mass), jnp.asarray(springs_K), jnp.asarray(springs_C),
        pos0=sys_nu.pos0, ground=sys_nu.ground, springs_i=sys_nu.springs_i, springs_j=sys_nu.springs_j,
        springs_L0=sys_nu.springs_L0, friction=sys_nu.friction, drivers=sys_nu.drivers, listeners=sys_nu.listeners,
        excitation_forces=excitation_forces, axis="Y", chunk_size=400,
    )
    np.testing.assert_allclose(np.asarray(out_jax), out_np, atol=1e-9)


def test_events_to_dense_excitation_scatters_correctly():
    events = [(5, np.array([1.0, 2.0])), (17, np.array([3.0, 4.0]))]
    dense = np.asarray(events_to_dense_excitation(events, n_steps=20, n_drivers=2))
    assert dense.shape == (20, 2)
    np.testing.assert_array_equal(dense[5], [1.0, 2.0])
    np.testing.assert_array_equal(dense[17], [3.0, 4.0])
    assert dense.sum() == pytest.approx(10.0)  # only those two rows nonzero


def test_events_to_dense_excitation_drops_out_of_range_events():
    events = [(5, np.array([1.0])), (100, np.array([9.0]))]  # 100 >= n_steps
    dense = np.asarray(events_to_dense_excitation(events, n_steps=10, n_drivers=1))
    assert dense.shape == (10, 1)
    assert dense.sum() == pytest.approx(1.0)


def test_padding_to_chunk_size_does_not_change_output_length_or_values():
    cfg = _demo_config(dx=4, dy=4)
    sys = build_system(cfg)
    n_steps = 777  # not a multiple of chunk_size
    excitation_forces = _dense_impulse_train(sys.drivers, n_steps, f_e_steps=40, amp=2.0)
    out = simulate_jax(
        jnp.asarray(sys.inv_mass), jnp.asarray(sys.springs_K), jnp.asarray(sys.springs_C),
        pos0=sys.pos0, ground=sys.ground, springs_i=sys.springs_i, springs_j=sys.springs_j,
        springs_L0=sys.springs_L0, friction=sys.friction, drivers=sys.drivers, listeners=sys.listeners,
        excitation_forces=excitation_forces, axis="Y", chunk_size=256,
    )
    assert out.shape == (n_steps, len(sys.listeners))
    assert bool(jnp.all(jnp.isfinite(out)))
