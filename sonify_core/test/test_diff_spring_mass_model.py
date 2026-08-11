"""
Tests for models.diff_spring_mass_model.DiffSpringMassModel: the
TrainableSonificationModel wrapper around diff_spring_mass's real-topology
simulator + fit loop. Same tiny synthetic topology/init values as
test_real_grid_region_and_fit.py (see that file for why the init values
matter — an uncalibrated default diverges to NaN on this recursion).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from diff_spring_mass.processing_model import build_system
from models.diff_spring_mass_model import DiffSpringMassModel
from models.ports import AudioSignal, SonificationModel, TrainableSonificationModel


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


# Same-order-of-magnitude init as the real grid's own masses/stiffness (see
# real_grid_region.init_region_params's docstring) -- the naive m=1 default
# is not stable for this topology.
_STABLE_INIT = dict(init_m=jnp.array([80.0, 80.0]), init_k=jnp.array([2.0, 2.0]), init_c=jnp.array([0.015, 0.015]))


class TestProtocolConformance:
    def test_satisfies_sonification_model(self):
        sys, node_class, spring_class = _small_system_and_classes()
        model = DiffSpringMassModel(sys, node_class, spring_class, **_STABLE_INIT)
        assert isinstance(model, SonificationModel)

    def test_satisfies_trainable_sonification_model(self):
        sys, node_class, spring_class = _small_system_and_classes()
        model = DiffSpringMassModel(sys, node_class, spring_class, **_STABLE_INIT)
        assert isinstance(model, TrainableSonificationModel)


class TestForward:
    def test_returns_finite_peak_normalized_audio_signal(self):
        sys, node_class, spring_class = _small_system_and_classes()
        model = DiffSpringMassModel(sys, node_class, spring_class, sample_rate=44100, **_STABLE_INIT)
        exc = _impulse_excitation(len(sys.drivers), 2000)

        signal = model.forward(exc)

        assert isinstance(signal, AudioSignal)
        assert signal.sample_rate == 44100
        assert signal.samples.shape == (2000,)
        assert np.isfinite(signal.samples).all()
        assert np.abs(signal.samples).max() == pytest.approx(1.0, abs=1e-6)


class TestFitStep:
    def test_fit_step_produces_finite_loss_and_updates_params(self):
        sys, node_class, spring_class = _small_system_and_classes()
        n_steps = 4000  # must exceed mr_stft_loss's largest fft_size (2048) with margin
        exc = _impulse_excitation(len(sys.drivers), n_steps)

        ground_truth = DiffSpringMassModel(
            sys, node_class, spring_class,
            init_m=jnp.array([96.15, 50.0]), init_k=jnp.array([1.4, 3.0]), init_c=jnp.array([0.01, 0.02]),
        )
        target = ground_truth.forward(exc)
        assert np.isfinite(target.samples).all()

        model = DiffSpringMassModel(sys, node_class, spring_class, **_STABLE_INIT)
        params_before = model.parameters()

        loss = model.fit_step(exc, target)

        assert np.isfinite(loss)
        # params actually changed (gradient flowed and Adam applied an update)
        assert not np.allclose(np.asarray(model.parameters()["log_m"]), np.asarray(params_before["log_m"]))

    def test_loss_does_not_mutate_parameters(self):
        sys, node_class, spring_class = _small_system_and_classes()
        exc = _impulse_excitation(len(sys.drivers), 4000)
        model = DiffSpringMassModel(sys, node_class, spring_class, **_STABLE_INIT)
        target = model.forward(exc)
        params_before = model.parameters()

        model.loss(exc, target)

        assert np.array_equal(np.asarray(model.parameters()["log_m"]), np.asarray(params_before["log_m"]))
