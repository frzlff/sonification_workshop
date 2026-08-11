"""DiffSpringMassModel: TrainableSonificationModel wrapping diff_spring_mass's real-topology differentiable simulator + fitting loop."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from diff_spring_mass.fit_real_topology import mr_stft_loss, render, system_to_static_kwargs
from diff_spring_mass.real_grid_region import init_region_params
from models.ports import AudioSignal


class DiffSpringMassModel:
    """
    Trainable SonificationModel wrapping diff_spring_mass's real-topology
    differentiable simulator (real_grid_region.py + processing_model_jax.py)
    and its Adam-based fitting loop (fit_real_topology.py). Topology (grid
    geometry, node/spring tissue-class assignment) is fixed at construction
    — known/trusted, typically from diff_spring_mass.real_config.extract_real_system
    — only the per-class (mass, stiffness, damping) parameters are trained.

        real_sys, node_class, spring_class, session, initial_data, _ = extract_real_system(folder)
        model = DiffSpringMassModel(real_sys, node_class, spring_class)
        events, tick_period = extract_excitation(folder, session, initial_data)
        excitation = events_to_dense_excitation(events, n_steps, len(real_sys.drivers))
        loss = model.fit_step(excitation, target)  # target: AudioSignal, target.samples same length as excitation

    `excitation` for forward()/loss()/fit_step() is a dense (n_steps,
    n_drivers) array (processing_model_jax.simulate_jax's / events_to_dense_excitation's
    shape) — batched, not real-time: unlike SonoboxModel.forward(), this runs
    as fast as JAX can execute the simulation, no wall-clock pacing.
    `target.samples` must be exactly `excitation.shape[0]` samples long (see
    diff_spring_mass.fit_real_topology.load_target for loading+trimming a
    real recording to match).
    """

    def __init__(
        self,
        sys,
        node_class: np.ndarray,
        spring_class: np.ndarray,
        *,
        sample_rate: int = 44100,
        axis: str = "Y",
        listener_axis: str = "ALL",
        chunk_size: int = 4096,
        init_m=None,
        init_k=None,
        init_c=None,
        lr: float = 2e-2,
    ) -> None:
        """
        Args:
            sys: a diff_spring_mass.processing_model.System — the fixed
                topology (typically diff_spring_mass.real_config.extract_real_system's
                first return value).
            node_class, spring_class: known/trusted per-node/per-spring
                tissue-class ids (real_config.extract_real_system's other
                two return values) — not learned, only index which
                per-class parameter each node/spring uses.
            sample_rate: of forward()'s returned AudioSignal.
            axis, listener_axis, chunk_size: forwarded to
                processing_model_jax.simulate_jax via system_to_static_kwargs.
            init_m, init_k, init_c: optional (n_classes,) nominal starting
                values — see real_grid_region.init_region_params's docstring
                for why an uncalibrated default can diverge on a real
                topology; pass real per-class means when you have them.
            lr: Adam learning rate for fit_step().
        """
        self._node_class = node_class
        self._spring_class = spring_class
        self._static_kwargs = system_to_static_kwargs(sys, axis=axis, listener_axis=listener_axis, chunk_size=chunk_size)
        self._sample_rate = sample_rate

        n_classes = int(max(np.max(node_class), np.max(spring_class))) + 1
        self._params = init_region_params(n_classes, init_m=init_m, init_k=init_k, init_c=init_c)
        self._opt = optax.adam(lr)
        self._opt_state = self._opt.init(self._params)
        self._loss_and_grad = jax.jit(jax.value_and_grad(self._loss_fn))

    def _loss_fn(self, params, excitation, y_ref):
        y = render(params, self._node_class, self._spring_class, self._static_kwargs, excitation)
        return mr_stft_loss(y, y_ref)

    def parameters(self):
        return self._params

    def forward(self, excitation) -> AudioSignal:
        y = render(self._params, self._node_class, self._spring_class, self._static_kwargs, jnp.asarray(excitation))
        return AudioSignal(samples=np.asarray(y), sample_rate=self._sample_rate)

    def loss(self, excitation, target: AudioSignal) -> float:
        y_ref = jnp.asarray(target.samples)
        return float(self._loss_fn(self._params, jnp.asarray(excitation), y_ref))

    def fit_step(self, excitation, target: AudioSignal) -> float:
        """One Adam step toward reproducing `target` when driven by `excitation`. Returns the pre-update loss."""
        y_ref = jnp.asarray(target.samples)
        loss, grads = self._loss_and_grad(self._params, jnp.asarray(excitation), y_ref)
        updates, self._opt_state = self._opt.update(grads, self._opt_state)
        self._params = optax.apply_updates(self._params, updates)
        return float(loss)
