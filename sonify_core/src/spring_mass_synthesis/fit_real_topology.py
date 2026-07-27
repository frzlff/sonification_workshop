"""
fit_real_topology.py
=====================
Training loop: fit RealGridRegion's per-class (mass, stiffness, damping)
to a real recording, driven by the real excitation schedule (both from
spring_mass_parity.real_config), through processing_model_jax.simulate_jax's
full differentiable simulation.

Kept deliberately separate from processing_model_jax.py: the engine module
has no knowledge of fitting, losses, or optimizers, so it stays reusable
standalone (e.g. a future PINODE training something else against it). This
module is the "fit a model to a sound file, given its driving trajectory"
half of that split -- the actual end use case (see conversation): given a
sound recording plus its driving trajectory/tracking data, reconstruct a
spring-mass model that reproduces that sound under that same trajectory.

Same multi-resolution log-STFT loss shape as jax_modal_fit.mr_stft_loss,
just generalized to an arbitrary-length signal (jax_modal_fit's version
closes over a fixed global T; a real session's ~1.94M-sample waveform is a
different T than that module's 32,000-sample demo).

Requires: jax, optax, librosa (to load a real recording).
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .real_grid_region import region_fields
from spring_mass_parity.processing_model_jax import simulate_jax


def load_target(path, n_steps, sr=44100):
    """Load a real recording, resample to `sr`, pad/trim to exactly
    `n_steps` samples, and peak-normalize -- matching the length of a
    simulate_jax() run driven by the same session's excitation."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    if len(y) < n_steps:
        y = np.pad(y, (0, n_steps - len(y)))
    else:
        y = y[:n_steps]
    y = y / (np.max(np.abs(y)) + 1e-12)
    return jnp.asarray(y, dtype=jnp.float64)


def stft_mag(y, n_fft, hop):
    T = y.shape[0]
    starts = jnp.arange(0, T - n_fft, hop)
    idx = starts[:, None] + jnp.arange(n_fft)[None, :]
    frames = y[idx] * jnp.hanning(n_fft)[None, :]
    return jnp.abs(jnp.fft.rfft(frames, axis=-1))


def mr_stft_loss(y, y_ref, fft_sizes=(2048, 1024, 512), eps=1e-7):
    loss = 0.0
    for n_fft in fft_sizes:
        S = stft_mag(y, n_fft, n_fft // 4)
        Sr = stft_mag(y_ref, n_fft, n_fft // 4)
        loss = loss + jnp.mean(jnp.abs(jnp.log(S + eps) - jnp.log(Sr + eps)))
        loss = loss + jnp.mean(jnp.abs(S - Sr)) / (jnp.mean(Sr) + eps)
    return loss / len(fft_sizes)


def system_to_static_kwargs(sys, axis="Y", listener_axis="ALL", chunk_size=4096):
    """The non-differentiable simulate_jax kwargs from a
    processing_model.System (topology only -- inv_mass/springs_K/springs_C
    come from region_fields(params, ...) instead, since those are what's
    being fit)."""
    return dict(
        pos0=sys.pos0, ground=sys.ground, springs_i=sys.springs_i, springs_j=sys.springs_j,
        springs_L0=sys.springs_L0, friction=sys.friction, drivers=sys.drivers, listeners=sys.listeners,
        axis=axis, listener_axis=listener_axis, chunk_size=chunk_size,
    )


def render(params, node_class, spring_class, static_kwargs, excitation_forces):
    """Simulate and mix listeners into a single peak-normalized mono
    waveform."""
    inv_mass, springs_K, springs_C = region_fields(params, node_class, spring_class)
    out = simulate_jax(inv_mass, springs_K, springs_C,
                       excitation_forces=excitation_forces, **static_kwargs)
    y = out.mean(axis=1)
    return y / (jnp.max(jnp.abs(y)) + 1e-12)


def fit(params, node_class, spring_class, static_kwargs, excitation_forces, y_ref,
        n_steps=10, lr=2e-2, log_every=1):
    """Adam-fit `params` (see real_grid_region.init_region_params) to
    reproduce y_ref when the region-broadcast system is driven by
    `excitation_forces`. Returns (fitted_params, step_times, losses) --
    step_times[0] includes one-time JIT compilation, so report
    step_times[1:] separately when judging steady-state cost."""
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    def loss_fn(p):
        y = render(p, node_class, spring_class, static_kwargs, excitation_forces)
        return mr_stft_loss(y, y_ref)

    loss_grad = jax.jit(jax.value_and_grad(loss_fn))

    step_times, losses = [], []
    for step in range(n_steps):
        t0 = time.perf_counter()
        loss, grads = loss_grad(params)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        jax.block_until_ready(params)
        step_times.append(time.perf_counter() - t0)
        losses.append(float(loss))
        if step % log_every == 0:
            print(f"step {step:4d}  loss {float(loss):.4f}  "
                  f"k {jnp.exp(params['log_k'])}")
    return params, np.array(step_times), np.array(losses)
