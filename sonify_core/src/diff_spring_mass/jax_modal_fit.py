"""
JAX version of the differentiable modal-synthesis fit.
======================================================
Same physics as modal_synthesis_fit.py (PyTorch), restructured the JAX way:

  * the SYSTEM SPEC (node positions, known region boundaries, excitation
    protocol, precomputed region ids / strike schedule) is STATIC data,
    frozen into the jitted computation
  * the TRAINABLE STATE is a plain dict pytree of arrays
    (log_m, log_k, log_alpha, log_beta per region) -> works directly with
    jax.grad / optax, and mirrors an explicit external system definition:
    you can construct SystemSpec from your own framework's positions and
    boundaries (or from explicit_system.py's ExplicitSystem), or standalone
  * jax.vmap batches the whole forward model over multiple traversal
    protocols (different speeds / strike rates) in one call -- this is the
    "active system identification" idea from our earlier discussion
  * float64 enabled: eigh gradients for close eigenvalues are much better
    behaved in double precision (cheap here -- the matrices are tiny)

Requires: jax, optax        (pip install jax optax   -- CPU is fine)
Demo: recovers hidden ground-truth region parameters from a synthetic
target rendered with TWO traversal protocols. Replace `make_target()`s
output with your recordings (resampled to SR, one array per protocol).
"""

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

jax.config.update("jax_enable_x64", True)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SR      = 16_000
DUR     = 2.0
T       = int(SR * DUR)
N_NODES = 60
PICKUP  = 0.85

T_AXIS = jnp.arange(T) / SR
N_FFT_CONV = 1 << (2 * T - 1).bit_length()          # >= 2T, power of two


# ----------------------------------------------------------------------------
# Static system spec (explicit definition -- build from YOUR framework or ad hoc)
# ----------------------------------------------------------------------------
class SystemSpec(NamedTuple):
    x: jnp.ndarray            # (N,)   node positions, ascending
    rid_node: jnp.ndarray     # (N,)   region id per node
    rid_spring: jnp.ndarray   # (N-1,) region id per spring (midpoint rule)
    rest_len: jnp.ndarray     # (N-1,)
    continuum: bool           # k_spring = k_region / rest_len if True
    pickup_w: jnp.ndarray     # (N,)   readout weights at listening point


class Protocol(NamedTuple):
    """One traversal excitation protocol, fully precomputed (static)."""
    strike_samp: jnp.ndarray  # (S,) sample index of each strike
    strike_w: jnp.ndarray     # (S, N) node weights of each strike
    pulse: jnp.ndarray        # (L,) contact-force pulse (unit area)


def gaussian_node_weights(pos, x, sigma=0.02):
    w = jnp.exp(-0.5 * ((pos[:, None] - x[None, :]) / sigma) ** 2)
    return w / w.sum(axis=1, keepdims=True)


def make_spec(positions, boundaries, continuum=False):
    b = jnp.asarray(boundaries)
    mid = 0.5 * (positions[:-1] + positions[1:])
    pk = gaussian_node_weights(jnp.array([PICKUP]), positions)[0]
    return SystemSpec(
        x=positions,
        rid_node=jnp.searchsorted(b, positions),
        rid_spring=jnp.searchsorted(b, mid),
        rest_len=positions[1:] - positions[:-1],
        continuum=continuum,
        pickup_w=pk,
    )


def make_protocol(spec, f_e, v, width_s=1e-3, amp=1.0):
    n_strikes = int(DUR * f_e)
    t_k = (jnp.arange(n_strikes) + 0.5) / f_e
    path = v * t_k
    pos = 1.0 - jnp.abs(path % 2.0 - 1.0)               # ping-pong in [0,1]
    L = int(3e-3 * SR)
    tt = jnp.arange(L) / SR
    p = jnp.where(tt <= width_s,
                  0.5 * (1 - jnp.cos(2 * jnp.pi * tt / width_s)), 0.0)
    p = amp * p / (p.sum() + 1e-12)
    return Protocol(
        strike_samp=jnp.clip((t_k * SR).astype(jnp.int32), 0, T - 1),
        strike_w=gaussian_node_weights(pos, spec.x),
        pulse=p,
    )


def stack_protocols(*protos):
    """Pad a set of Protocols (e.g. from different f_e) to a common strike
    count with zero-weight strikes, then stack into one batched pytree for
    jax.vmap. Protocols with different `f_e` produce different strike
    counts (n_strikes = int(DUR * f_e)), so they can't be jnp.stack'd
    directly -- that's what this works around."""
    max_s = max(p.strike_samp.shape[0] for p in protos)
    padded = []
    for p in protos:
        s = p.strike_samp.shape[0]
        if s < max_s:
            pad_samp = jnp.zeros(max_s - s, dtype=p.strike_samp.dtype)
            pad_w = jnp.zeros((max_s - s, p.strike_w.shape[1]), dtype=p.strike_w.dtype)
            p = p._replace(
                strike_samp=jnp.concatenate([p.strike_samp, pad_samp]),
                strike_w=jnp.concatenate([p.strike_w, pad_w]),
            )
        padded.append(p)
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *padded)


def init_params(n_regions, init_m=None, init_k=None):
    """Trainable pytree. Pass your framework's nominal values as init."""
    lm = jnp.log(init_m) if init_m is not None else jnp.zeros(n_regions)
    lk = jnp.log(init_k) if init_k is not None else jnp.full(n_regions, 9.0)
    return {
        "log_m": lm,
        "log_k": lk,
        "log_alpha": jnp.zeros(n_regions),           # per-region Rayleigh
        "log_beta": jnp.full(n_regions, -11.5),      # ~1e-5
    }


# ----------------------------------------------------------------------------
# Physics
# ----------------------------------------------------------------------------
def fields(params, spec):
    m = jnp.exp(params["log_m"])[spec.rid_node]
    k = jnp.exp(params["log_k"])[spec.rid_spring]
    if spec.continuum:
        k = k / spec.rest_len
    return m, k


def decompose(params, spec, jitter=1e-9):
    """-> f_hz (N,), zeta (N,), phi (N,N) mass-normalized, fixed-free chain."""
    m, k = fields(params, spec)
    N = m.shape[0]
    D = jnp.eye(N, k=1)[: N - 1] - jnp.eye(N)[: N - 1]      # (N-1, N)
    K = D.T @ (k[:, None] * D)
    K = K.at[0, 0].add(k[0])                                # ground spring

    ism = 1.0 / jnp.sqrt(m)
    A = ism[:, None] * K * ism[None, :]
    A = 0.5 * (A + A.T) + jitter * jnp.eye(N)
    lam, V = jnp.linalg.eigh(A)
    omega = jnp.sqrt(jnp.clip(lam, 1e-9))
    phi = ism[:, None] * V

    # per-region Rayleigh damping projected onto modes (light-damping approx)
    a_node = jnp.exp(params["log_alpha"])[spec.rid_node]
    b_spr = jnp.exp(params["log_beta"])[spec.rid_spring]
    term_a = ((a_node * m)[:, None] * phi**2).sum(0)
    dphi = phi[1:] - phi[:-1]
    term_b = ((b_spr * k)[:, None] * dphi**2).sum(0)
    term_b = term_b + jnp.exp(params["log_beta"])[0] * k[0] * phi[0] ** 2
    zeta = jnp.clip((term_a + term_b) / (2 * omega), 1e-4, 0.99)
    return omega, zeta, phi


# ----------------------------------------------------------------------------
# Synthesis (one protocol) -- vmapped over protocols in the loss
# ----------------------------------------------------------------------------
def synthesize(params, spec, proto):
    omega, zeta, phi = decompose(params, spec)
    f_hz = omega / (2 * jnp.pi)
    audible = ((f_hz > 20.0) & (f_hz < 0.95 * SR / 2)).astype(jnp.float64)

    omega_d = omega * jnp.sqrt(1 - zeta**2)
    h = (jnp.exp(-zeta[:, None] * omega[:, None] * T_AXIS[None, :])
         * jnp.sin(omega_d[:, None] * T_AXIS[None, :])
         / omega_d[:, None]) * audible[:, None]             # (J=N, T)

    gain = proto.strike_w @ phi                             # (S, N=J)
    F_mod = jnp.zeros((phi.shape[1], T))
    F_mod = F_mod.at[:, proto.strike_samp].add(gain.T)      # scatter strikes

    H = jnp.fft.rfft(h, n=N_FFT_CONV)
    P = jnp.fft.rfft(proto.pulse, n=N_FFT_CONV)
    Fm = jnp.fft.rfft(F_mod, n=N_FFT_CONV)
    q = jnp.fft.irfft(Fm * P[None, :] * H, n=N_FFT_CONV)[:, :T]

    y = (spec.pickup_w @ phi) @ q                           # (T,)
    return y / (jnp.max(jnp.abs(y)) + 1e-12)


# ----------------------------------------------------------------------------
# Multi-resolution log-STFT loss (framing done manually -- no torch.stft)
# ----------------------------------------------------------------------------
def stft_mag(y, n_fft, hop):
    starts = jnp.arange(0, T - n_fft, hop)
    idx = starts[:, None] + jnp.arange(n_fft)[None, :]      # (F, n_fft)
    frames = y[idx] * jnp.hanning(n_fft)[None, :]
    return jnp.abs(jnp.fft.rfft(frames, axis=-1))


def mr_stft_loss(y, y_ref, fft_sizes=(2048, 1024, 512), eps=1e-7):
    loss = 0.0
    for n_fft in fft_sizes:
        S = stft_mag(y, n_fft, n_fft // 4)
        Sr = stft_mag(y_ref, n_fft, n_fft // 4)
        loss += jnp.mean(jnp.abs(jnp.log(S + eps) - jnp.log(Sr + eps)))
        loss += jnp.mean(jnp.abs(S - Sr)) / (jnp.mean(Sr) + eps)
    return loss / len(fft_sizes)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def total_loss(params, spec, protos, targets, nominal=None, prior_w=1e-3):
    # vmap the forward model over the batch of traversal protocols
    ys = jax.vmap(lambda p: synthesize(params, spec, p))(protos)
    data = jnp.mean(jax.vmap(mr_stft_loss)(ys, targets))
    reg = 0.0
    if nominal is not None:   # calibrate-around-nominal prior (fixes scale)
        reg = (jnp.mean((params["log_m"] - nominal["log_m"]) ** 2)
               + jnp.mean((params["log_k"] - nominal["log_k"]) ** 2))
    return data + prior_w * reg


def fit(spec, protos, targets, params, nominal=None,
        n_steps=1500, lr=2e-2):
    opt = optax.adam(lr)
    opt_state = opt.init(params)
    loss_grad = jax.jit(jax.value_and_grad(
        lambda p: total_loss(p, spec, protos, targets, nominal)))

    for step in range(n_steps):
        loss, grads = loss_grad(params)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        if step % 100 == 0:
            print(f"step {step:4d}  loss {loss:.4f}  "
                  f"k {jnp.exp(params['log_k'])}")
    return params


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------
def main():
    positions = jnp.linspace(0.0, 1.0, N_NODES)
    boundaries = [0.30, 0.62]                       # KNOWN, fixed
    spec = make_spec(positions, boundaries)

    # two protocols: slow sparse strikes (damping-friendly) + fast dense.
    # f_e=12 and f_e=40 give different strike counts (24 vs 80 over DUR=2s),
    # so stack_protocols pads the shorter one with zero-weight strikes
    # before stacking -- a plain jnp.stack would fail on the shape mismatch.
    protos = stack_protocols(
        make_protocol(spec, f_e=12.0, v=0.30),
        make_protocol(spec, f_e=40.0, v=0.80),
    )

    # hidden ground truth -> synthetic targets (REPLACE with recordings)
    gt = init_params(3, init_m=jnp.array([1.0, 1.42, 0.82]),
                     init_k=jnp.array([9900.0, 4450.0, 18000.0]))
    targets = jax.vmap(lambda p: synthesize(gt, spec, p))(protos)

    params = init_params(3)          # or init from your framework's values
    params = fit(spec, protos, targets, params, nominal=None)

    print("\nground truth k:", jnp.exp(gt["log_k"]))
    print("recovered    k:", jnp.exp(params["log_k"]))
    print("ground truth m:", jnp.exp(gt["log_m"]))
    print("recovered    m:", jnp.exp(params["log_m"]))
    print("(compare k/m per region -- global scale is unobservable "
          "without a nominal prior)")


if __name__ == "__main__":
    main()
