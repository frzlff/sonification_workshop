"""
Approach A: Differentiable modal synthesis for spring-mass parameter fitting.
=============================================================================
Pipeline:
  region params (m, k), from KNOWN/TRUSTED region boundaries (ExplicitSystem
  -- hard region assignment, no soft-boundary learning; see explicit_system.py)
    -> assemble M, K (1-D chain), Rayleigh damping C = alpha*M + beta*K
    -> differentiable generalized eigendecomposition -> (omega_j, zeta_j, phi_j)
    -> traversal excitation: strikes at rate f_e while moving across the chain
    -> modal forcing (scatter pulses, weighted by phi_j at strike location)
    -> FFT convolution with damped-sinusoid modal impulse responses
    -> audio readout at pickup node
    -> multi-resolution log-STFT loss vs. target sample
    -> Adam updates region params (m, k), damping, excitation params

Demo: fits a synthetic target generated from hidden ground-truth parameters.
Replace `make_target()` with loading a real recording (see comment there).

Requires: torch >= 2.0.  Optional: soundfile (to load/save wav).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .explicit_system import ExplicitSystem

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------------------------
# Global constants of the experiment
# ----------------------------------------------------------------------------
SR       = 16_000          # audio sample rate [Hz]
DUR      = 2.0             # duration of the traversal recording [s]
T        = int(SR * DUR)   # number of audio samples
N_NODES  = 60               # chain length (fixed spatial discretization)
N_REGION = 3                # number of homogeneous regions
PICKUP   = 0.85              # listening point, as fraction of chain length [0,1]
BOUNDARIES = [0.30, 0.62]    # KNOWN region edges (trusted, not learned)

t_axis  = torch.arange(T, device=DEV) / SR                    # (T,)
x_nodes = torch.linspace(0.0, 1.0, N_NODES, device=DEV)       # node coords


# ----------------------------------------------------------------------------
# Physics: assemble matrices, eigendecompose, modal quantities
# ----------------------------------------------------------------------------
def assemble_and_decompose(m, k, log_alpha, log_beta, jitter=1e-8):
    """m: (N,) masses, k: (N-1,) spring constants (fixed-free chain).

    Returns omega (rad/s), zeta, and mass-normalized mode shapes phi (N, N).
    """
    N = m.shape[0]
    # incidence matrix D: (N-1, N), row j = e_{j+1} - e_j
    D = (torch.diag(torch.ones(N - 1, device=m.device), diagonal=1)
         - torch.eye(N, device=m.device))[:-1]
    K = D.T @ torch.diag(k) @ D
    # pin node 0 to ground with the first region's stiffness (fixed-free);
    # without at least one ground spring the system has a rigid-body mode.
    K = K.clone()
    K[0, 0] = K[0, 0] + k[0]

    inv_sqrt_m = m.rsqrt()
    A = inv_sqrt_m[:, None] * K * inv_sqrt_m[None, :]      # symmetric
    A = 0.5 * (A + A.T) + jitter * torch.eye(N, device=m.device)
    lam, V = torch.linalg.eigh(A)                          # ascending
    lam = lam.clamp_min(1e-6)
    omega = lam.sqrt()                                     # (N,) rad/s
    phi = inv_sqrt_m[:, None] * V                          # mass-normalized

    alpha, beta = torch.exp(log_alpha), torch.exp(log_beta)
    zeta = 0.5 * (alpha / omega + beta * omega)
    zeta = zeta.clamp(1e-4, 0.99)
    return omega, zeta, phi


# ----------------------------------------------------------------------------
# Traversal excitation -> modal forcing -> audio
# ----------------------------------------------------------------------------
def soft_node_weights(pos, x, sigma=0.02):
    """Differentiable 'which node is struck': Gaussian bump over node coords.
    pos: (S,) strike positions in [0,1]. Returns (S, N)."""
    w = torch.exp(-0.5 * ((pos[:, None] - x[None, :]) / sigma) ** 2)
    return w / w.sum(dim=1, keepdim=True)


def contact_pulse(width_s, sr, dev):
    """Raised-cosine (Hann) contact-force pulse, unit area, differentiable
    in width via dense evaluation."""
    L = max(int(3e-3 * sr), 8)                     # fixed 3 ms support
    tt = torch.arange(L, device=dev) / sr
    p = 0.5 * (1 - torch.cos(2 * math.pi * (tt / width_s).clamp(0, 1)
                             * math.pi / math.pi))            # Hann in [0,w]
    p = torch.where(tt <= width_s, 0.5 * (1 - torch.cos(
        2 * math.pi * tt / width_s)), torch.zeros_like(tt))
    return p / (p.sum() + 1e-9)


class Excitation(nn.Module):
    """Traversal at speed v with strikes at rate f_e; both can be trainable
    when fitting a fixed recording, or frozen when the protocol is known."""

    def __init__(self, f_e=25.0, v=0.45, amp=1.0, width_ms=1.0,
                 trainable=True):
        super().__init__()
        req = trainable
        self.log_fe   = nn.Parameter(torch.tensor(math.log(f_e)),  requires_grad=req)
        self.log_v    = nn.Parameter(torch.tensor(math.log(v)),    requires_grad=req)
        self.log_amp  = nn.Parameter(torch.tensor(math.log(amp)),  requires_grad=req)
        self.log_wid  = nn.Parameter(torch.tensor(math.log(width_ms * 1e-3)),
                                     requires_grad=req)

    def strikes(self):
        """Strike times (s) and positions (chain fraction, ping-pong path)."""
        f_e = torch.exp(self.log_fe)
        v   = torch.exp(self.log_v)
        n_strikes = int((DUR * f_e).item())
        idx = torch.arange(n_strikes, device=DEV)
        t_k = (idx + 0.5) / f_e                                     # (S,)
        path = v * t_k
        pos = 1.0 - (path % 2.0 - 1.0).abs()                        # triangle
        return t_k, pos.clamp(0.0, 1.0)


def synthesize(region: ExplicitSystem, exc: Excitation, log_alpha, log_beta):
    """Full differentiable forward model -> audio (T,). Region boundaries
    are known/fixed (ExplicitSystem), so there's no soft-boundary tau to
    anneal -- only m, k (and the global alpha/beta damping scalars, and
    the excitation protocol if trainable) are being fit."""
    m, k = region.fields()
    omega, zeta, phi = assemble_and_decompose(m, k, log_alpha, log_beta)

    # keep only audible modes (below Nyquist, above 20 Hz)
    f_hz = omega / (2 * math.pi)
    keep = (f_hz > 20.0) & (f_hz < SR / 2 * 0.95)
    omega, zeta, phi_k = omega[keep], zeta[keep], phi[:, keep]      # (N,J)
    J = omega.shape[0]

    # --- modal impulse responses h_j(t), damped sinusoids -------------------
    omega_d = omega * torch.sqrt(1 - zeta ** 2)
    h = torch.exp(-zeta[:, None] * omega[:, None] * t_axis[None, :]) \
        * torch.sin(omega_d[:, None] * t_axis[None, :]) \
        / omega_d[:, None]                                          # (J,T)

    # --- modal forcing: scatter strikes into a (J,T) signal -----------------
    t_k, pos = exc.strikes()                                        # (S,)
    Wn = soft_node_weights(pos, x_nodes)                            # (S,N)
    gain = (Wn @ phi_k) * torch.exp(exc.log_amp)                    # (S,J)

    # differentiable-in-amplitude scatter (strike times treated as given
    # sample indices; sub-sample timing gradients rarely matter here)
    F_mod = torch.zeros(J, T, device=DEV)
    samp = (t_k * SR).long().clamp(0, T - 1)                        # (S,)
    F_mod.index_add_(1, samp, gain.T)

    # convolve each modal channel with its contact pulse + impulse response
    pulse = contact_pulse(torch.exp(exc.log_wid), SR, DEV)          # (L,)
    n_fft = 1
    while n_fft < 2 * T:
        n_fft *= 2
    H  = torch.fft.rfft(h, n=n_fft)                                 # (J,F)
    P  = torch.fft.rfft(pulse, n=n_fft)                             # (F,)
    Fm = torch.fft.rfft(F_mod, n=n_fft)                             # (J,F)
    q  = torch.fft.irfft(Fm * P[None, :] * H, n=n_fft)[:, :T]       # (J,T)

    # --- readout at pickup point --------------------------------------------
    Wp = soft_node_weights(torch.tensor([PICKUP], device=DEV), x_nodes)  # (1,N)
    y  = (Wp @ phi_k) @ q                                           # (1,T)
    return y.squeeze(0), (omega / (2 * math.pi), zeta)


# ----------------------------------------------------------------------------
# Loss: multi-resolution log-magnitude STFT
# ----------------------------------------------------------------------------
def mr_stft_loss(y, y_ref, fft_sizes=(2048, 1024, 512), eps=1e-7):
    loss = 0.0
    for n_fft in fft_sizes:
        win = torch.hann_window(n_fft, device=y.device)
        S  = torch.stft(y,     n_fft, n_fft // 4, window=win,
                        return_complex=True).abs()
        Sr = torch.stft(y_ref, n_fft, n_fft // 4, window=win,
                        return_complex=True).abs()
        loss = loss + F.l1_loss(torch.log(S + eps), torch.log(Sr + eps)) \
                    + F.l1_loss(S, Sr) / (Sr.mean() + eps)
    return loss / len(fft_sizes)


# ----------------------------------------------------------------------------
# Demo: synthetic target from hidden ground truth, then recover it
# ----------------------------------------------------------------------------
def make_target():
    """Ground-truth instrument. For a REAL sample instead:
        import soundfile as sf
        y, sr = sf.read("sample.wav");  y_ref = torch.tensor(y, ...)
    and resample/trim to (SR, DUR)."""
    gt_region = ExplicitSystem(
        x_nodes, boundaries=BOUNDARIES,
        init_m=torch.tensor([1.0, 1.42, 0.82]),
        init_k=torch.tensor([9900.0, 4450.0, 18000.0]),
    ).to(DEV)
    gt_exc = Excitation(f_e=25.0, v=0.45, trainable=False).to(DEV)
    la = torch.tensor(math.log(2.0), device=DEV)
    lb = torch.tensor(math.log(2e-5), device=DEV)
    with torch.no_grad():
        y, _ = synthesize(gt_region, gt_exc, la, lb)
    return y / y.abs().max(), gt_region


def main():
    y_ref, gt = make_target()

    # Boundaries are known/trusted (same BOUNDARIES as the ground truth) --
    # only m, k get recovered from a neutral default init.
    region = ExplicitSystem(x_nodes, boundaries=BOUNDARIES).to(DEV)
    exc    = Excitation(f_e=25.0, v=0.45, trainable=False).to(DEV)  # protocol known
    log_alpha = nn.Parameter(torch.tensor(math.log(1.0), device=DEV))
    log_beta  = nn.Parameter(torch.tensor(math.log(1e-5), device=DEV))

    # NOTE: region.log_alpha/region.log_beta (per-region Rayleigh damping,
    # see ExplicitSystem.zeta_of_modes) aren't used by synthesize() above --
    # this demo still fits the two GLOBAL alpha/beta scalars. Only pull in
    # region.log_m/log_k so those unused per-region parameters don't sit in
    # the optimizer receiving zero gradient.
    params = [region.log_m, region.log_k, log_alpha, log_beta] \
           + [p for p in exc.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-2)

    n_steps = 1500
    for step in range(n_steps):
        y, (f_hz, zeta) = synthesize(region, exc, log_alpha, log_beta)
        y = y / (y.abs().max() + 1e-9)
        loss = mr_stft_loss(y, y_ref)
        # mild regularizer: plausible magnitudes
        loss = loss + 1e-3 * (region.log_m ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                print(f"step {step:4d}  loss {loss.item():.4f}  "
                      f"k {torch.exp(region.log_k).cpu().numpy().round(0)}")

    print("\nknown region boundaries (both gt and fit):", BOUNDARIES)
    print("ground truth k:", torch.exp(gt.log_k).detach().cpu().numpy().round(0))
    print("ground truth m:", torch.exp(gt.log_m).detach().cpu().numpy().round(3))
    print("recovered    k:", torch.exp(region.log_k).detach().cpu().numpy().round(0))
    print("recovered    m:", torch.exp(region.log_m).detach().cpu().numpy().round(3))
    # NOTE global (m,k) scale is unobservable -> compare k/m ratios per region.


if __name__ == "__main__":
    main()
