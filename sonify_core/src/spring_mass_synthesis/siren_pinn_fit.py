"""
Approach B: SIREN-PINN inverse problem for the spring-mass chain.
=================================================================
A SIREN network u_theta(x_i, t) represents the displacement of every node
over time. Two losses are minimized jointly:

  L_data    : network readout at the pickup node vs. recorded audio
  L_physics : || m_i * u_tt + [C u_t]_i + [K u]_i - f_i(t) ||^2
              at random collocation (node, time) points

The physical coefficients (piecewise-constant region masses/stiffnesses,
Rayleigh damping) are trainable parameters that appear ONLY in the residual
-- the classic PINN inverse-problem construction. Time derivatives come
from autograd; the spatial coupling [K u]_i is formed by evaluating the
network at neighboring node coordinates (exact for the discrete chain --
no spatial-derivative approximation needed).

Honest caveats (why Approach A is usually preferred for audio):
  * audio-rate signals contain thousands of oscillation periods; even
    SIRENs need careful omega_0 tuning + curriculum in time to converge
  * training is much slower than the modal model
  * best used when the modal assumption breaks (nonlinear springs,
    time-varying contact, distributed damping not of Rayleigh form)

Requires: torch >= 2.0
"""

import math
import torch
import torch.nn as nn

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

SR       = 16_000
DUR      = 0.5          # PINNs struggle with long horizons; start short,
T        = int(SR * DUR)  # then extend via time-marching (see train loop)
N_NODES  = 60
N_REGION = 3
PICKUP_I = int(0.85 * (N_NODES - 1))   # pickup node index

x_nodes = torch.linspace(0.0, 1.0, N_NODES, device=DEV)
dx_node = x_nodes[1] - x_nodes[0]


# ----------------------------------------------------------------------------
# SIREN
# ----------------------------------------------------------------------------
class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, omega_0=30.0, first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.lin = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if first:
                self.lin.weight.uniform_(-1 / in_f, 1 / in_f)
            else:
                b = math.sqrt(6 / in_f) / omega_0
                self.lin.weight.uniform_(-b, b)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.lin(x))


class Siren(nn.Module):
    """u(x, t). omega_0_t should be scaled so that omega_0_t * (typical
    weight) covers the audio band: rule of thumb, set omega_0_t roughly to
    2*pi*f_max * t_scale where t is normalized to [-1, 1]."""

    def __init__(self, hidden=256, layers=4, omega_first=300.0, omega=30.0):
        super().__init__()
        net = [SineLayer(2, hidden, omega_first, first=True)]
        for _ in range(layers - 1):
            net += [SineLayer(hidden, hidden, omega)]
        self.net = nn.Sequential(*net)
        self.out = nn.Linear(hidden, 1)
        with torch.no_grad():
            b = math.sqrt(6 / hidden) / omega
            self.out.weight.uniform_(-b, b)

    def forward(self, x, t):
        # normalize both inputs to [-1, 1]
        xin = torch.stack([2 * x - 1, 2 * t / DUR - 1], dim=-1)
        return self.out(self.net(xin)).squeeze(-1)


# ----------------------------------------------------------------------------
# Trainable physics (same region idea as Approach A, boundaries fixed here
# for clarity -- reuse ExplicitSystem from explicit_system.py if desired)
# ----------------------------------------------------------------------------
class Physics(nn.Module):
    def __init__(self, n_regions=N_REGION):
        super().__init__()
        self.bounds = torch.tensor([0.30, 0.62], device=DEV)  # known here
        self.log_m = nn.Parameter(torch.zeros(n_regions))
        self.log_k = nn.Parameter(torch.full((n_regions,), 9.0))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_beta  = nn.Parameter(torch.tensor(math.log(1e-5)))

    def region_of(self, x):
        return torch.bucketize(x, self.bounds)                 # (…,) ints

    def m_at(self, x):
        return torch.exp(self.log_m)[self.region_of(x)]

    def k_between(self, xa, xb):
        return torch.exp(self.log_k)[self.region_of(0.5 * (xa + xb))]


# ----------------------------------------------------------------------------
# Known excitation (fixed protocol): moving Hann strikes, same as Approach A
# ----------------------------------------------------------------------------
F_E, V_TRAV, WIDTH = 25.0, 0.45, 1e-3

def forcing(x_idx, t):
    """f_i(t) for node indices x_idx (long tensor) and times t (float)."""
    n_strk = int(DUR * F_E)
    t_k = (torch.arange(n_strk, device=DEV) + 0.5) / F_E        # (S,)
    pos = 1.0 - ((V_TRAV * t_k) % 2.0 - 1.0).abs()              # (S,)
    node_k = (pos * (N_NODES - 1)).round().long()               # (S,)
    dt = t[:, None] - t_k[None, :]                              # (B,S)
    env = torch.where((dt >= 0) & (dt < WIDTH),
                      0.5 * (1 - torch.cos(2 * math.pi * dt / WIDTH)),
                      torch.zeros_like(dt))
    hit = (x_idx[:, None] == node_k[None, :]).float()           # (B,S)
    return (env * hit).sum(-1)                                  # (B,)


# ----------------------------------------------------------------------------
# Physics residual at collocation points
# ----------------------------------------------------------------------------
def residual(model: Siren, phys: Physics, idx, t):
    """idx: (B,) node indices; t: (B,) times, requires_grad."""
    x  = x_nodes[idx]
    t  = t.clone().requires_grad_(True)

    def u_at(xq):                       # displacement at arbitrary node coord
        return model(xq, t)

    u   = u_at(x)
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    u_tt = torch.autograd.grad(u_t.sum(), t, create_graph=True)[0]

    # neighbors (clamped at the ends -> free end; node 0 grounded below)
    il = (idx - 1).clamp_min(0)
    ir = (idx + 1).clamp_max(N_NODES - 1)
    u_l, u_r = u_at(x_nodes[il]), u_at(x_nodes[ir])

    k_l = phys.k_between(x_nodes[il], x)
    k_r = phys.k_between(x, x_nodes[ir])
    k_l = torch.where(idx == 0, torch.exp(phys.log_k)[0], k_l)  # ground spring
    elastic = k_l * (u - torch.where(idx == 0, torch.zeros_like(u), u_l)) \
            + k_r * (u - u_r) * (idx < N_NODES - 1).float()

    m = phys.m_at(x)
    alpha, beta = torch.exp(phys.log_alpha), torch.exp(phys.log_beta)
    # Rayleigh damping applied node-locally: alpha*m*u_t + beta*(elastic rate)
    # (beta*K*u_t approximated by beta * d(elastic)/dt via autograd)
    el_t = torch.autograd.grad(elastic.sum(), t, create_graph=True)[0]
    damping = alpha * m * u_t + beta * el_t

    f = forcing(idx, t)
    return m * u_tt + damping + elastic - f


# ----------------------------------------------------------------------------
# Training: data loss on the pickup node + residual loss, time-marched
# ----------------------------------------------------------------------------
def main():
    # --- target audio: load your recording here ------------------------------
    # For a demo you can generate it with modal_synthesis_fit.synthesize(...)
    # using ground-truth parameters, then subsample to DUR seconds.
    y_ref = torch.zeros(T, device=DEV)   # <-- REPLACE with real/synth target
    t_ref = torch.arange(T, device=DEV) / SR

    model = Siren(hidden=256, layers=4,
                  omega_first=2 * math.pi * 4000 * (DUR / 2)).to(DEV)
    phys = Physics().to(DEV)
    opt = torch.optim.Adam([
        {"params": model.parameters(), "lr": 1e-4},
        {"params": phys.parameters(),  "lr": 5e-3},
    ])

    B_data, B_phys = 4096, 4096
    lam_phys = 1e-2          # balance; increase on a schedule
    n_steps = 20_000

    for step in range(n_steps):
        # ---- causal curriculum: only train on t < t_max(step) --------------
        frac = min(1.0, 0.1 + 0.9 * step / (0.6 * n_steps))
        t_max = DUR * frac

        # data loss: pickup node vs. recording
        sel = torch.randint(0, int(T * frac), (B_data,), device=DEV)
        t_d = t_ref[sel]
        pred = model(x_nodes[PICKUP_I].expand(B_data), t_d)
        loss_data = torch.mean((pred - y_ref[sel]) ** 2)

        # physics residual at random (node, time) collocation points
        idx = torch.randint(0, N_NODES, (B_phys,), device=DEV)
        t_p = torch.rand(B_phys, device=DEV) * t_max
        res = residual(model, phys, idx, t_p)
        loss_phys = torch.mean(res ** 2)

        # initial conditions: u(x,0)=0, u_t(x,0)=0
        t0 = torch.zeros(N_NODES, device=DEV).requires_grad_(True)
        u0 = model(x_nodes, t0)
        u0_t = torch.autograd.grad(u0.sum(), t0, create_graph=True)[0]
        loss_ic = (u0 ** 2).mean() + (u0_t ** 2).mean()

        loss = loss_data + lam_phys * loss_phys + loss_ic
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(phys.parameters()), 1.0)
        opt.step()

        if step % 500 == 0:
            print(f"step {step:5d}  data {loss_data.item():.3e}  "
                  f"phys {loss_phys.item():.3e}  "
                  f"k {torch.exp(phys.log_k).detach().cpu().numpy().round(0)}")

    print("recovered m:", torch.exp(phys.log_m).detach().cpu().numpy())
    print("recovered k:", torch.exp(phys.log_k).detach().cpu().numpy())


if __name__ == "__main__":
    main()
