"""
Explicit system definition with KNOWN region boundaries.
Drop-in replacement for RegionField in modal_synthesis_fit.py:

    region = ExplicitSystem(positions, boundaries=[0.30, 0.62]).to(DEV)
    ...
    m, k = region.fields()          # no tau argument anymore

and in synthesize(): call region.fields() and delete the tau annealing.
Also shown: per-region Rayleigh damping projected onto modes (optional
upgrade over the two global alpha/beta scalars) -- not wired into
modal_synthesis_fit.py's synthesize()/main() yet; see zeta_of_modes below
if you want to swap it in for the current global-scalar damping.
"""

import torch
import torch.nn as nn


class ExplicitSystem(nn.Module):
    """Mirror of an external spring-mass framework definition:
       node positions + fixed region boundaries -> per-node m, per-spring k,
       with ONLY the R region values (m_r, k_r, alpha_r, beta_r) learnable.
    """

    def __init__(self, positions, boundaries,
                 init_m=None, init_k=None, continuum_scaling=False):
        """
        positions : (N,) tensor of node coordinates (any spacing, ascending)
        boundaries: list of R-1 floats, the KNOWN region edges
        init_m/k  : optional (R,) tensors with your framework's values --
                    if you trust them, use them as init (or freeze them)
        continuum_scaling: if True, k_spring = k_region / rest_length
                    (discretized-rod interpretation); if False, springs are
                    literal elements with the region constant.
        """
        super().__init__()
        self.register_buffer("x", positions)
        self.register_buffer("b", torch.as_tensor(boundaries, dtype=positions.dtype,
                                                  device=positions.device))
        R = len(boundaries) + 1
        self.continuum = continuum_scaling

        # hard, exact region ids -- boundaries are known and NOT learnable
        self.register_buffer("rid_node",
                             torch.bucketize(positions, self.b))
        mid = 0.5 * (positions[:-1] + positions[1:])
        self.register_buffer("rid_spring", torch.bucketize(mid, self.b))
        self.register_buffer("rest_len", positions[1:] - positions[:-1])

        lm = torch.log(init_m) if init_m is not None else torch.zeros(R)
        lk = torch.log(init_k) if init_k is not None else torch.full((R,), 9.0)
        self.log_m = nn.Parameter(lm)
        self.log_k = nn.Parameter(lk)
        # per-REGION Rayleigh damping (optional; see zeta_of_modes below)
        self.log_alpha = nn.Parameter(torch.zeros(R))
        self.log_beta  = nn.Parameter(torch.full((R,), -11.5))   # ~1e-5

    def fields(self):
        m = torch.exp(self.log_m)[self.rid_node]                 # (N,)
        k = torch.exp(self.log_k)[self.rid_spring]               # (N-1,)
        if self.continuum:
            k = k / self.rest_len
        return m, k

    def zeta_of_modes(self, omega, phi):
        """Modal damping ratios for per-region Rayleigh damping.

        C = sum_r ( alpha_r * M_r + beta_r * K_r ) restricted to region r.
        Light-damping approximation: zeta_j = phi_j^T C phi_j / (2 omega_j).
        Exact when damping is globally proportional; very good when light.

        omega: (J,)  phi: (N, J) mass-normalized mode shapes.
        """
        m, k = self.fields()
        a_node = torch.exp(self.log_alpha)[self.rid_node]        # (N,)
        b_spr  = torch.exp(self.log_beta)[self.rid_spring]       # (N-1,)

        # phi^T (alpha .* M) phi  -> nodal term
        num_a = (a_node * m)[:, None] * phi**2                   # (N,J)
        term_a = num_a.sum(0)

        # phi^T (beta .* K) phi   -> spring term via elongations
        dphi = phi[1:] - phi[:-1]                                # (N-1,J)
        term_b = ((b_spr * k)[:, None] * dphi**2).sum(0)
        # ground spring at node 0 (fixed-free chain), region 0:
        term_b = term_b + torch.exp(self.log_beta)[0] * k[0] * phi[0]**2

        return ((term_a + term_b) / (2 * omega)).clamp(1e-4, 0.99)
