"""
Stability / resonant-volume analysis for the spring-mass model.
===============================================================
Works from the modal quantities you already compute (omega, zeta, phi) --
no re-derivation needed. Answers three separate questions:

  1. control-theoretic stability + margin (pole real parts)
  2. driven steady-state amplitude for a KNOWN excitation rate f_e
     (the "will it be too loud" / resonance test)
  3. critical time step, IF you integrate instead of using modal synthesis

Plus (4) a Floquet check -- the ONE way a "linear" traversal model can
genuinely go unstable: if the moving contact modulates the stiffness
matrix periodically, frozen eigenvalues miss parametric resonance.

Requires: numpy   (scipy only for the optional Floquet check)
"""

import numpy as np


# ----------------------------------------------------------------------------
# 1. Control-theoretic stability from modal data
# ----------------------------------------------------------------------------
def control_stability(omega, zeta):
    """omega (J,) rad/s, zeta (J,) damping ratios -> report dict."""
    omega, zeta = np.asarray(omega), np.asarray(zeta)
    decay = zeta * omega                       # -Re(pole) for each mode [1/s]
    stable = np.all(decay > 0)
    margin = decay.min()                       # slowest-decaying mode
    t60 = np.log(1000.0) / margin              # time to -60 dB [s]
    slow = int(np.argmin(decay))
    return {
        "stable": bool(stable),
        "margin_1_per_s": float(margin),
        "t60_s": float(t60),
        "slowest_mode_hz": float(omega[slow] / (2 * np.pi)),
        "slowest_mode_zeta": float(zeta[slow]),
    }


# ----------------------------------------------------------------------------
# 2. Driven steady-state amplitude for a known excitation rate
# ----------------------------------------------------------------------------
def driven_amplitude(omega, zeta, phi_strike, phi_pickup, f_e,
                     n_harm=60, pulse_width=1e-3):
    """Worst-case (fixed-position) steady-state response to a strike train
    at rate f_e. Returns total output amplitude and per-mode resonance info.

    phi_strike, phi_pickup : (J,) mode-shape values at strike / pickup nodes.
    """
    omega, zeta = np.asarray(omega), np.asarray(zeta)
    n = np.arange(1, n_harm + 1)
    w = 2 * np.pi * f_e * n                              # harmonic freqs [rad/s]
    # finite-width contact pulse lowpasses the comb (Hann ~ sinc^2 rolloff)
    comb = np.sinc(w * pulse_width / (2 * np.pi)) ** 2   # (H,)

    H = 1.0 / (omega[:, None] ** 2 - w[None, :] ** 2
               + 2j * zeta[:, None] * omega[:, None] * w[None, :])   # (J,H)
    contrib = (phi_strike[:, None] * phi_pickup[:, None] * H
               * comb[None, :])                          # (J,H)
    y_amp = float(np.abs(contrib.sum(axis=0)).sum())     # total steady-state

    # resonance flags: nearest harmonic vs. each mode's bandwidth ~ zeta*f
    f_hz = omega / (2 * np.pi)
    bw = zeta * f_hz                                      # half-power bandwidth
    nearest = np.min(np.abs(f_hz[:, None] - (f_e * n)[None, :]), axis=1)
    Q = 1.0 / (2 * zeta)
    resonant = nearest < bw                               # harmonic inside band
    flags = [
        {"mode_hz": float(f_hz[j]), "Q": float(Q[j]),
         "detune_hz": float(nearest[j])}
        for j in np.where(resonant)[0]
    ]
    return {"total_amplitude": y_amp,
            "resonant_modes": sorted(flags, key=lambda d: -d["Q"])}


def sweep_excitation_rate(omega, zeta, phi_strike, phi_pickup,
                          f_lo=5.0, f_hi=200.0, n=400, **kw):
    """Amplitude vs. excitation rate -> pick quiet (or loud) f_e."""
    fs = np.linspace(f_lo, f_hi, n)
    amp = np.array([driven_amplitude(omega, zeta, phi_strike, phi_pickup,
                                     f, **kw)["total_amplitude"] for f in fs])
    return fs, amp


# ----------------------------------------------------------------------------
# 3. Critical time step (only relevant if you TIME-STEP, not modal synthesis)
# ----------------------------------------------------------------------------
def critical_timestep(omega, scheme="verlet"):
    w_max = float(np.max(omega))
    limits = {"verlet": 2.0, "leapfrog": 2.0, "rk4": 2.785}
    if scheme not in limits:
        raise ValueError("explicit euler is unstable for oscillators; "
                         "use verlet/rk4, or an implicit scheme (no limit)")
    return {"omega_max_rad_s": w_max,
            "f_max_hz": w_max / (2 * np.pi),
            "dt_crit_s": limits[scheme] / w_max,
            "min_sample_rate_hz": w_max / (2 * np.pi) * 2}  # Nyquist too


# ----------------------------------------------------------------------------
# 4. Floquet check: the real instability route for a time-varying contact
# ----------------------------------------------------------------------------
def floquet_multipliers(M, C, K_of_t, period, steps=4000):
    """Integrate the 2N state-transition (monodromy) matrix over one traversal
    period for a PERIODICALLY TIME-VARYING stiffness K_of_t(t).

    Stable iff spectral radius <= 1 (allow tiny numerical slack).
    Unstable multipliers appear near parametric-resonance tongues f_e ~ 2*f_j.
    Only needed if the moving exciter modulates M or K -- if the traversal is
    purely additive forcing, the homogeneous system is LTI and always stable.
    """
    from scipy.integrate import solve_ivp
    N = M.shape[0]
    Minv = np.linalg.inv(M)

    def rhs(t, Y):
        Y = Y.reshape(2 * N, 2 * N)
        A = np.zeros((2 * N, 2 * N))
        A[:N, N:] = np.eye(N)
        A[N:, :N] = -Minv @ K_of_t(t)
        A[N:, N:] = -Minv @ C
        return (A @ Y).ravel()

    Y0 = np.eye(2 * N).ravel()
    sol = solve_ivp(rhs, (0, period), Y0, t_eval=[period],
                    max_step=period / steps, rtol=1e-8, atol=1e-10)
    Phi = sol.y[:, -1].reshape(2 * N, 2 * N)
    mu = np.linalg.eigvals(Phi)
    rho = float(np.max(np.abs(mu)))
    return {"spectral_radius": rho, "stable": rho <= 1.0 + 1e-6,
            "multipliers": mu}


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    J = 30
    f_hz = np.sort(rng.uniform(80, 6000, J))
    omega = 2 * np.pi * f_hz
    zeta = rng.uniform(2e-4, 5e-3, J)          # lightly damped -> rings
    phi_s = rng.normal(size=J)
    phi_p = rng.normal(size=J)

    print("control:", control_stability(omega, zeta))
    print("dt:", critical_timestep(omega, "verlet"))
    r = driven_amplitude(omega, zeta, phi_s, phi_p, f_e=25.0)
    print(f"amplitude @25Hz: {r['total_amplitude']:.3f}, "
          f"resonant modes: {len(r['resonant_modes'])}")
    fs, amp = sweep_excitation_rate(omega, zeta, phi_s, phi_p)
    print(f"quietest f_e in sweep: {fs[np.argmin(amp)]:.1f} Hz "
          f"(amp {amp.min():.3f}); loudest: {fs[np.argmax(amp)]:.1f} Hz "
          f"(amp {amp.max():.3f})")
