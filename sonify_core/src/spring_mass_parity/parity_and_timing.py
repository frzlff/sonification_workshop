"""
parity_and_timing.py
====================
Run the Python spring-mass engine (processing_model.py) under a
reproducible excitation, and benchmark its throughput. Run directly:

    python -m spring_mass_parity.parity_and_timing

To compare against a real SonoBox run instead of the synthetic demo config
below: build a `System` from a real session's config (e.g. whatever
sound_model_config_init() wrote to /tmp/son_config.json for that session),
export SonoBox's own per-listener signal for the same excitation, and pass
both arrays to `compare_outputs()`.

The demo config here is NOT sonify_core/src/sonification_configs/template.json.
That file's own driver/listener lists reference node indices beyond its own
declared grid size, and one driver name ("m_1_10") doesn't even parse as
"m_i_j_k" -- loading it in SonoBox's "3D" mode as-is would crash the real
app with a NullPointerException (see processing_model.py's module
docstring). Real sessions never hit this: they regenerate drivers/listeners
at runtime via sonify_core/src/pipeline/init.py:sound_model_config_init,
which always produces a well-formed, self-consistent config. This script's
`_demo_config()` follows that same real convention (a full center column of
drivers) at a small grid size, instead of trying to patch the stale fixture.

Requires: numpy
"""
import time
import numpy as np
from .processing_model import build_system, simulate, impulse_train, traversal


def _demo_config(dx=8, dy=8, dz=1, distance=3.2, friction=0.08):
    """A small, self-consistent config in the same shape
    sound_model_config_init() produces at runtime: a full center column of
    drivers, geometry.dy == sum(numNodesPerLayer)."""
    return {
        "model": "3D",
        "global_friction": friction,
        "geometry": {
            "numLayers": 1,
            "numNodesPerLayer": [dy],
            "distance": distance,
            "dx": dx, "dy": dy, "dz": dz,
            "interactionType": "SECOND",
        },
        "parameters": {"K": [1.4, 1.4, 5.0], "M": [96.15, 96.15, 96.15], "C": [0.01, 1, 0.5]},
        "sonification_set_up": {
            "drivers": [f"m_{dx // 2}_{j}_0" for j in range(dy)],
            "listeners": [f"m_1_{dy - 1}_0", f"m_{dx - 2}_{dy - 1}_0"],
        },
    }


def summarize(sys):
    dimX, dimY, dimZ = sys.dims
    print("=" * 68)
    print(f"grid: {dimX}x{dimY}x{dimZ} ({len(sys.pos0)} nodes, "
          f"{sys.ground.sum()} fixed corners)   springs: {len(sys.springs_i)}")
    print(f"drivers   (node idx): {sys.drivers.tolist()}")
    print(f"listeners (node idx): {sys.listeners.tolist()}")
    print(f"K={sys.springs_K[0]}  M=1/{sys.inv_mass[~sys.ground][0]:.4g}  Z={sys.springs_C[0]}  "
          f"friction={sys.friction}  spacing={sys.spacing}")
    print("=" * 68)


def compare_outputs(a, b):
    """a, b: (T, L) arrays. Returns per-listener metrics."""
    T = min(len(a), len(b))
    a, b = a[:T], b[:T]
    res = []
    for l in range(a.shape[1]):
        x, y = a[:, l], b[:, l]
        rmse = float(np.sqrt(np.mean((x - y) ** 2)))
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            corr = 1.0 if rmse < 1e-9 else 0.0   # constant-signal guard
        else:
            corr = float(np.mean((x - x.mean()) * (y - y.mean()))
                         / (np.std(x) * np.std(y)))
        Sx, Sy = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
        spec = float(np.mean(np.abs(np.log(Sx + 1e-7) - np.log(Sy + 1e-7))))
        res.append({"listener": l, "rmse": rmse, "correlation": corr,
                    "log_spectral_dist": spec})
    return res


def benchmark(sys, exc, n_steps=5000, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        simulate(sys, exc, n_steps)
        best = min(best, time.perf_counter() - t0)
    return {"steps": n_steps, "wall_s": best,
            "steps_per_s": n_steps / best,
            "us_per_step": best / n_steps * 1e6}


def main():
    cfg = _demo_config()
    sys = build_system(cfg)
    summarize(sys)

    exc = traversal(sys.drivers, len(sys.pos0), dwell=150, amp=5.0, axis=1)
    n_steps = 4000
    out = simulate(sys, exc, n_steps)
    print(f"\nsimulated {n_steps} steps (audio samples) -> "
          f"listener signal shape {out.shape}")
    print(f"per-listener RMS: {np.sqrt(np.mean(out ** 2, axis=0)).round(6)}")

    bench = benchmark(sys, exc, n_steps=5000)
    print(f"\nbenchmark: {bench['steps_per_s']:.0f} steps/s  "
          f"({bench['us_per_step']:.1f} us/step, "
          f"{bench['wall_s'] * 1000:.1f} ms for {bench['steps']} steps)")
    print(f"  (real time: {bench['steps'] / 44100 * 1000:.1f} ms of audio "
          f"at the 44100 Hz rate SonoBox runs its physics at)")

    m = compare_outputs(out, out)
    print(f"\nself-compare (should be rmse 0, corr 1): "
          f"rmse={m[0]['rmse']:.1e}, corr={m[0]['correlation']:.3f}")


if __name__ == "__main__":
    main()
