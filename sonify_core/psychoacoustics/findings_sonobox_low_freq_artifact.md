# SonoBox: dominant ~24.5Hz low-frequency artifact

**Date:** 2026-07-07
**Recording analyzed:** `runs/physics_based_injection_000_inference_06_07_2026_23_56_27/recording.wav`
(physics-based pipeline, `ioct_sonification.py`, `--ranges INCREMENTAL`, 44.1kHz/16-bit, 47.78s)

## Question

SonoBox output is perceived as a low-level frequency dominating the mix. Is this a
sample-rate artifact?

## Answer: no. It's the A-scan sonification thread's control rate leaking into audio.

### Ruled out

- **DC / near-DC bias from sonifying raw mass position** (no DC-blocking filter exists
  anywhere in `miTappedPhyAudioClient.process()` — only a 1-pole low-pass "warmth"
  filter and a `tanh` soft-clipper). Measured: the 0-2Hz band holds only **0.01%** of
  total PSD power. Not the cause.
- **OSC parameter updates (`/rescale/params` etc.) applied as hard, un-interpolated
  steps** exciting transients at the literal control rates. Measured: the 8-12Hz band
  (10Hz `ilm_rpe_rate`) and 55-65Hz band (60Hz-ish) each hold **<0.1%** of total power.
  Not the cause, at least not at those specific rates.
- **OCT frame input rate.** Actual average framerate for this run was **10.25 fps**
  (489 frames / 47.68s, from `video_timing.json`). 24.5Hz is not a clean multiple of
  10.25Hz (ratio ≈ 2.39). Not the cause.

### Confirmed cause

Welch PSD (`scipy.signal.welch`, `nperseg=2**17`) on the mono-summed recording shows:

- **12-55Hz band absorbs ~60% of total signal power.**
- Sharp dominant peaks at **24.56Hz and 24.90Hz**, with clean harmonics at
  **~49, ~74, ~98, ~123Hz** (2×, 3×, 4×, 5× the fundamental).
- A spectrogram (STFT, `nperseg=8192`) shows this band is not constant: it ramps up
  over the first ~7s, plateaus (dominant) from ~t=7s to ~t=28s, then drops sharply
  for the remainder of the recording — i.e. it's tied to specific interaction
  segments/parameters, not a fixed idle hum of the whole system.

This lines up almost exactly with **`sonification_rate`, defaulting to 25.0Hz**
(`ioct_sonification.py` CLI default). The A-scan driver runs on its own thread,
decoupled from the ~10fps frame loop:

```python
# pipeline/base.py
def a_scan_callback(self) -> None:
    """Drive the physics model with A-scan forces. Call at sonification_rate Hz."""
    node_magnitudes, ready = self.live_state.read_for_ascan()
    if not ready or node_magnitudes is None:
        return
    sonify_ascan(forces=node_magnitudes, separate_f_components=self.sep_f_components)
```

```python
# pipeline/base.py, start_sonification_timer._worker
def _worker(callback, rate_hz, stop_event):
    period = 1.0 / rate_hz
    while not stop_event.is_set():
        callback()
        time.sleep(period)
```

Every ~40ms this pushes a fresh, **un-interpolated** force value into the SonoBox
spring network (parameters are set via hard `inter.setParam(...)` / mass force calls
in `processing_sonobox/ocs.pde`, no smoothing/ramping). A metronomic step-forcing
function at ~25Hz imprints itself directly as an audible tone at that rate plus
harmonics. The measured 24.56-24.9Hz (vs. nominal 25.0Hz) is consistent with normal
Python thread scheduling overhead (`callback()` execution time on top of `sleep()`)
making the real firing rate land a few percent under nominal.

## Takeaway

This is a **control-rate forcing artifact**, not a sample-rate or DC issue. The
sonification thread's update cadence is itself audible because updates are stepped,
not interpolated.

## Possible fixes (not yet implemented)

- Interpolate/ramp `node_magnitudes` between successive A-scan updates instead of
  stepping them.
- Raise `sonification_rate` well above the audible range (e.g. >150-200Hz) so any
  residual stepping artifact aliases to an inaudible/less-audible frequency.
- Apply a gentle high-pass (e.g. >40-50Hz) in the SonoBox output chain to attenuate
  this band without harming the ILM/RPE/vitreous tonal ranges (200-3400Hz), if
  interpolating the driver isn't practical.

## How to reproduce this check

```bash
python3 - <<'PYEOF'
import numpy as np
from scipy.io import wavfile
from scipy import signal

path = "runs/physics_based_injection_000_inference_06_07_2026_23_56_27/recording.wav"
sr, data = wavfile.read(path)
if data.ndim > 1:
    data = data.mean(axis=1)
data = data.astype(np.float64) / 32768.0

nperseg = 2**17
f, Pxx = signal.welch(data, fs=sr, nperseg=nperseg, noverlap=nperseg // 2, scaling="density")

idx = np.argsort(Pxx)[::-1][:10]
for i in idx:
    print(f"f={f[i]:8.2f} Hz   Pxx={Pxx[i]:.4e}")
PYEOF
```
