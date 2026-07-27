"""
Render audio from the trained spring-mass model, save as .wav, and
analyze with a mel spectrogram (side-by-side vs. the target sample).

Dependencies:
    pip install soundfile matplotlib librosa      # librosa only for mel plot
(soundfile writes wav; scipy.io.wavfile works too if you prefer.)

Usage sketch (JAX version, jax_modal_fit.py):

    from jax_modal_fit import make_spec, make_protocol, synthesize, fit, ...
    params = fit(...)                                  # trained pytree
    demo_proto = make_protocol(spec, f_e=18.0, v=0.5)  # ANY new protocol!
    y = synthesize(params, spec, demo_proto)           # jnp array (T,)
    save_wav("demo.wav", y, sr=16_000)
    plot_mel_comparison(y, y_target, sr=16_000)

PyTorch version (modal_synthesis_fit.py) is identical except:
    y, _ = synthesize(region, exc, log_alpha, log_beta)   # region = ExplicitSystem,
                                                           # known boundaries -- no tau
    y = y.detach()                                     # then save_wav(...)
"""

import numpy as np


# ----------------------------------------------------------------------------
# WAV export
# ----------------------------------------------------------------------------
def to_numpy(y):
    """Accept jnp array, torch tensor, or np array."""
    if hasattr(y, "detach"):                 # torch
        y = y.detach().cpu().numpy()
    return np.asarray(y, dtype=np.float64)


def save_wav(path, y, sr=16_000, peak=0.95):
    """Normalize to `peak` and write 16-bit PCM wav."""
    y = to_numpy(y)
    y = peak * y / (np.max(np.abs(y)) + 1e-12)
    try:
        import soundfile as sf
        sf.write(path, y.astype(np.float32), sr, subtype="PCM_16")
    except ImportError:                      # fallback: scipy
        from scipy.io import wavfile
        wavfile.write(path, sr, (y * 32767).astype(np.int16))
    print(f"wrote {path}  ({len(y)/sr:.2f} s @ {sr} Hz)")


# ----------------------------------------------------------------------------
# Mel spectrogram analysis
# ----------------------------------------------------------------------------
def plot_mel_comparison(y_model, y_target=None, sr=16_000,
                        n_mels=128, n_fft=2048, hop=256,
                        out_png="mel_comparison.png"):
    """Log-mel spectrogram of the model output, optionally next to the
    target sample -- the visual counterpart of the training loss."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa
    import librosa.display

    def logmel(y):
        S = librosa.feature.melspectrogram(
            y=to_numpy(y).astype(np.float32), sr=sr,
            n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmax=sr / 2)
        return librosa.power_to_db(S, ref=np.max)

    sigs = [("model", y_model)] + ([("target", y_target)]
                                   if y_target is not None else [])
    fig, axes = plt.subplots(1, len(sigs), figsize=(7 * len(sigs), 4),
                             squeeze=False)
    for ax, (name, y) in zip(axes[0], sigs):
        img = librosa.display.specshow(logmel(y), sr=sr, hop_length=hop,
                                       x_axis="time", y_axis="mel",
                                       fmax=sr / 2, ax=ax)
        ax.set_title(f"log-mel: {name}")
    fig.colorbar(img, ax=axes[0].tolist(), format="%+2.0f dB")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"wrote {out_png}")


# ----------------------------------------------------------------------------
# Torch-native mel alternative (no librosa): torchaudio
# ----------------------------------------------------------------------------
def logmel_torchaudio(y_torch, sr=16_000, n_mels=128, n_fft=2048, hop=256):
    """Returns (n_mels, frames) log-mel tensor -- useful if you want a mel
    term inside the TRAINING loss as well (differentiable)."""
    import torch
    import torchaudio
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    return torch.log(mel(y_torch) + 1e-7)


# ----------------------------------------------------------------------------
# Demo-friendly extras
# ----------------------------------------------------------------------------
def render_impulse_at(params, spec, position, synthesize_fn, make_protocol_fn,
                      sr=16_000):
    """Single clean strike at one chain position: the 'pluck one point and
    listen' demo. Implemented as a degenerate protocol with one strike."""
    import jax.numpy as jnp
    proto = make_protocol_fn(spec, f_e=0.5, v=0.0)     # 1 strike at t=1s
    proto = proto._replace(
        strike_w=jnp.ones_like(proto.strike_w[:1]).at[:].set(
            _one_hot_pos(position, spec)),
        strike_samp=proto.strike_samp[:1])
    return synthesize_fn(params, spec, proto)


def _one_hot_pos(position, spec, sigma=0.02):
    import jax.numpy as jnp
    w = jnp.exp(-0.5 * ((position - spec.x) / sigma) ** 2)
    return (w / w.sum())[None, :]
