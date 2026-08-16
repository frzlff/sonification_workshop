"""No-op SoundEngineTransport — the default for sessions that never need to send anything."""
from __future__ import annotations


class NullTransport:
    """
    Does nothing on every call. Used as BaseIOCTSonification's default
    transport, so constructing a session never has an OSC/SonoBox side
    effect unless the caller explicitly injects a real transport (see
    transport.osc_transport.OSCTransport) — e.g.
    scripts/export_real_config.py reconstructs a session's real config
    purely from its tracking/segmentation state and never starts the
    excitation timers that would call transport.* at all, so it never
    needs anything more than this.
    """

    def set_sonification_params(self, config, means, std, damping, classes, **kwargs) -> None:
        pass

    def sonify_ascan(self, forces, *, separate_f_components: bool = False, ramp: bool = False) -> None:
        pass

    def sonify_ilm_rpe(self, f_ilm: float, f_rpe: float) -> None:
        pass

    def set_jitter(self, amplitude_jitter: float, cutoff_jitter: float, rate: float = 5.0, enabled: bool = True) -> None:
        pass

    def start_recording(self, recording_path: str) -> None:
        pass

    def stop_recording(self) -> None:
        pass

    def send_debug_message(self, message: str) -> None:
        pass
