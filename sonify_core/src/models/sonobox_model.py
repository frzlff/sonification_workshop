"""SonoboxModel: forward-only SonificationModel driving a live SonoBox subprocess over OSC."""
from __future__ import annotations

import os
import subprocess
import time

import numpy as np
import soundfile as sf

from models.ports import AudioSignal
from utils.processing_utils import finalize_simulator_and_recording

DEFAULT_TICK_RATE_HZ = 25.0
DEFAULT_STARTUP_WAIT_S = 5.0


class SonoboxModel:
    """
    Forward-only SonificationModel: launches a fresh SonoBox subprocess,
    replays a precomputed excitation schedule over OSC (rather than
    tracking/segmenting live OCT frames the way pipeline.loop.run_frame_loop
    does), and returns whatever it recorded. This is SonoBox as one
    pluggable model among others — decoupled from the full
    tracking/segmentation research pipeline in pipeline/ and
    ioct_sonification.py, which drives SonoBox from live OCT frames instead
    of a precomputed schedule.

    Not a TrainableSonificationModel: SonoBox has no gradient to give back,
    only the forward path — matching what SonoBox itself actually offers.

    Subprocess launch/teardown reuses utils.processing_utils'
    finalize_simulator_and_recording (the same helper
    ioct_sonification.run_sonification uses), so this doesn't reinvent
    SonoBox's process lifecycle handling. The tick-replay loop itself is new
    — nothing before this replayed a precomputed excitation schedule outside
    the live, tracking-driven frame loop.
    """

    def __init__(
        self,
        transport,
        *,
        simulator_path: str,
        tick_rate_hz: float = DEFAULT_TICK_RATE_HZ,
        startup_wait_s: float = DEFAULT_STARTUP_WAIT_S,
    ) -> None:
        """
        Args:
            transport: a transport.ports.SoundEngineTransport (e.g.
                transport.osc_transport.OSCTransport) to drive SonoBox
                through.
            simulator_path: path to the SonoBox launch script (see
                sonify_core/scripts/simulator_script.sh).
            tick_rate_hz: replay rate for `excitation`'s rows — matches the
                A-scan excitation rate a live session would use
                (BaseIOCTSonification.sonification_rate).
            startup_wait_s: grace period after launching SonoBox before
                sending excitation, so its JVM/audio device finishes
                booting (see BaseIOCTSonification.show_startup_preview).
        """
        self._transport = transport
        self._simulator_path = simulator_path
        self._tick_rate_hz = tick_rate_hz
        self._startup_wait_s = startup_wait_s

    def forward(self, excitation: np.ndarray, *, recording_path: str, log_path: str | None = None) -> AudioSignal:
        """
        Args:
            excitation: (n_ticks, num_nodes_y) array — row i is the per-node
                A-scan force snapshot sent as one transport.sonify_ascan()
                call at tick i. This is the same zero-order-hold
                representation pipeline.base's live A-scan timer sends (see
                diff_spring_mass.real_config.extract_excitation's module
                docstring), just precomputed instead of read from a live
                session's state.
            recording_path: absolute path SonoBox should write its live WAV
                recording to (also where forward() reads it back from).
            log_path: optional path to redirect SonoBox's stdout/stderr to.

        Returns:
            The recorded AudioSignal.

        Blocks for roughly len(excitation) / tick_rate_hz seconds — SonoBox's
        excitation is inherently real-time/wall-clock paced, unlike
        DiffSpringMassModel.forward()'s batched, non-real-time simulation.
        """
        process = self._start_simulator(log_path)
        time.sleep(self._startup_wait_s)

        self._transport.start_recording(recording_path)
        self._replay(excitation)
        self._transport.stop_recording()

        finalize_simulator_and_recording(
            process,
            staging_recording_path=recording_path,
            run_folder_path=os.path.dirname(recording_path) or ".",
            staging_log_path=log_path or "",
        )

        samples, sample_rate = sf.read(recording_path)
        return AudioSignal(samples=samples, sample_rate=sample_rate)

    def _start_simulator(self, log_path: str | None):
        kwargs = {}
        if log_path:
            kwargs["stdout"] = kwargs["stderr"] = open(log_path, "w")
        return subprocess.Popen([self._simulator_path], preexec_fn=os.setsid, **kwargs)

    def _replay(self, excitation: np.ndarray) -> None:
        """Send one sonify_ascan() call per row of `excitation`, paced at tick_rate_hz. Split out from forward() so it's testable without a real subprocess (see test_sonobox_model.py)."""
        period_s = 1.0 / self._tick_rate_hz
        for tick_forces in np.asarray(excitation):
            self._transport.sonify_ascan(np.asarray(tick_forces)[:, None])
            time.sleep(period_s)
