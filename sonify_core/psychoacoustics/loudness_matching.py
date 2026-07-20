"""
GUI loudness matching task (method of adjustment).

Protocol per participant per cue:
  1. AlternatingPlayer cycles: reference → 400 ms silence → test → 400 ms silence
  2. Participant moves slider (±24 dB, 0.5 dB steps) until test sounds equally loud
  3. On confirm, gain_db + gain_linear are appended to output_csv
  4. Repeat n_repetitions times per cue in randomised order
  5. Mean gain_db per cue is returned as the per-participant calibration offset
"""
from __future__ import annotations

import csv
import random
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import ttk


# ---------------------------------------------------------------------------
# Playback engine
# ---------------------------------------------------------------------------

class AlternatingPlayer:
    """
    Cycles reference → silence → test (at current gain) → silence → repeat.

    Gain is read at the start of each test segment so slider adjustments
    take effect on the next cycle without interrupting current playback.
    """

    SILENCE_S: float = 0.4

    def __init__(self, reference: np.ndarray, test: np.ndarray, sr: int) -> None:
        self.reference = reference
        self.test = test
        self.sr = sr
        self.gain_linear: float = 1.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        sd.stop()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _play(self, audio: np.ndarray) -> None:
        sd.play(audio, self.sr)
        sd.wait()

    def _silence(self) -> None:
        n = int(self.SILENCE_S * self.sr)
        sd.play(np.zeros(n, dtype=np.float32), self.sr)
        sd.wait()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._play(self.reference)
            if self._stop.is_set():
                break
            self._silence()
            self._play(self.test * self.gain_linear)
            if self._stop.is_set():
                break
            self._silence()


# ---------------------------------------------------------------------------
# Single matching trial GUI
# ---------------------------------------------------------------------------

class MatchingTask:
    """
    Blocking GUI for one loudness matching trial.

    Usage::

        task = MatchingTask(reference, test, sr=44100,
                            participant="p01", cue_label="cue1",
                            output_csv="results/matching.csv")
        gain_db = task.run()
    """

    SLIDER_MIN_DB: float = -24.0
    SLIDER_MAX_DB: float = 24.0
    SLIDER_STEP_DB: float = 0.5

    def __init__(
        self,
        reference: np.ndarray,
        test: np.ndarray,
        sr: int,
        participant: str,
        cue_label: str,
        output_csv: str,
    ) -> None:
        self.reference = reference
        self.test = test
        self.sr = sr
        self.participant = participant
        self.cue_label = cue_label
        self.output_csv = Path(output_csv)
        self._result_db: Optional[float] = None
        self._player: Optional[AlternatingPlayer] = None

    def run(self) -> float:
        """Open the GUI, block until confirmed, return matched gain in dB."""
        root = tk.Tk()
        root.title(f"Loudness Matching — {self.cue_label}")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", lambda: None)  # block accidental close

        self._build_ui(root)
        self._player = AlternatingPlayer(self.reference, self.test, self.sr)
        self._player.start()
        root.mainloop()
        return self._result_db

    def _build_ui(self, root: tk.Tk) -> None:
        frame = ttk.Frame(root, padding=24)
        frame.grid()

        ttk.Label(
            frame,
            text=(
                "Adjust the slider until the TEST sounds as loud as the REFERENCE.\n"
                "Press Confirm when done."
            ),
            wraplength=420,
            justify="center",
        ).grid(row=0, column=0, columnspan=3, pady=(0, 16))

        ttk.Label(frame, text="Quieter").grid(row=1, column=0, sticky="e", padx=4)

        self._slider_var = tk.DoubleVar(value=0.0)
        ttk.Scale(
            frame,
            from_=self.SLIDER_MIN_DB,
            to=self.SLIDER_MAX_DB,
            variable=self._slider_var,
            orient="horizontal",
            length=380,
            command=self._on_slider,
        ).grid(row=1, column=1, padx=4)

        ttk.Label(frame, text="Louder").grid(row=1, column=2, sticky="w", padx=4)

        self._db_label = ttk.Label(frame, text="0.0 dB", font=("Helvetica", 13))
        self._db_label.grid(row=2, column=0, columnspan=3, pady=8)

        ttk.Button(frame, text="Confirm", command=self._on_confirm).grid(
            row=3, column=0, columnspan=3, pady=(8, 0)
        )

    def _on_slider(self, value: str) -> None:
        snapped = round(float(value) / self.SLIDER_STEP_DB) * self.SLIDER_STEP_DB
        self._slider_var.set(snapped)
        self._db_label.config(text=f"{snapped:+.1f} dB")
        if self._player:
            self._player.gain_linear = 10.0 ** (snapped / 20.0)

    def _on_confirm(self) -> None:
        self._result_db = round(self._slider_var.get() / self.SLIDER_STEP_DB) * self.SLIDER_STEP_DB
        if self._player:
            self._player.stop()
        self._write_result()
        # destroy must happen on the main thread
        for widget in tk._default_root.winfo_children():  # type: ignore[attr-defined]
            pass
        tk._default_root.destroy()  # type: ignore[attr-defined]

    def _write_result(self) -> None:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.output_csv.exists()
        with self.output_csv.open("a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["participant", "cue", "gain_db", "gain_linear"])
            writer.writerow([
                self.participant,
                self.cue_label,
                f"{self._result_db:.2f}",
                f"{10.0 ** (self._result_db / 20.0):.6f}",
            ])


# ---------------------------------------------------------------------------
# Multi-cue session helper
# ---------------------------------------------------------------------------

def run_matching_session(
    cues: dict[str, np.ndarray],
    reference: np.ndarray,
    sr: int,
    participant: str,
    output_csv: str,
    n_repetitions: int = 3,
) -> dict[str, float]:
    """
    Run the full loudness matching protocol for one participant.

    cues: {label: test_audio} — all non-reference cues to match against the
          fixed reference (Cue 3 model output).

    Trials are randomised across repetitions.  Returns mean gain_db per cue
    label — these are the per-participant calibration offsets to store.
    """
    trial_order = list(cues.keys()) * n_repetitions
    random.shuffle(trial_order)

    all_gains: dict[str, list[float]] = {k: [] for k in cues}
    for label in trial_order:
        task = MatchingTask(
            reference=reference,
            test=cues[label],
            sr=sr,
            participant=participant,
            cue_label=label,
            output_csv=output_csv,
        )
        all_gains[label].append(task.run())

    return {label: float(np.mean(gains)) for label, gains in all_gains.items()}
