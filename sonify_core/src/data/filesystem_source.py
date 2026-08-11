"""FilesystemDataSource: DataSource reading precomputed (excitation, target) pairs from disk."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from data.ports import TrainingExample
from models.ports import AudioSignal

EXCITATION_SUFFIX = ".excitation.npy"
TARGET_SUFFIX = ".target.wav"


class FilesystemDataSource:
    """
    Reads (excitation, target) pairs already lying around in `directory`, by
    naming convention: `{example_id}.excitation.npy` (a dense array — see
    diff_spring_mass.processing_model_jax.simulate_jax's excitation_forces
    shape) and `{example_id}.target.wav`. No matching/indexing logic beyond
    that — this source doesn't care how those files got there (hand-placed,
    a precompute script, LiveModelDataSource output saved once and reused).
    """

    def __init__(self, directory) -> None:
        self._directory = Path(directory)

    def list_ids(self) -> list[str]:
        return sorted(p.name[: -len(EXCITATION_SUFFIX)] for p in self._directory.glob(f"*{EXCITATION_SUFFIX}"))

    def get(self, example_id: str) -> TrainingExample:
        excitation_path = self._directory / f"{example_id}{EXCITATION_SUFFIX}"
        target_path = self._directory / f"{example_id}{TARGET_SUFFIX}"
        if not excitation_path.exists():
            raise KeyError(f"No excitation file for {example_id!r} at {excitation_path}")

        excitation = np.load(excitation_path)
        samples, sample_rate = sf.read(target_path)
        return TrainingExample(
            excitation=excitation,
            target=AudioSignal(samples=samples, sample_rate=sample_rate),
            metadata={"source": "filesystem", "id": example_id, "directory": str(self._directory)},
        )

    def save(self, example_id: str, excitation: np.ndarray, target: AudioSignal) -> None:
        """Write `excitation`/`target` under this source's naming convention, so a later FilesystemDataSource(directory) can get() them — the precompute-once-reuse-later path."""
        self._directory.mkdir(parents=True, exist_ok=True)
        np.save(self._directory / f"{example_id}{EXCITATION_SUFFIX}", np.asarray(excitation))
        # subtype="FLOAT": a plain sf.write() on float data defaults to 16-bit
        # PCM, which quantizes the target — a real (if small) loss-signal
        # distortion for whatever trains against it. 32-bit float preserves
        # full precision, matching event_sonification.generate_cue.save_wav's
        # convention.
        sf.write(self._directory / f"{example_id}{TARGET_SUFFIX}", target.samples, target.sample_rate, subtype="FLOAT")
