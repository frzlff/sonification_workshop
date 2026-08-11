"""Interfaces (ports) for training data: one example's excitation+target, and a source you can fetch examples from by id."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from models.ports import AudioSignal


@dataclass(frozen=True)
class TrainingExample:
    """One (excitation, target) pair a TrainableSonificationModel can fit_step()/loss() against."""
    excitation: Any
    target: AudioSignal
    metadata: dict = field(default_factory=dict)


@runtime_checkable
class DataSource(Protocol):
    """
    Where training examples come from — deliberately says nothing about
    *how*: implementations exist for the filesystem
    (filesystem_source.FilesystemDataSource) and for generating a target
    live by running another model (live_model_source.LiveModelDataSource);
    a remote/object-store implementation for GPU-cluster training is a
    future third option that needs no change here.
    """

    def list_ids(self) -> list[str]:
        """Every example id this source can currently get()."""
        ...

    def get(self, example_id: str) -> TrainingExample:
        """Fetch one training example. Raises KeyError if example_id isn't in list_ids()."""
        ...
