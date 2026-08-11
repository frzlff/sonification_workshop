"""
Interfaces (ports) for sonification models: turning an excitation
trajectory into audio (forward) and, for models that support it, fitting
the model's parameters to reproduce a target audio signal (train).

Every approach in this repo for turning OCT-derived excitation into sound —
SonoBox, diff_spring_mass, any future model — implements SonificationModel.
SonoBox (models.sonobox_model.SonoboxModel) only ever implements that: it's
a live physical/software simulation driven over OSC, with no gradient to
give back. TrainableSonificationModel is the narrower interface only
differentiable models (models.diff_spring_mass_model.DiffSpringMassModel,
any future JAX/torch model) can satisfy.

`excitation` is intentionally untyped here: what a model needs to run
forward is genuinely model-specific (SonoboxModel wants a live per-tick
force schedule replayed in real time; DiffSpringMassModel wants a batched
dense per-sample array) — see each concrete model's own docstring for what
it expects. What *is* shared, and worth a real type, is the output: every
model produces audio at a sample rate, and every fit target is shaped
exactly like that output — hence AudioSignal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class AudioSignal:
    """A single-channel waveform + its sample rate — every SonificationModel.forward() return value, and every fit target."""
    samples: np.ndarray
    sample_rate: int


@runtime_checkable
class SonificationModel(Protocol):
    """Forward-only: excitation -> audio."""

    def forward(self, excitation: Any) -> AudioSignal:
        """Run this model forward. `excitation`'s shape/type is model-specific — see the concrete implementation."""
        ...


@runtime_checkable
class TrainableSonificationModel(SonificationModel, Protocol):
    """
    Extends SonificationModel with what's needed to fit this model's
    parameters to a target. Not implemented by every model — e.g. SonoBox
    itself is a SonificationModel but NOT a TrainableSonificationModel.
    """

    def loss(self, excitation: Any, target: AudioSignal) -> float:
        """Current loss between forward(excitation) and target, without taking an optimizer step."""
        ...

    def fit_step(self, excitation: Any, target: AudioSignal) -> float:
        """One optimizer step toward reproducing target when driven by excitation. Returns the pre-update loss."""
        ...

    def parameters(self) -> Any:
        """This model's current trainable parameters (a JAX/torch pytree — model-specific)."""
        ...
