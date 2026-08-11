"""LiveModelDataSource: DataSource that generates its target by running a SonificationModel forward right now."""
from __future__ import annotations

from data.ports import TrainingExample


class LiveModelDataSource:
    """
    Generates each example's target by calling a models.ports.SonificationModel's
    forward() right now, rather than reading a cached file — the "target
    might be the output of another model" case. The intended use is a
    SonoboxModel as the ground-truth target generator for
    DiffSpringMassModel training (see
    diff_spring_mass.real_config's module docstring: "given a sound
    recording plus its driving trajectory, reconstruct a spring-mass
    model") — but this source doesn't know or care which model it's
    wrapping, only that it satisfies SonificationModel.

    No caching: every get() call re-runs forward(). Use
    filesystem_source.FilesystemDataSource.save() to persist a generated
    target once and reuse it instead of regenerating on every get().
    """

    def __init__(self, model, excitation_by_id: dict, forward_kwargs_by_id: dict | None = None) -> None:
        """
        Args:
            model: a models.ports.SonificationModel to call forward() on.
            excitation_by_id: {example_id: excitation} — excitation's
                shape/type must match whatever `model.forward()` expects.
            forward_kwargs_by_id: optional {example_id: {kwarg: value}}
                extra keyword arguments for that id's forward() call (e.g.
                SonoboxModel.forward's recording_path, which is per-example).
        """
        self._model = model
        self._excitation_by_id = excitation_by_id
        self._forward_kwargs_by_id = forward_kwargs_by_id or {}

    def list_ids(self) -> list[str]:
        return list(self._excitation_by_id)

    def get(self, example_id: str) -> TrainingExample:
        excitation = self._excitation_by_id[example_id]
        kwargs = self._forward_kwargs_by_id.get(example_id, {})
        target = self._model.forward(excitation, **kwargs)
        return TrainingExample(
            excitation=excitation,
            target=target,
            metadata={"source": "live_model", "id": example_id, "model": type(self._model).__name__},
        )
