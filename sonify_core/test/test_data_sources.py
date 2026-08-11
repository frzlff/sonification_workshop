"""Tests for data.ports.DataSource implementations: FilesystemDataSource and LiveModelDataSource."""
import numpy as np
import pytest

from data.filesystem_source import FilesystemDataSource
from data.live_model_source import LiveModelDataSource
from data.ports import DataSource
from models.ports import AudioSignal


class _FakeModel:
    """A minimal SonificationModel: returns a fixed AudioSignal, records what it was called with."""

    def __init__(self, signal):
        self.signal = signal
        self.calls = []

    def forward(self, excitation, **kwargs):
        self.calls.append((excitation, kwargs))
        return self.signal


class TestFilesystemDataSource:
    def test_save_then_get_round_trips(self, tmp_path):
        source = FilesystemDataSource(tmp_path)
        excitation = np.array([[1.0, 2.0], [3.0, 4.0]])
        target = AudioSignal(samples=np.array([0.1, 0.2, 0.3], dtype=np.float32), sample_rate=44100)

        source.save("seq_a", excitation, target)
        example = source.get("seq_a")

        np.testing.assert_array_equal(example.excitation, excitation)
        np.testing.assert_allclose(example.target.samples, target.samples, atol=1e-6)
        assert example.target.sample_rate == 44100
        assert example.metadata["id"] == "seq_a"

    def test_list_ids_reflects_saved_examples(self, tmp_path):
        source = FilesystemDataSource(tmp_path)
        target = AudioSignal(samples=np.zeros(10, dtype=np.float32), sample_rate=44100)
        source.save("b", np.zeros((1, 1)), target)
        source.save("a", np.zeros((1, 1)), target)

        assert source.list_ids() == ["a", "b"]

    def test_get_missing_id_raises_key_error(self, tmp_path):
        source = FilesystemDataSource(tmp_path)
        with pytest.raises(KeyError):
            source.get("missing")

    def test_satisfies_data_source_protocol(self, tmp_path):
        assert isinstance(FilesystemDataSource(tmp_path), DataSource)


class TestLiveModelDataSource:
    def test_get_generates_target_via_model_forward(self):
        signal = AudioSignal(samples=np.array([1.0, 2.0]), sample_rate=44100)
        model = _FakeModel(signal)
        source = LiveModelDataSource(model, excitation_by_id={"seq_a": "some-excitation"})

        example = source.get("seq_a")

        assert example.target is signal
        assert example.excitation == "some-excitation"
        assert model.calls == [("some-excitation", {})]

    def test_forward_kwargs_are_passed_through_per_id(self):
        model = _FakeModel(AudioSignal(samples=np.zeros(1), sample_rate=44100))
        source = LiveModelDataSource(
            model, excitation_by_id={"seq_a": "exc"},
            forward_kwargs_by_id={"seq_a": {"recording_path": "/tmp/out.wav"}},
        )

        source.get("seq_a")

        assert model.calls == [("exc", {"recording_path": "/tmp/out.wav"})]

    def test_get_missing_id_raises_key_error(self):
        source = LiveModelDataSource(_FakeModel(None), excitation_by_id={})
        with pytest.raises(KeyError):
            source.get("missing")

    def test_list_ids_reflects_configured_excitations(self):
        source = LiveModelDataSource(_FakeModel(None), excitation_by_id={"a": 1, "b": 2})
        assert source.list_ids() == ["a", "b"]

    def test_satisfies_data_source_protocol(self):
        assert isinstance(LiveModelDataSource(_FakeModel(None), {}), DataSource)
