"""
Tests for models.sonobox_model.SonoboxModel's excitation-replay scheduling —
the part testable without a real SonoBox subprocess/display. forward()'s
subprocess launch/teardown reuses utils.processing_utils'
finalize_simulator_and_recording (already exercised via ioct_sonification.py's
own use of it); what's new and tested here is _replay()'s tick-by-tick
transport.sonify_ascan() scheduling.
"""
import numpy as np
import pytest

from models.ports import SonificationModel
from models.sonobox_model import SonoboxModel

from fakes import RecordingTransport


class TestProtocolConformance:
    def test_satisfies_sonification_model(self):
        model = SonoboxModel(RecordingTransport(), simulator_path="")
        assert isinstance(model, SonificationModel)


class TestReplay:
    def test_sends_one_sonify_ascan_call_per_excitation_row_in_order(self, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _: None)
        transport = RecordingTransport()
        model = SonoboxModel(transport, simulator_path="", tick_rate_hz=25.0)
        excitation = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        model._replay(excitation)

        calls = transport.calls_to("sonify_ascan")
        assert len(calls) == 2
        first_args, _ = calls[0]
        second_args, _ = calls[1]
        np.testing.assert_array_equal(first_args[0].ravel(), [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(second_args[0].ravel(), [4.0, 5.0, 6.0])

    def test_paces_replay_at_tick_rate(self, monkeypatch):
        sleep_calls = []
        monkeypatch.setattr("time.sleep", sleep_calls.append)
        transport = RecordingTransport()
        model = SonoboxModel(transport, simulator_path="", tick_rate_hz=50.0)

        model._replay(np.zeros((3, 2)))

        assert sleep_calls == pytest.approx([0.02, 0.02, 0.02])

    def test_empty_excitation_sends_and_sleeps_nothing(self, monkeypatch):
        sleep_calls = []
        monkeypatch.setattr("time.sleep", sleep_calls.append)
        transport = RecordingTransport()
        model = SonoboxModel(transport, simulator_path="", tick_rate_hz=25.0)

        model._replay(np.zeros((0, 3)))

        assert transport.calls == []
        assert sleep_calls == []
