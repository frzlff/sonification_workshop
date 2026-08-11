"""
Tests for OSCTransport: the SoundEngineTransport implementation that talks
to SonoBox over OSC. These check OSCTransport forwards to the right OSC
address/args on transport.osc_raw_client.OSC_Transmitt_Process's underlying
python-osc client — not the per-node mass/spring combination math itself,
which is exercised (as a pure function, independent of OSC) by
diff_spring_mass.real_config's mirrored `_spring_params` and
test_diff_spring_mass_real_config.py.
"""
from unittest.mock import patch

import numpy as np
import pytest

from transport.osc_transport import OSCTransport


@pytest.fixture
def transport():
    return OSCTransport("127.0.0.1", 0)


@pytest.fixture
def send_message(transport):
    with patch.object(transport._raw.client, "send_message") as mock:
        yield mock


class TestExcitation:
    def test_sonify_ascan_sends_one_multitoggle_per_row(self, transport, send_message):
        forces = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # 3 nodes x 2 rows
        transport.sonify_ascan(forces)
        assert send_message.call_count == 2
        assert send_message.call_args_list[0].args[0] == "/multipleToggle"

    def test_sonify_ascan_separate_components_uses_sep_address(self, transport, send_message):
        forces = np.zeros((2, 1, 3))
        transport.sonify_ascan(forces, separate_f_components=True)
        assert send_message.call_args_list[0].args[0] == "/multipleToggleSepComponents"

    def test_sonify_ilm_rpe_sends_expected_address_and_values(self, transport, send_message):
        transport.sonify_ilm_rpe(f_ilm=0.5, f_rpe=1.5)
        send_message.assert_called_once_with("/toggle_ILM_RPE", [0.5, 1.5])


class TestSessionLifecycle:
    def test_start_recording_forwards_path(self, transport, send_message):
        transport.start_recording("/abs/runs/_staging/recording.wav")
        send_message.assert_called_once_with("/record/start", ["/abs/runs/_staging/recording.wav"])

    def test_stop_recording_sends_record_end(self, transport, send_message):
        transport.stop_recording()
        send_message.assert_called_once_with("/record/end", [])

    def test_send_debug_message_forwards_text(self, transport, send_message):
        transport.send_debug_message("hello")
        send_message.assert_called_once_with("/debug", ["hello"])

    def test_set_jitter_forwards_all_args(self, transport, send_message):
        transport.set_jitter(0.2, 0.3, rate=7.0, enabled=False)
        send_message.assert_called_once_with("/set/jitter", [0.2, 0.3, 7.0, 0])


class TestSetSonificationParams:
    def test_sends_one_mass_message_per_node_and_at_least_one_spring_message(self, transport, send_message):
        means = np.ones((2, 2))
        std = np.full((2, 2), 4.0)
        damping = np.full((2, 2), 0.1)
        classes = np.zeros((2, 2), dtype=int)

        transport.set_sonification_params(config={}, means=means, std=std, damping=damping, classes=classes)

        addresses = [call.args[0] for call in send_message.call_args_list]
        assert addresses.count("/osc") == 4  # one per node in the 2x2 grid
        assert "/sprD" in addresses

    def test_reuses_the_same_node_id_cache_across_calls(self, transport, send_message):
        means = np.ones((2, 2))
        std = np.full((2, 2), 4.0)
        damping = np.full((2, 2), 0.1)
        classes = np.zeros((2, 2), dtype=int)

        transport.set_sonification_params(config={}, means=means, std=std, damping=damping, classes=classes)
        cache_after_first_call = transport._node_id_cache
        transport.set_sonification_params(config={}, means=means, std=std, damping=damping, classes=classes)

        assert transport._node_id_cache is cache_after_first_call
