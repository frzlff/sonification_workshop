"""
Regression test for OSC_Transmitt_Process.oscTransmittProc_RecordStart: it
used to hardcode "./inference/recording.wav" (a path relative to whatever
directory SonoBox happened to be launched from) instead of forwarding the
caller's absolute recording path — see ioct_sonification.RECORDING_STAGING_PATH.
"""
from unittest.mock import patch

from osc_communication.transmitter import OSC_Transmitt_Process


class TestRecordStart:
    def test_forwards_the_given_recording_path(self):
        transmitter = OSC_Transmitt_Process("127.0.0.1", 0)
        with patch.object(transmitter.client, "send_message") as send_message:
            transmitter.oscTransmittProc_RecordStart("/abs/runs/_staging/recording.wav")
        send_message.assert_called_once_with("/record/start", ["/abs/runs/_staging/recording.wav"])
