"""Tests for utils.processing_utils — SonoBox subprocess lifecycle helpers."""
import subprocess
import sys
import time

import pytest

from utils.processing_utils import (
    repair_wav_header,
    wait_for_process_group_exit,
    wait_for_recording_finalized,
)


class TestRepairWavHeader:
    def test_leaves_well_formed_wav_untouched(self, tmp_path):
        path = tmp_path / "clean.wav"
        content = b"RIFF" + b"\x24\x00\x00\x00" + b"WAVEfmt " + b"\x00" * 20
        path.write_bytes(content)
        repair_wav_header(str(path))
        assert path.read_bytes() == content

    def test_strips_leading_garbage_before_riff_header(self, tmp_path):
        path = tmp_path / "corrupt.wav"
        garbage = b"\x01\x02\x03\x04\x05\x06\x07\x08"
        real_header = b"RIFF" + b"\x24\x00\x00\x00" + b"WAVEfmt " + b"\x00" * 20
        path.write_bytes(garbage + real_header)
        repair_wav_header(str(path))
        assert path.read_bytes() == real_header

    def test_no_riff_anywhere_leaves_file_untouched(self, tmp_path):
        path = tmp_path / "not_a_wav.bin"
        content = b"\x00\x01\x02\x03" * 10
        path.write_bytes(content)
        repair_wav_header(str(path))
        assert path.read_bytes() == content

    def test_missing_file_does_not_raise(self, tmp_path):
        # Should log and return, not crash a run over a missing recording.
        repair_wav_header(str(tmp_path / "does_not_exist.wav"))


class TestWaitForRecordingFinalized:
    def test_returns_once_size_is_stable(self, tmp_path):
        path = tmp_path / "recording.wav"
        path.write_bytes(b"\x00" * 100)  # already stable — never grows again
        start = time.time()
        wait_for_recording_finalized(
            str(path), poll_interval=0.01, stable_reads_required=2, max_polls=50, grace_period=0.0,
        )
        # 2 stable reads at 0.01s apart should resolve in well under a second.
        assert time.time() - start < 2.0

    def test_missing_file_does_not_raise_and_returns(self, tmp_path):
        wait_for_recording_finalized(
            str(tmp_path / "never_created.wav"), poll_interval=0.01, stable_reads_required=2, max_polls=3, grace_period=0.0,
        )


class TestWaitForProcessGroupExit:
    def test_returns_promptly_once_process_exits(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()  # ensure it's already exited
        start = time.time()
        wait_for_process_group_exit(proc, timeout=5.0, poll_interval=0.05)
        assert time.time() - start < 5.0

    def test_waits_for_a_slow_process_to_exit(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
        start = time.time()
        wait_for_process_group_exit(proc, timeout=5.0, poll_interval=0.05)
        elapsed = time.time() - start
        assert elapsed >= 0.25  # actually waited, didn't return immediately
        proc.wait()
