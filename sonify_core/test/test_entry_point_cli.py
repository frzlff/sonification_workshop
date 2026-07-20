"""
Light integration tests for the ioct_sonification.py entry point itself —
argument parsing, batch dispatch, and the "no frames found" early-exit path.
Anything that needs a live SonoBox process or real OCT data is out of scope
here (see the top-level README.md for how to exercise those manually).
"""
import os
import subprocess
import sys

import pytest

import ioct_sonification as entry
from segmentation.inference import ONNX_PATH


class TestDefaults:
    def test_default_simulator_script_exists_and_is_executable(self):
        assert os.path.exists(entry.DEFAULT_SIMULATOR_PATH)
        assert os.access(entry.DEFAULT_SIMULATOR_PATH, os.X_OK)

    def test_onnx_weight_exists_under_repo_root_weights_dir(self):
        # Regression check for the BScanSeg -> weights/BScanSeg/ move: this
        # used to be repo_root/BScanSeg/BScanSeg/data/segmentation.onnx.
        assert str(ONNX_PATH) == str(entry.REPO_ROOT / "weights" / "BScanSeg" / "segmentation.onnx")
        assert ONNX_PATH.exists()

    def test_staging_paths_are_absolute_and_anchored_under_runs(self):
        # Regression check for the "inference/" folder removal: staging paths
        # used to be bare relative strings (cwd-dependent, same bug class as
        # the runs_base_path fix in utils.sim_viz) — now anchored under
        # RUNS_BASE_PATH regardless of invocation cwd.
        assert os.path.isabs(entry.RECORDING_STAGING_PATH)
        assert os.path.isabs(entry.SONOBOX_LOG_STAGING_PATH)
        assert entry.RECORDING_STAGING_PATH.startswith(entry.RUNS_BASE_PATH)
        assert entry.SONOBOX_LOG_STAGING_PATH.startswith(entry.RUNS_BASE_PATH)


class TestHelpText:
    def test_help_runs_without_error(self):
        result = subprocess.run(
            [sys.executable, entry.__file__, "--help"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0
        assert "--headless" in result.stdout
        assert "--cue_type" not in result.stdout  # removed: every mode is always rendered now


class TestRunSonificationEmptyFolder:
    def test_returns_none_for_a_folder_with_no_frames(self, tmp_path, capsys):
        # An empty directory has no frame files, so prepare_offline_initial_data
        # should bail out before ever touching SonoBox or the segmentation model.
        result = entry.run_sonification(str(tmp_path), headless=True)
        assert result is None
        assert "No frames found" in capsys.readouterr().out

    def test_returns_none_for_a_nonexistent_folder(self, tmp_path):
        missing = tmp_path / "does_not_exist"
        with pytest.raises(FileNotFoundError):
            entry.run_sonification(str(missing), headless=True)


class TestRunBatch:
    def test_skips_segmentation_and_sample01_folders(self, tmp_path, monkeypatch):
        (tmp_path / "injection_000").mkdir()
        (tmp_path / "injection_000_segmentation").mkdir()
        (tmp_path / "Sample01_injection").mkdir()
        (tmp_path / "injection_001").mkdir()
        (tmp_path / "not_a_directory.txt").write_text("x")

        called_with = []
        monkeypatch.setattr(entry, "run_sonification", lambda folder, **kwargs: called_with.append(folder))
        monkeypatch.setattr(entry, "sleep", lambda _: None)  # skip the real 5s pause between folders

        entry._run_batch(str(tmp_path), headless=True)

        called_names = sorted(f.split("/")[-1] for f in called_with)
        assert called_names == ["injection_000", "injection_001"]
