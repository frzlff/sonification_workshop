"""
Tests for utils.sim_viz.create_run_folder_and_save_data's run-folder location.

Regression test for a real bug: the run folder used to always be computed as
a "runs" sibling of the `folder` argument (i.e. cwd-dependent, since
`folder` is a relative path like "inference") — running the entry point from
different directories scattered output across sonify_core/runs/, top-level
runs/, etc. `runs_base_path` lets the caller pin it to one place (the
entry point now passes the repo root's runs/ regardless of invocation cwd).
"""
import os
import time

from utils.sim_viz import SonificationConfig, create_run_folder_and_save_data


def _make_run_folder(tmp_path, **kwargs):
    return create_run_folder_and_save_data(
        folder="inference",
        sonification_start_time=time.time(),
        class_changes_log=[],
        sound_model_config=None,
        config=SonificationConfig(script_type="test_sequence"),
        sample_name="test_sequence",
        **kwargs,
    )


class TestRunsBasePath:
    def test_explicit_runs_base_path_is_honored(self, tmp_path):
        runs_base = tmp_path / "custom_runs_location"
        run_folder_path = _make_run_folder(tmp_path, runs_base_path=str(runs_base))
        assert os.path.dirname(run_folder_path) == str(runs_base)
        assert os.path.isdir(run_folder_path)

    def test_runs_base_path_is_independent_of_cwd(self, tmp_path, monkeypatch):
        runs_base = tmp_path / "runs"
        # Regression check: previously the run folder location was derived from
        # os.path.dirname("inference") == "" -> resolved against whatever the
        # current working directory happened to be. Changing cwd here must not
        # change where the run folder ends up once runs_base_path is given.
        other_cwd = tmp_path / "somewhere_else"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)

        run_folder_path = _make_run_folder(tmp_path, runs_base_path=str(runs_base))
        assert os.path.dirname(run_folder_path) == str(runs_base)

    def test_omitting_runs_base_path_falls_back_to_folder_sibling(self, tmp_path, monkeypatch):
        # Backward-compatible default behavior for any other caller of this
        # function that doesn't pass runs_base_path: relative to folder's own
        # dirname, i.e. cwd-dependent when folder itself is a relative path
        # (as ioct_sonification.py's "inference" is) — that dependency is
        # exactly what runs_base_path exists to override.
        monkeypatch.chdir(tmp_path)
        run_folder_path = _make_run_folder(tmp_path)
        assert os.path.abspath(os.path.dirname(run_folder_path)) == str(tmp_path / "runs")

    def test_run_folder_name_includes_script_type_and_sample(self, tmp_path):
        run_folder_path = _make_run_folder(tmp_path, runs_base_path=str(tmp_path / "runs"))
        name = os.path.basename(run_folder_path)
        assert "test_sequence" in name
        assert name.startswith("physics_based_")
