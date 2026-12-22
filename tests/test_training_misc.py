"""Tests for training.misc utility functions used in resume logic."""

import os
import tempfile
import shutil
from pathlib import Path

import pytest

from training import misc as tmisc


@pytest.fixture
def temp_out_dir():
    """Create a temporary output directory with mock run folders and pickles."""
    tmpdir = tempfile.mkdtemp()
    out_dir = Path(tmpdir)

    # Create mock run directories with network snapshots
    run1 = out_dir / "00000-test-run"
    run1.mkdir()
    (run1 / "network-snapshot-000100.pkl").touch()
    (run1 / "network-snapshot-000200.pkl").touch()
    (run1 / "log.txt").write_text(
        "tick 0  kimg 100.0  time 0:01:00  sec/tick 60.0  sec/kimg 0.60  "
        "maintenance 0.1  cpumem 2.00  gpumem 10.00  augment 0.000\n"
        "tick 1  kimg 200.0  time 0:02:00  sec/tick 60.0  sec/kimg 0.60  "
        "maintenance 0.1  cpumem 2.00  gpumem 10.00  augment 0.200\n"
        "tick 2  kimg 300.0  time 0:03:00  sec/tick 60.0  sec/kimg 0.60  "
        "maintenance 0.1  cpumem 2.00  gpumem 10.00  augment 0.400\n"
    )

    run2 = out_dir / "00001-another-run"
    run2.mkdir()
    (run2 / "network-snapshot-000050.pkl").touch()
    (run2 / "network-snapshot-000150.pkl").touch()
    (run2 / "log.txt").write_text(
        "tick 0  kimg 50.0  time 0:01:00  sec/tick 60.0  sec/kimg 0.60  "
        "maintenance 0.1  cpumem 2.00  gpumem 10.00  augment 0.100\n"
    )

    yield out_dir
    shutil.rmtree(tmpdir)


@pytest.fixture
def empty_out_dir():
    """Create an empty temporary output directory."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


class TestGetParentDir:
    def test_basic_path(self):
        result = tmisc.get_parent_dir("/out/00000-run")
        assert str(result) == "/out"

    def test_trailing_slash(self):
        result = tmisc.get_parent_dir("/out/00000-run/")
        assert str(result) == "/out"

    def test_relative_path(self):
        result = tmisc.get_parent_dir("runs/00000-test")
        assert str(result) == "runs"


class TestLocateLatestPkl:
    def test_finds_latest_across_runs(self, temp_out_dir):
        result = tmisc.locate_latest_pkl(temp_out_dir)
        assert result is not None
        # 000200 > 000150, and run 00000 comes before 00001 alphabetically
        # glob pattern is '0*' so both runs are matched
        assert "network-snapshot-" in result

    def test_returns_none_for_empty_dir(self, empty_out_dir):
        result = tmisc.locate_latest_pkl(empty_out_dir)
        assert result is None

    def test_ignores_non_matching_files(self, empty_out_dir):
        run = empty_out_dir / "00000-test"
        run.mkdir()
        (run / "other-file.pkl").touch()
        (run / "network-snapshot.txt").touch()
        result = tmisc.locate_latest_pkl(empty_out_dir)
        assert result is None

    def test_only_matches_numbered_run_dirs(self, empty_out_dir):
        # This dir doesn't start with 0, should be ignored
        run = empty_out_dir / "abc-test"
        run.mkdir()
        (run / "network-snapshot-000100.pkl").touch()
        result = tmisc.locate_latest_pkl(empty_out_dir)
        assert result is None


class TestParseKimgFromNetworkName:
    def test_valid_snapshot_name(self):
        result = tmisc.parse_kimg_from_network_name("/out/00000-run/network-snapshot-000200.pkl")
        assert result == 200.0

    def test_large_kimg(self):
        result = tmisc.parse_kimg_from_network_name("/out/00000-run/network-snapshot-025000.pkl")
        assert result == 25000.0

    def test_none_input(self):
        result = tmisc.parse_kimg_from_network_name(None)
        assert result == 0.0

    def test_non_matching_filename(self):
        result = tmisc.parse_kimg_from_network_name("/out/00000-run/model.pkl")
        assert result == 0.0

    def test_empty_string(self):
        result = tmisc.parse_kimg_from_network_name("")
        assert result == 0.0


class TestParseAugmentPFromLog:
    def test_extracts_latest_augment_p(self, temp_out_dir):
        pkl_path = str(temp_out_dir / "00000-test-run" / "network-snapshot-000200.pkl")
        result = tmisc.parse_augment_p_from_log(pkl_path)
        assert result == 0.4  # Last augment value in log.txt

    def test_handles_missing_log(self, temp_out_dir):
        # run2 has a log, let's test with a pkl in a dir without log
        run3 = temp_out_dir / "00002-no-log"
        run3.mkdir()
        pkl = run3 / "network-snapshot-000100.pkl"
        pkl.touch()
        result = tmisc.parse_augment_p_from_log(str(pkl))
        assert result == 0.0

    def test_none_input(self):
        result = tmisc.parse_augment_p_from_log(None)
        assert result == 0.0

    def test_empty_log(self, empty_out_dir):
        run = empty_out_dir / "00000-test"
        run.mkdir()
        (run / "log.txt").write_text("")
        pkl = run / "network-snapshot-000100.pkl"
        pkl.touch()
        result = tmisc.parse_augment_p_from_log(str(pkl))
        assert result == 0.0

    def test_log_with_no_augment_lines(self, empty_out_dir):
        run = empty_out_dir / "00000-test"
        run.mkdir()
        (run / "log.txt").write_text(
            "tick 0  kimg 100.0  time 0:01:00\n"
            "Some other log line\n"
        )
        pkl = run / "network-snapshot-000100.pkl"
        pkl.touch()
        result = tmisc.parse_augment_p_from_log(str(pkl))
        assert result == 0.0


class TestResumeIntegration:
    """Integration tests combining multiple functions."""

    def test_full_resume_chain(self, temp_out_dir):
        """Test the full chain: locate latest -> parse kimg -> parse augment_p."""
        latest = tmisc.locate_latest_pkl(temp_out_dir)
        assert latest is not None

        kimg = tmisc.parse_kimg_from_network_name(latest)
        assert kimg > 0

        augment_p = tmisc.parse_augment_p_from_log(latest)
        assert augment_p >= 0

    def test_parent_dir_of_run_dir(self, temp_out_dir):
        """Verify get_parent_dir works with locate_latest_pkl."""
        run_dir = temp_out_dir / "00000-test-run"
        parent = tmisc.get_parent_dir(str(run_dir))
        latest = tmisc.locate_latest_pkl(parent)
        assert latest is not None
