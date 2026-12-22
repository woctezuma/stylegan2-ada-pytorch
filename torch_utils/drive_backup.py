"""Utilities for backing up training artifacts to Google Drive or other remote locations."""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, List


def is_colab() -> bool:
    """Check if running in Google Colab."""
    try:
        import google.colab
        return True
    except ImportError:
        return False


def is_drive_mounted(mount_point: str = '/content/drive') -> bool:
    """Check if Google Drive is mounted."""
    return Path(mount_point).exists() and Path(mount_point).is_dir()


def backup_to_drive(
    source_path: str,
    drive_dir: str,
    verbose: bool = True,
) -> bool:
    """Copy a file or directory to Google Drive.

    Args:
        source_path: Path to the file or directory to back up.
        drive_dir: Destination directory on Google Drive.
        verbose: Print backup status messages.

    Returns:
        True if backup succeeded, False otherwise.
    """
    source = Path(source_path)
    dest_dir = Path(drive_dir)

    if not source.exists():
        if verbose:
            print(f'Backup skipped: {source} does not exist')
        return False

    try:
        dest_dir.mkdir(parents=True, exist_ok=True)

        if source.is_file():
            dest_path = dest_dir / source.name
            shutil.copy2(source, dest_path)
        else:
            dest_path = dest_dir / source.name
            if dest_path.exists():
                shutil.rmtree(dest_path)
            shutil.copytree(source, dest_path)

        if verbose:
            print(f'Backed up: {source} -> {dest_path}')
        return True

    except Exception as e:
        if verbose:
            print(f'Backup failed: {e}')
        return False


def backup_run_to_drive(
    run_dir: str,
    drive_base_dir: str,
    patterns: Optional[List[str]] = None,
    verbose: bool = True,
) -> int:
    """Back up important files from a training run to Google Drive.

    Args:
        run_dir: Path to the training run directory.
        drive_base_dir: Base directory on Google Drive for backups.
        patterns: List of glob patterns to match files (default: snapshots and logs).
        verbose: Print backup status messages.

    Returns:
        Number of files successfully backed up.
    """
    if patterns is None:
        patterns = ['network-snapshot-*.pkl', 'fakes*.jpg', 'log.txt', 'stats.jsonl', 'training_options.json']

    run_path = Path(run_dir)
    if not run_path.exists():
        if verbose:
            print(f'Run directory does not exist: {run_dir}')
        return 0

    # Create a subdirectory on Drive matching the run name
    drive_run_dir = Path(drive_base_dir) / run_path.name
    count = 0

    for pattern in patterns:
        for file_path in run_path.glob(pattern):
            if backup_to_drive(str(file_path), str(drive_run_dir), verbose=verbose):
                count += 1

    return count
