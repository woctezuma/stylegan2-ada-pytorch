import glob
import os
import re

from pathlib import Path
from typing import Optional, Union


def get_parent_dir(run_dir: Union[str, Path]) -> Path:
    """Get the parent directory of a run directory.

    Args:
        run_dir: Path to the run directory (e.g., 'out/00000-run').

    Returns:
        Path to the parent/output directory.
    """
    out_dir = Path(run_dir).parent
    return out_dir


def locate_latest_pkl(out_dir: Union[str, Path]) -> Optional[str]:
    """Locate the latest network snapshot pickle across all run directories.

    Args:
        out_dir: Output directory containing run subdirectories.

    Returns:
        Path to the latest .pkl file, or None if no pickles found.
    """
    all_pickle_names = sorted(glob.glob(os.path.join(str(out_dir), '0*', 'network-*.pkl')))

    try:
        latest_pickle_name = all_pickle_names[-1]
    except IndexError:
        latest_pickle_name = None

    return latest_pickle_name


def parse_kimg_from_network_name(network_pickle_name: Optional[str]) -> float:
    """Extract the kimg value from a network snapshot filename.

    Args:
        network_pickle_name: Path to a network snapshot .pkl file.

    Returns:
        The kimg value as a float, or 0.0 if not parseable.
    """
    if network_pickle_name is not None:
        RE_KIMG = re.compile(r'network-snapshot-(\d+)\.pkl')
        try:
            kimg = int(RE_KIMG.match(os.path.basename(network_pickle_name)).group(1))
        except AttributeError:
            kimg = 0.0
    else:
        kimg = 0.0

    return float(kimg)


def parse_augment_p_from_log(network_pickle_name: Optional[str]) -> float:
    """Extract the latest augmentation probability from the training log.

    Args:
        network_pickle_name: Path to a network snapshot .pkl file.

    Returns:
        The latest augment_p value as a float, or 0.0 if not found.
    """
    if network_pickle_name is not None:
        network_folder_name = os.path.dirname(network_pickle_name)
        log_file_name = os.path.join(network_folder_name, "log.txt")

        try:
            with open(log_file_name, "r") as f:
                lines = [
                    line.strip().split() for line in f.readlines() if line.startswith("tick")
                ]
        except FileNotFoundError:
            lines = []

        values = [
            tokens[-1]
            for tokens in lines
            if len(tokens) > 1 and tokens[-2] == "augment"
        ]

        if len(values) > 0:
            augment_p = float(values[-1])
        else:
            augment_p = 0.0
    else:
        augment_p = 0.0

    return float(augment_p)
