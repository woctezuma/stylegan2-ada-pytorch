import sys
from pathlib import Path

# Add the repository root to the Python path so tests can import modules
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))
