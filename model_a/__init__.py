"""Standalone CARLA RGB-to-control PPO experiment."""

from pathlib import Path
import sys

WORKSPACE = Path(__file__).resolve().parent.parent
studio_root = WORKSPACE if (WORKSPACE / "studio.py").is_file() else WORKSPACE / "RL_project"
if str(studio_root) not in sys.path:
    sys.path.append(str(studio_root))
