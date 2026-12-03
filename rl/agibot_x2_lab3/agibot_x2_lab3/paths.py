"""Locate AgiBot's mc-rl folder so the X2 URDF and joint gains have one source of truth."""

from __future__ import annotations

import os
from pathlib import Path

URDF_SUBDIR = Path("x2_urdf") / "X2_URDF-v1.3.0"
URDF_FILE = "x2_ultra_simple_collision.urdf"


def find_mc_rl_root() -> Path:
    """Return the mc-rl folder: $X2_MC_RL_ROOT if set, else the nearest parent holding x2_config and x2_urdf."""
    env_root = os.environ.get("X2_MC_RL_ROOT")
    candidates = [Path(env_root)] if env_root else list(Path(__file__).resolve().parents)
    for candidate in candidates:
        if (candidate / "x2_config" / "joint_gains.py").is_file() and (candidate / URDF_SUBDIR).is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find AgiBot's mc-rl folder (needs x2_config/ and x2_urdf/). "
        "Keep agibot_x2_lab3 inside mc-rl/rl/, or set X2_MC_RL_ROOT to the mc-rl path."
    )


MC_RL_ROOT = find_mc_rl_root()
X2_URDF_PATH = MC_RL_ROOT / URDF_SUBDIR / URDF_FILE
X2_CONFIG_DIR = MC_RL_ROOT / "x2_config"

if not X2_URDF_PATH.is_file():
    raise FileNotFoundError(f"X2 URDF not found: {X2_URDF_PATH}")
