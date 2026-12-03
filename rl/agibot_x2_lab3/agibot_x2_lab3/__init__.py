"""AgiBot X2 velocity task for Isaac Lab 3.0.

Use with Isaac Lab's train/play commands:
    --external_callback agibot_x2_lab3.register
"""

import gymnasium as gym

TASK_ID = "Agibot-X2-29dof-Velocity"


def register() -> None:
    """Register the X2 task with Gym. Safe to call more than once.

    Returns None so Isaac Lab passes every remaining command-line argument on unchanged.
    """
    if TASK_ID in gym.registry:
        return None
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:X2VelocityEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents:X2PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    return None
