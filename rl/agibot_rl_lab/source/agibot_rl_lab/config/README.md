# AgiBot RL Lab

AgiBot X2 (lx2501 / T2.5, 29-DoF) RL locomotion, built as an IsaacLab extension on top of
Unitree's `unitree_rl_lab`.

- **Unitree part** `unitree_rl_lab`: used as a submodule (pinned version, read-only) and not modified. X2 only
  reuses its `tasks.locomotion.mdp` (reward/event/observation/curriculum functions).
- **AgiBot part** `agibot_rl_lab` (this package): the X2 articulation (`assets/robots/agibot.py`),
  assets (`x2_description/`), velocity task (`tasks/locomotion/robots/x2/`), and PPO config
  (`tasks/locomotion/agents/rsl_rl_ppo_cfg.py`, new rsl_rl 5.0 API).

Registered task id: `Agibot-X2-29dof-Velocity`.
