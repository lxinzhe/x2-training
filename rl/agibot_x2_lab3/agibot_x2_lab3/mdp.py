"""MDP terms for the X2 velocity task on Isaac Lab 3.0.

The 2.3.2 code reused Unitree's unitree_rl_lab mdp. Only the five Unitree terms X2 uses are copied here,
rewritten for Isaac Lab 3.0, where asset and sensor data are read through `.torch`.
Every other name (mdp.is_alive, mdp.feet_slide, ...) resolves to Isaac Lab's own terms via __getattr__.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab_tasks.core.velocity.mdp as _velocity_mdp
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def __getattr__(name: str):
    """Fall back to Isaac Lab's velocity mdp, which itself falls back to isaaclab.envs.mdp."""
    return getattr(_velocity_mdp, name)


# --- Commands -------------------------------------------------------------------------------------


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """Velocity command whose ranges grow toward limit_ranges as tracking improves (see lin_vel_cmd_levels)."""

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


# --- Curriculum -----------------------------------------------------------------------------------

CMD_RANGE_STEP = 0.1
CMD_LEVEL_UP_RATIO = 0.8


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    """Widen the linear-velocity command range once tracking reward exceeds 80% of its weight."""
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    episode_sums = env.reward_manager._episode_sums[reward_term_name][env_ids]
    reward = torch.mean(episode_sums) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0 and reward > reward_term.weight * CMD_LEVEL_UP_RATIO:
        delta = torch.tensor([-CMD_RANGE_STEP, CMD_RANGE_STEP], device=env.device)
        ranges.lin_vel_x = torch.clamp(
            torch.tensor(ranges.lin_vel_x, device=env.device) + delta, *limit_ranges.lin_vel_x
        ).tolist()
        ranges.lin_vel_y = torch.clamp(
            torch.tensor(ranges.lin_vel_y, device=env.device) + delta, *limit_ranges.lin_vel_y
        ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


# --- Rewards --------------------------------------------------------------------------------------


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint power |velocity| x |torque|."""
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Reward feet whose contact state matches a periodic stance/swing schedule."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    leg_phase = torch.cat([(global_phase + o) % 1.0 for o in offset], dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward swinging feet for reaching target_height above the ground."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids]
    foot_z_target_error = torch.square(body_pos[:, :, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(body_vel[:, :, :2], dim=2))
    return torch.exp(-torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1) / std)


# --- Observations ---------------------------------------------------------------------------------


def projected_gravity_with_bias(
    env: ManagerBasedRLEnv,
    bias_range: tuple[float, float] = (-0.12, 0.12),
) -> torch.Tensor:
    """Projected gravity plus a per-episode IMU pitch bias (covers real-robot IMU zero-point offset)."""
    grav = _velocity_mdp.projected_gravity(env)

    if not hasattr(env, "_imu_pitch_bias"):
        env._imu_pitch_bias = torch.zeros(env.num_envs, device=env.device)

    reset_mask = env.episode_length_buf <= 1
    if reset_mask.any():
        new_bias = torch.empty(env.num_envs, device=env.device).uniform_(*bias_range)
        env._imu_pitch_bias = torch.where(reset_mask, new_bias, env._imu_pitch_bias)

    biased = grav.clone()
    biased[:, 0] = biased[:, 0] + env._imu_pitch_bias
    return biased
