"""AgiBot X2 Ultra (29-DoF RL) articulation config, ported from agibot_rl_lab/assets/robots/agibot.py to Isaac Lab 3.0.

Changes from the 2.3.2 original:
- URDF path comes from paths.py (the zip turned the x2_description symlink into a text file).
- replace_cylinders_with_capsules is off: the Isaac Lab 3.0 URDF importer no longer supports it.
- The unused replace_asset helper is gone.
Joint gains, limits, delays and the initial pose are unchanged.
"""

from __future__ import annotations

import importlib.util

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .paths import X2_CONFIG_DIR, X2_URDF_PATH


def _load_gains() -> dict:
    """Load PD gains from AgiBot's x2_config/joint_gains.yaml (shared with sim2sim and deploy)."""
    spec = importlib.util.spec_from_file_location("x2_joint_gains", X2_CONFIG_DIR / "joint_gains.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_gains()


_GAINS = _load_gains()
_KP, _KD = _GAINS["rl_kp"], _GAINS["rl_kd"]

LEG_JOINTS = (
    "left_hip_pitch_joint", "right_hip_pitch_joint",
    "left_hip_roll_joint", "right_hip_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_knee_joint", "right_knee_joint",
)
FOOT_JOINTS = (
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
)
WAIST_JOINTS = ("waist_roll_joint", "waist_pitch_joint")
WAIST_YAW_JOINTS = ("waist_yaw_joint",)
ARM_JOINTS = (
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)


def _kp(joints: tuple[str, ...]) -> dict[str, float]:
    return {j: _KP[j] for j in joints}


def _kd(joints: tuple[str, ...]) -> dict[str, float]:
    return {j: _KD[j] for j in joints}


X2_29DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(X2_URDF_PATH),
        fix_base=False,
        activate_contact_sensors=True,
        replace_cylinders_with_capsules=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.95),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            ".*_elbow_joint": -0.3,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # SIM gains from joint_gains.yaml; retrain if real-robot calibrated gains replace them.
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"],
            effort_limit={
                ".*_hip_yaw_joint": 120.0,
                ".*_hip_roll_joint": 120.0,
                ".*_hip_pitch_joint": 120.0,
                ".*_knee_joint": 120.0,
            },
            velocity_limit_sim=12.0,
            stiffness=_kp(LEG_JOINTS),
            damping=_kd(LEG_JOINTS),
            armature=0.01,
            # Command delay in physics steps (1 step = 5 ms): 5-30 ms, sampled per env reset.
            min_delay=1,
            max_delay=6,
        ),
        "feet": DelayedPDActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit={".*_ankle_pitch_joint": 36.0, ".*_ankle_roll_joint": 24.0},
            velocity_limit_sim=15.0,
            stiffness=_kp(FOOT_JOINTS),
            damping=_kd(FOOT_JOINTS),
            armature=0.01,
            min_delay=1,
            max_delay=6,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            effort_limit_sim=48.0,
            velocity_limit_sim=13.0,
            stiffness=_kp(WAIST_JOINTS),
            damping=_kd(WAIST_JOINTS),
            armature=0.01,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=120.0,
            velocity_limit_sim=12.0,
            stiffness=_kp(WAIST_YAW_JOINTS),
            damping=_kd(WAIST_YAW_JOINTS),
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 36.0,
                ".*_shoulder_roll_joint": 36.0,
                ".*_shoulder_yaw_joint": 24.0,
                ".*_elbow_joint": 24.0,
                ".*_wrist_roll_joint": 4.8,
                ".*_wrist_pitch_joint": 4.8,
                ".*_wrist_yaw_joint": 24.0,
            },
            velocity_limit_sim=15.0,
            stiffness=_kp(ARM_JOINTS),
            damping=_kd(ARM_JOINTS),
            armature=0.01,
        ),
    },
)
