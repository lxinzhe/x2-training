# agibot_x2_lab3: AgiBot X2 training on Isaac Lab 3.0

AgiBot's X2 walking task (`Agibot-X2-29dof-Velocity`), ported from Isaac Lab 2.3.2 to 3.0 so it runs on the GB300.
Rewards, observations, gains and the robot model are AgiBot's. The URDF and `x2_config/joint_gains.yaml` are read from the surrounding `mc-rl` folder, so keep this package at `mc-rl/rl/agibot_x2_lab3`.

## 1. Install (once)

```bash
cd ~/robot/IsaacLab
./isaaclab.sh -p -m pip install -e ~/robot/x2-training/rl/agibot_x2_lab3
```

## 2. Short test (about 10 minutes)

```bash
cd ~/robot/IsaacLab
export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"
./isaaclab.sh train --rl_library rsl_rl --task Agibot-X2-29dof-Velocity physics=isaacsim_physx --viz none \
  --external_callback agibot_x2_lab3.register --num_envs 512 --max_iterations 50
```

Pass: 50 `Learning iteration` blocks, no errors, `Mean episode length` rising.

## 3. Full training (many hours, inside tmux)

```bash
./isaaclab.sh train --rl_library rsl_rl --task Agibot-X2-29dof-Velocity physics=isaacsim_physx --viz none \
  --external_callback agibot_x2_lab3.register
```

Logs and checkpoints: `~/robot/IsaacLab/logs/rsl_rl/x2_velocity/`.

## Known differences from the 2.3.2 original

- Collision cylinders in the URDF stay cylinders: Isaac Lab 3.0's URDF importer dropped `replace_cylinders_with_capsules`.
- Isaac Lab 3.0 nests robot links (`Robot/Geometry/pelvis/.../torso_link`). The contact sensor still finds all of them (3.0 searches the whole subtree); the unused height scanner was removed.
- Observations and actions use the joint order in `x2_config/shared/policy_defs.py` (3.0 lists the head joints in a different place), so policies stay compatible with sim2sim and deploy.
- Test every exported `policy.onnx` in MuJoCo (`~/x2/run_sim.sh --onnx ...`) before the real robot.
