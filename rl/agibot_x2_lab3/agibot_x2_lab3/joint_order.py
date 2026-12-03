"""Joint orders the trained policy must use, read from AgiBot's x2_config/shared/policy_defs.py.

sim2sim_x2.py and deploy_x2.py read the same file, so the policy trained here sees joints in
the order they expect. Isaac Lab 3.0 lists the head joints two places later than 2.3.2 did,
so the observation terms must select joints by this list instead of relying on the
articulation's own order.
"""

import ast

from .paths import X2_CONFIG_DIR

POLICY_DEFS_PATH = X2_CONFIG_DIR / "shared" / "policy_defs.py"
NUM_OBS_JOINTS = 31
NUM_ACTION_JOINTS = 29


def _read_list(name: str) -> tuple[str, ...]:
    """Return the string list assigned to `name` in policy_defs.py, without executing the file."""
    tree = ast.parse(POLICY_DEFS_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise RuntimeError(f"{name} not found in {POLICY_DEFS_PATH}")


OBS_JOINT_ORDER = _read_list("ISAACLAB_JOINT_ORDER")
ACTION_JOINT_ORDER = _read_list("ACTION_JOINT_ORDER")

if len(OBS_JOINT_ORDER) != NUM_OBS_JOINTS or len(ACTION_JOINT_ORDER) != NUM_ACTION_JOINTS:
    raise RuntimeError(
        f"Expected {NUM_OBS_JOINTS} observation and {NUM_ACTION_JOINTS} action joints in {POLICY_DEFS_PATH}, "
        f"found {len(OBS_JOINT_ORDER)} and {len(ACTION_JOINT_ORDER)}."
    )
