"""Unitree H1 constants."""

from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

H1_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_h1" / "xmls" / "h1.xml"
)
assert H1_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, H1_XML.parent / "update_assets", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(H1_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config.
##

H1_ACTUATOR_GO2HV_1_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*ankle.*",
  ),
  stiffness=40.0,
  damping=2.0,
  effort_limit=40.0,
  # velocity_limit=9,
  armature=0.01,
)
H1_ACTUATOR_GO2HV_1_SHOULDER = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_pitch_.*",
    ".*_shoulder_roll_.*",
  ),
  stiffness=100.0,
  damping=2.0,
  effort_limit=40.0,
  # velocity_limit=9,
  armature=0.01,
)
H1_ACTUATOR_GO2HV_2 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_yaw_.*",
    ".*_elbow_.*",
  ),
  stiffness=50.0,
  damping=2.0,
  effort_limit=18.0,
  # velocity_limit=20,
  armature=0.01,
)
H1_ACTUATOR_M107_24_1 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_knee_.*",
  ),
  stiffness=200.7,
  damping=4.0,
  effort_limit=300.0,
  # velocity_limit=14.0,
  armature=0.01,
)
H1_ACTUATOR_M107_24_2_HIP = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_.*",
  ),
  stiffness=150.0,
  damping=2.0,
  effort_limit=200.0,
  # velocity_limit=23.0,
  armature=0.01,
)
H1_ACTUATOR_M107_24_2_TORSO = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "torso_joint",
  ),
  stiffness=300.0,
  damping=6.0,
  effort_limit=200.0,
  # velocity_limit=23.0,
  armature=0.01,
)



##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 1.1),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.20,
    ".*_elbow_joint": 0.32,
  },
  joint_vel={".*": 0.0},
)


##
# Collision config.
##

# This enables all collisions, including self collisions.
# Self-collisions are given condim=1 while foot collisions
# are given condim=3.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

# This disables all collisions except the feet.
# Feet get condim=3, all other geoms are disabled.
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot[1-7]_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

H1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    H1_ACTUATOR_M107_24_2_HIP,
    H1_ACTUATOR_M107_24_2_TORSO,
    H1_ACTUATOR_M107_24_1,
    H1_ACTUATOR_GO2HV_1_ANKLE,
    H1_ACTUATOR_GO2HV_1_SHOULDER,
    H1_ACTUATOR_GO2HV_2,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h1_robot_cfg() -> EntityCfg:
  """Get a fresh H1 robot configuration instance.

  Returns a new EntityCfg instance each time to avoid mutation issues when
  the config is shared across multiple places.
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H1_ARTICULATION,
  )


H1_ACTION_SCALE: dict[str, float] = {}
for a in H1_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.target_names_expr
  assert e is not None
  for n in names:
    H1_ACTION_SCALE[n] = 0.25 * e / s


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_h1_robot_cfg())

  viewer.launch(robot.spec.compile())
