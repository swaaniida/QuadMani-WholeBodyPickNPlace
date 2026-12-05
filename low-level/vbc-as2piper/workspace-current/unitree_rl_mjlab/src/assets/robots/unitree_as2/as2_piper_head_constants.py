"""AS2 with a rigid PiPER+UMI head payload and Orin64 back box."""

from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.entity import EntityCfg
from mjlab.utils.os import update_assets

from .as2_constants import As2_ARTICULATION, FULL_COLLISION, INIT_STATE

PIPER_HEAD_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_as2" / "xmls" / "as2_piper_head.xml"
)


def get_piper_head_spec() -> mujoco.MjSpec:
  """Load official AS2 geometry with the generated fixed arm inertia."""
  spec = mujoco.MjSpec.from_file(str(PIPER_HEAD_XML))
  assets: dict[str, bytes] = {}
  update_assets(
    assets,
    PIPER_HEAD_XML.parent / "assets",
    spec.meshdir,
  )
  spec.assets = assets
  return spec


def get_as2_piper_head_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_piper_head_spec,
    articulation=As2_ARTICULATION,
  )
