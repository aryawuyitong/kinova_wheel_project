import numpy as np
import sapien.core as sapien

from mani_skill.agents.base_agent import Keyframe
from mani_skill.agents.registration import register_agent
from mani_skill.utils import sapien_utils

from .kinova_gen3_robotiq_2f85 import (
    ASSET_ROOT,
    GEN3_HOME,
    GEN3_RETRACT,
    KinovaGen3Robotiq2F85,
)


@register_agent()
class KinovaGen3Wheel(KinovaGen3Robotiq2F85):
    uid = "kinova_wheel_gen3_fixed"
    urdf_path = f"{ASSET_ROOT}/robots/kinova_gen3_robotiq_2f85/kinova_gen3_wheel.urdf"
    urdf_config = None
    load_multiple_collisions = True
    keyframes = {
        "rest": Keyframe(qpos=np.array(GEN3_HOME), pose=sapien.Pose([0, 0, 0])),
        "retract": Keyframe(qpos=np.array(GEN3_RETRACT), pose=sapien.Pose([0, 0, 0])),
        "zeros": Keyframe(qpos=np.zeros(7), pose=sapien.Pose([0, 0, 0])),
    }

    @property
    def _controller_configs(self):
        configs = super()._controller_configs
        return {mode: {"arm": parts["arm"]} for mode, parts in configs.items()}

    def _after_loading_articulation(self):
        pass

    def _after_init(self):
        self.tcp = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.ee_link_name
        )