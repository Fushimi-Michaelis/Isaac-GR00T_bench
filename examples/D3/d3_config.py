"""GR00T N1.7 modalities for the 50 Hz D3 System 1 benchmark."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


FPS = 50
HORIZON = 50

# Order defines the packed tensor seen by the action head.
groups = ["base_pose_world", "left_palm_in_base", "right_palm_in_base", "left_hand", "right_hand"]
palm_keys = {"left_palm_in_base", "right_palm_in_base"}

d3_config = {
    "video": ModalityConfig(
        delta_indices=[0], modality_keys=["cam_head", "cam_left_wrist", "cam_right_wrist"]
    ),
    "state": ModalityConfig(delta_indices=[0], modality_keys=groups),
    "action": ModalityConfig(
        delta_indices=list(range(HORIZON)),
        modality_keys=groups,
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.EEF if key in palm_keys else ActionType.NON_EEF,
                format=ActionFormat.XYZ_ROTVEC if key in palm_keys else ActionFormat.DEFAULT,
            )
            for key in groups
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(d3_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
