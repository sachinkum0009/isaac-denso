# import mdp
import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab.utils import configclass
from isaac_denso.robots import DENSO_COBOTTA_CFG  # noqa: F401
from isaac_denso.tasks.reach.reach_env_cfg import ReachEnvCfg

##
# Scene definition
##


@configclass
class CobottaReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to franka
        self.scene.robot = DENSO_COBOTTA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # override rewards
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = ["J6"]
        self.rewards.end_effector_reached_goal.params["asset_cfg"].body_names = ["J6"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["J6"]

        # TODO: reorient command target

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
            scale=0.5,
            use_default_offset=True,
        )
        # override command generator body
        # end-effector is along z-direction
        self.commands.ee_pose.body_name = ["J6"]
        # self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)


@configclass
class CobottaReachEnvCfg_PLAY(CobottaReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
