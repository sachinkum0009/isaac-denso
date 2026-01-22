from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

TEMPLATE_ASSETS_DATA_DIR = Path(__file__).resolve().parent

DENSO_COBOTTA_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=True,
        replace_cylinders_with_capsules=True,
        asset_path=f"{TEMPLATE_ASSETS_DATA_DIR}/urdf/cobotta.urdf",
        activate_contact_sensors=False,  # set as false while waiting for capsule implementation
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "joint_1": 0.0,
            "joint_2": 0.0,
            "joint_3": 0.4,
            "joint_4": 0.0,
            "joint_5": 0.0,
            "joint_6": 0.0,
        },
        # Set initial joint velocities to zero
        joint_vel={".*": 0.0},
    ),
    actuators={
        # Joint 1       moves: ALL masses                   (~0.8kg total)
        # Joint 2       moves: Everything except base       (~0.65kg)
        # Joint 3       moves: Lower arm, wrist, gripper    (~0.38kg)
        # Joint 4       moves: Wrist and gripper            (~0.24kg)
        # Joint 5       moves: Gripper assembly             (~0.14kg)
        # Joint 6       moves: Only moving jaw              (~0.034kg)
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["joint.*"],
            effort_limit_sim=1.9,
            velocity_limit_sim=1.5,
            stiffness={
                "joint_1": 200.0,  # Highest - moves all mass
                "joint_2": 170.0,  # Slightly less than rotation
                "joint_3": 120.0,  # Reduced based on less mass
                "joint_4": 80.0,  # Reduced for less mass
                "joint_5": 50.0,  # Low mass to move
                "joint_6": 40.0,  # Low mass to move
            },
            damping={
                "joint_1": 80.0,
                "joint_2": 65.0,
                "joint_3": 45.0,
                "joint_4": 30.0,
                "joint_5": 20.0,
                "joint_6": 10.0,
            },
        ),
    },
    soft_joint_pos_limit_factor=0.9,
)
