"""Script to train RL agent with RSL-RL and upload to Hugging Face."""

import argparse
import sys
import os
from datetime import datetime

from isaaclab.app import AppLauncher

# local imports
import isaac_denso.scripts.rsl_rl.cli_args as cli_args # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes.")
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
# HF Argument
parser.add_argument("--hf_repo_id", type=str, default=None, help="Hugging Face repo ID to upload the model (e.g. 'username/repo-name').")
# WandB Arguments
parser.add_argument("--use_wandb", action="store_true", default=False, help="Enable Weights & Biases logging.")
parser.add_argument("--wandb_project", type=str, default="isaac-denso", help="Weights & Biases project name.")
parser.add_argument("--wandb_entity", type=str, default=None, help="Weights & Biases entity (username or team name).")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import omni
from rsl_rl.runners import DistillationRunner, OnPolicyRunner
from huggingface_hub import HfApi # Added for HF integration

from isaaclab.envs import (
    DirectMARLEnv,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import isaac_denso.tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    
    # Enable wandb if requested
    if args_cli.use_wandb:
        agent_cfg.logger = "wandb"
        agent_cfg.wandb_project = args_cli.wandb_project
        if args_cli.wandb_entity:
            agent_cfg.wandb_entity = args_cli.wandb_entity
    
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    env_cfg.seed = agent_cfg.seed
    
    # Logic for log directories
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    
    # dump params
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # --- HUGGING FACE UPLOAD ---
    if args_cli.hf_repo_id:
        print(f"[INFO] Uploading final model to Hugging Face: {args_cli.hf_repo_id}")
        api = HfApi()
        
        # Create repo if it doesn't exist
        api.create_repo(repo_id=args_cli.hf_repo_id, exist_ok=True)
        
        # Upload only the final model checkpoint
        final_model_path = os.path.join(log_dir, f"model_{agent_cfg.max_iterations - 1}.pt")
        if os.path.exists(final_model_path):
            api.upload_file(
                path_or_fileobj=final_model_path,
                path_in_repo=f"model_{agent_cfg.max_iterations - 1}.pt",
                repo_id=args_cli.hf_repo_id,
                commit_message=f"Final model after {agent_cfg.max_iterations} training iterations."
            )
            print(f"[INFO] Upload complete! View your model at https://huggingface.co/{args_cli.hf_repo_id}")
        else:
            print(f"[WARNING] Final model not found at {final_model_path}. Skipping upload.")

    env.close()
    return 0

if __name__ == "__main__":
    main()
    simulation_app.close()