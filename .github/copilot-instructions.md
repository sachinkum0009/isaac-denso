# GitHub Copilot Instructions for isaac-denso

## Project Overview
This is a reinforcement learning project for training a Denso Cobotta robot arm using NVIDIA Isaac Lab (version 2.3.0) and RSL-RL (Robotic Systems Lab Reinforcement Learning). The project implements a reach task where the robot learns to move its end-effector to target positions.

## Core Technologies & Frameworks
- **Isaac Lab 2.3.0**: NVIDIA's robot simulation and learning framework
- **RSL-RL**: On-policy reinforcement learning library (PPO algorithm)
- **PyTorch 2.7.0**: Deep learning framework for neural networks
- **Python 3.11**: Strict version requirement
- **UV**: Package and project manager (instead of pip/poetry)
- **Hugging Face Hub**: Model storage and sharing
- **Gymnasium**: OpenAI Gym-compatible environment interface

## Project Structure & Conventions

### Directory Organization
```
src/isaac_denso/
├── robots/              # Robot configurations (URDF, meshes, ArticulationCfg)
│   └── cobotta/        # Denso Cobotta robot definition
├── tasks/              # RL task definitions (environments, rewards, observations)
│   └── reach/          # Reach task implementation
│       ├── agents/     # PPO algorithm configurations
│       └── mdp/        # MDP components (rewards, observations, terminations)
└── scripts/            # Executable scripts (train, play, agents)
    └── rsl_rl/         # RSL-RL specific training scripts
```

### Key Design Patterns

#### 1. Configuration System
- Use `@configclass` decorator for all configuration classes
- Inherit from Isaac Lab base configs: `ManagerBasedRLEnvCfg`, `ArticulationCfg`, etc.
- Use `MISSING` for required fields that must be overridden
- Configuration files end with `_cfg.py`
- Separate play configurations with `_PLAY` suffix (fewer envs, no randomization)

#### 2. Robot Configuration
- Robot configs use `ArticulationCfg` from Isaac Lab
- Define actuators with `ImplicitActuatorCfg` for physics-based control
- Set stiffness/damping values proportionally to joint mass loads
- Use `joint_names_expr` for pattern matching joints
- Always specify `init_state` with joint positions and velocities

#### 3. Task/Environment Structure
- Scene configs inherit from `InteractiveSceneCfg`
- MDP components organized in separate config classes:
  - `CommandsCfg`: Target/goal generation
  - `ActionsCfg`: Action space definitions
  - `ObservationsCfg`: Observation space with PolicyCfg group
  - `RewardsCfg`: Reward terms with weights
  - `TerminationsCfg`: Episode termination conditions
  - `EventsCfg`: Randomization and reset events

#### 4. MDP Components (mdp/ directory)
- Reward functions: Accept `env: ManagerBasedRLEnv` as first parameter
- Use `SceneEntityCfg` for referencing scene entities
- Return `torch.Tensor` with shape `(num_envs,)`
- Use `torch.where` for conditional rewards
- Prefer tanh-kernel for distance-based rewards: `1 - torch.tanh(distance / std)`

#### 5. Action Specifications
- Use `ActionTermCfg` types from `isaaclab.managers`
- Common actions: `JointPositionActionCfg`, `JointVelocityActionCfg`
- Specify `asset_name`, `joint_names`, `scale`, and `use_default_offset`

#### 6. Scripts & Entry Points
- Define script entry points in `pyproject.toml` under `[project.scripts]`
- Scripts follow pattern: parse args → launch AppLauncher → import gym/torch → create env → run
- Always launch `AppLauncher` before importing Isaac Lab modules
- Use `@hydra_task_config` decorator for train/play scripts

### Code Style Guidelines

#### Imports
- Isaac Lab imports use absolute paths: `import isaaclab.sim as sim_utils`
- Keep local task imports: `import isaac_denso.tasks`
- Use `# noqa: F401` for necessary imports that appear unused
- Import order: standard lib → third party → isaac lab → local

#### Naming Conventions
- Configuration classes: `{Name}Cfg` (e.g., `CobottaReachEnvCfg`)
- Environment tasks: `Isaac-{Company}-{Robot}-{Task}-v0` (e.g., `Isaac-Denso-Cobotta-Reach-v0`)
- Play tasks: Add `-Play` suffix (e.g., `Isaac-Denso-Cobotta-Reach-Play-v0`)
- Joint names: `joint_1`, `joint_2`, etc. (lowercase, underscore)
- Body/link names: `J1`, `J6`, etc. (uppercase)

#### Type Hints
- Use modern type hints with `from __future__ import annotations`
- Use `TYPE_CHECKING` for forward references to avoid circular imports
- Environment type: `ManagerBasedRLEnv` or `DirectRLEnv`
- Scene entities: `ArticulationCfg`, `AssetBaseCfg`, `FrameTransformer`, etc.

#### Docstrings
- Use triple-quoted strings for module docstrings
- Function docstrings: Brief description in imperative mood
- Example: `"""Reward the agent for lifting the object above the minimal height."""`

### Isaac Lab Specific Patterns

#### Scene Entity References
```python
# Define in scene config
robot: ArticulationCfg = MISSING

# Reference in MDP functions
robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")

# Access in MDP function
robot: RigidObject = env.scene[robot_cfg.name]
```

#### Reward Term Configuration
```python
@configclass
class RewardsCfg:
    reaching_object = RewTerm(
        func=mdp.object_ee_distance,
        params={"std": 0.1},
        weight=5.0
    )
```

#### Observation Term Configuration
```python
joint_pos = ObsTerm(
    func=mdp.joint_pos_rel,
    noise=Unoise(n_min=-0.01, n_max=0.01)
)
```

### PPO Algorithm Configuration
- Default hidden dimensions: `[64, 64]` for small robots
- Learning rate: `1e-4` to `5e-5` range
- Use `empirical_normalization=True` for observations
- Set `num_steps_per_env=24` for good balance
- `save_interval=50` checkpoints every 50 iterations
- Activation: `"elu"` preferred over `"relu"`

### Training & Execution Patterns

#### Command Line Interface
- Use `argparse` for CLI arguments
- Required args: `--task` for environment name
- Optional: `--num_envs`, `--headless`, `--seed`, `--max_iterations`
- HuggingFace: `--hf_repo_id` for model upload

#### Logging & Checkpoints
- Logs stored in: `logs/rsl_rl/{experiment_name}/{timestamp}/`
- Models saved as: `model_{iteration}.pt`
- Export params to: `{log_dir}/params/` (env.yaml, agent.yaml)
- TensorBoard events: `events.out.tfevents.*`

#### UV Package Manager
- Install: `UV_HTTP_TIMEOUT=600 uv sync`
- Run scripts: `uv run {script_name}` (e.g., `uv run train`)
- Never use `pip install` or `python` directly

### Common Pitfalls to Avoid

1. **Never import Isaac Lab modules before `AppLauncher`**
   - Always create and initialize `AppLauncher` first
   - Then import `gymnasium`, `torch`, and Isaac Lab modules

2. **Don't forget `simulation_app` reference**
   - Store: `simulation_app = app_launcher.app`
   - Required to keep simulation alive

3. **Scene entity naming**
   - Use consistent names between scene definition and MDP references
   - Body names must match URDF link names exactly

4. **Action scaling**
   - Use `scale=0.5` for joint position actions to prevent large jumps
   - Adjust based on robot dynamics and control frequency

5. **Type annotations in configs**
   - Always specify return type hints for config classes
   - Use `| None` for optional fields instead of `Optional[]`

6. **Reward function returns**
   - Must return tensor with shape `(num_envs,)` not `(num_envs, 1)`
   - Use `.squeeze()` or proper indexing if needed

### Testing & Debugging

#### Quick Test Commands
```bash
uv run list_envs                    # List all registered environments
uv run zero_agent --task {task}     # Test with zero actions
uv run random_agent --task {task}   # Test with random actions
```

#### Training Commands
```bash
uv run train --task {task} --headless --num_envs 4096
uv run tensorboard --logdir logs --bind_all
```

#### Play/Inference Commands
```bash
uv run play --task {task}-Play-v0
uv run play --task {task}-Play-v0 --hf_repo_id {user}/{repo}
```

### Hugging Face Integration

- Upload models with `--hf_repo_id {username}/{repo-name}`
- Models include: policy weights, config files, metadata
- Download models automatically in play script with `--hf_repo_id`
- Use `HfApi` from `huggingface_hub` for uploads

### Performance Considerations

- Use `torch.backends.cuda.matmul.allow_tf32 = True` for speed
- Set `num_envs` to multiples of GPU count (e.g., 4096, 8192)
- Disable cameras unless recording: `args_cli.enable_cameras = False`
- Use `--headless` mode for faster training without rendering

## Additional Context

- This project is based on Isaac SO Arm 101 reference implementation
- Target robot: Denso Cobotta (6-DOF collaborative robot arm)
- Primary task: End-effector reaching to random 3D positions
- Training algorithm: Proximal Policy Optimization (PPO)
- All code must run on Linux with CUDA support

## When Generating New Code

1. Follow the configuration hierarchy pattern
2. Use existing MDP components from `isaaclab_tasks.manager_based.manipulation.reach.mdp`
3. Create separate config files for new tasks
4. Register new environments in `tasks/__init__.py`
5. Maintain consistent naming with project conventions
6. Add proper type hints and docstrings
7. Test with zero/random agents before training
8. Use the existing PPO config as template for new agents
