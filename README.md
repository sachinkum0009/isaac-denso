# isaac-denso
Isaac Lab external project for Denso arm robot.

<div align="center">
<a href="https://huggingface.co/sachinkum0009/denso-rl-agent"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Denso%20RL%20Agent-HF-orange"></a> 
</div>

![Denso Isaac Lab](docs/media/denso_isaaclab.png)


## Installation

```bash
UV_HTTP_TIMEOUT=600 uv sync
```

## Quick Start

```bash
uv run list_envs

uv run zero_agent --task Isaac-Denso-Cobotta-Reach-v0    # send zero actions

uv run random_agent --task Isaac-Denso-Cobotta-Reach-v0     # send random actions
```

## Train

```bash
uv run train --task Isaac-Denso-Cobotta-Reach-v0 

uv run train --task Isaac-Denso-Cobotta-Reach-v0 --use_wandb --wandb_project my-robot-project --hf_repo_id sachinkum0009/denso-rl-agent --headless
```

## Tensorboard

```bash
uv run tensorboard --logdir logs --bind_all
```


## Play

```bash
uv run play --task Isaac-Denso-Cobotta-Reach-Play-v0

uv run play --task Isaac-Denso-Cobotta-Reach-Play-v0 --hf_repo_id sachinkum0009/denso-rl-agent
```

## Acknowledgements

This project builds upon the reference from Isaac SO Arm 101 project, which provides a great example to train the policy using RSL in Isaac Lab.

- [Isaac SO Arm 101](https://github.com/MuammerBay/isaac_so_arm101)

Special thanks to the Isaac Lab development team at NVIDIA, Hugging Face, and the LycheeAI Hub community for tutorials and support.
