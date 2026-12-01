# MotionVL

Research reference implementation accompanying **MotionVL: Vision-Language Supervision for Reinforcement Learning of Humanoid Motion** by Yan Luo, Jianhua Wu, Zhenhua Xiong, and Han Ding. The paper appeared in *IEEE Robotics and Automation Letters*, volume 11, issue 5, pages 5717–5724, 2026, and was presented at IROS 2026. [Paper](https://doi.org/10.1109/LRA.2026.3669793) · [Project page and video](https://luoyanai.github.io/projects/motionvl/)

MotionVL uses visual descriptions of a rollout to revise the reward used by PPO. This repository contains the doctoral-archive implementation of the actor–critic, PPO updates, bounded reward proposals, and validation checks. The example uses a lightweight numerical environment to exercise the interfaces on a CPU. It derives feedback from rollout statistics and proposes one reward update for each example skill. The published experiments used rendered rollouts, a vision-language model, and a JT-1 Isaac Gym environment. See the [paper workflow notes](docs/paper-workflow.md) for the connection between the release and the experimental pipeline.

## Run locally

Use Python 3.10 or later. A virtual environment is recommended.

```sh
python -m pip install -r requirements.txt
python verify_chapter4.py
python run_chapter4.py
```

The verifier checks reward bounds, contradictory feedback filtering, and the archived parameter values. The example prints diagnostic results for straight-knee walking, running, jumping, standing, and picking reach. Each skill uses four numerical environments and two short PPO updates.

The demo uses built-in reward proposals when `MOTIONVL_LLM_API_KEY` and `OPENAI_API_KEY` are unset. To try externally proposed reward scales, install `httpx` and set `MOTIONVL_LLM_API_KEY` in your shell. `MOTIONVL_LLM_MODEL` and `MOTIONVL_LLM_BASE_URL` select the model and its OpenAI-compatible endpoint. The configured service receives the current reward scales and numerical feedback when this option is enabled.

## Code

| File | Role |
| --- | --- |
| `run_chapter4.py` | End-to-end numerical demo |
| `verify_chapter4.py` | Verification of archived constants and reward update rules |
| `motionvl/actor.py` | Actor–critic model |
| `motionvl/ppo.py` | Rollout collection and PPO policy updates |
| `motionvl/env.py` | Vectorized numerical skill environment |
| `motionvl/rewards.py` | Skill rewards and scale bounds |
| `motionvl/loop.py` | Feedback processing, scale proposals, and numerical checks |

## Citation

Luo, Y., Wu, J., Xiong, Z., & Ding, H. (2026). MotionVL: Vision-Language Supervision for Reinforcement Learning of Humanoid Motion. *IEEE Robotics and Automation Letters*, 11(5), 5717–5724. [DOI](https://doi.org/10.1109/LRA.2026.3669793)
