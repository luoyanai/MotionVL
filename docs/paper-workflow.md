# MotionVL paper workflow

The following mapping connects the released numerical example with the research workflow described in the paper and its appendix.

| Stage | Paper workflow | Numerical example |
| --- | --- | --- |
| Reward initialization | Initialize scales from the task description and the robot environment's reward definitions. | Load one skill's starting scales from `motionvl/rewards.py`. |
| Policy training | Train a humanoid policy with PPO in Isaac Gym and record the configuration. | Run the PyTorch actor–critic and PPO in the vectorized `SkillEnv`. |
| Motion evaluation | Generate rollout frames, summarize motion with a vision-language model, and collect rollout statistics. | Convert numerical rollout statistics into structured feedback with `critique_from_stats`. |
| Reward revision | Feed motion descriptions and training logs to a language model, then apply the proposed reward configuration to subsequent training. | Propose bounded scale changes with `MotionVL.propose` and validate the returned values. |

The paper appendix documents `train`, `play_and_record`, and `analyze_robot_state`, with reward updates wired through `record_config` and `update_config`. The full experimental workflow requires the matching JT-1 environment and assets, a compatible Isaac Gym training stack, model services, and rollout logs. The numerical example provides a local way to inspect reward handling and the PPO interface without those dependencies.
