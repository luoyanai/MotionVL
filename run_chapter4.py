import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from motionvl.actor import ActorCritic
from motionvl.env import SkillEnv
from motionvl.loop import MotionVL, NumericalGate, critique_from_stats
from motionvl.ppo import PPO, PPOConfig
from motionvl.rewards import SKILLS, RewardBundle


def train_skill(skill: str, updates: int = 2) -> dict:
    bundle = RewardBundle(SKILLS[skill])
    env = SkillEnv(skill, bundle, n_env=4, seed=3)
    cfg = PPOConfig(num_steps=8, ppo_epochs=2, num_minibatches=2, hidden=(64, 64), lstm_hidden=16, use_lstm=False)
    model = ActorCritic(env.obs_dim, env.act_dim, hidden=list(cfg.hidden), use_lstm=False, lstm_hidden=cfg.lstm_hidden)
    algo = PPO(model, cfg)
    obs = env.reset()
    logs = []
    for _ in range(updates):
        batch = algo.collect(env, obs)
        obs = batch["obs_next"]
        stat = algo.update(batch)
        logs.append(stat)
    info = env.step(np.zeros((env.n, env.act_dim)))[3]
    metrics = {
        "return": float(np.mean([row["return"] for row in logs])),
        "success": float(info["success"].mean()),
        "ep_len": float(info["ep_len"].mean()),
    }
    critic = critique_from_stats({"fall_rate": 0.05, "progress": metrics["success"], "heading": 0.7, "smooth": -0.05, "energy": -0.05, "ee": metrics["success"]})
    MotionVL(bundle).propose(critic, metrics)
    passed, reason = NumericalGate().check(metrics)
    return {"skill": skill, "metrics": metrics, "gate": passed, "reason": reason, "scales": bundle.scales}


def main() -> None:
    for skill in ("straight_knee_walk", "run", "jump", "stand", "pick_reach"):
        print(train_skill(skill))


if __name__ == "__main__":
    main()
