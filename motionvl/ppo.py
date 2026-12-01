from dataclasses import dataclass

import numpy as np
import torch

from motionvl.actor import ActorCritic


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 1.0
    ent_coef: float = 0.01
    lr: float = 1.0e-3
    max_grad_norm: float = 1.0
    ppo_epochs: int = 5
    num_minibatches: int = 4
    num_steps: int = 24
    desired_kl: float = 0.01
    hidden: tuple[int, int, int] = (512, 256, 128)
    lstm_hidden: int = 64
    use_lstm: bool = False


class PPO:
    def __init__(self, model: ActorCritic, cfg: PPOConfig, device: str = "cpu") -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = torch.device(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)

    def collect(self, env, obs: np.ndarray) -> dict:
        n = obs.shape[0]
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val")}
        self.model.reset_hidden(n, self.device)
        for _ in range(self.cfg.num_steps):
            ot = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                action, logp, value = self.model.act(ot)
            nxt, rew, done, _ = env.step(action.cpu().numpy())
            buf["obs"].append(obs)
            buf["act"].append(action.cpu().numpy())
            buf["logp"].append(logp.cpu().numpy())
            buf["rew"].append(rew)
            buf["done"].append(done)
            buf["val"].append(value.cpu().numpy())
            obs = nxt
        with torch.no_grad():
            _, _, last = self.model.act(torch.as_tensor(obs, dtype=torch.float32, device=self.device), deterministic=True)
        return {k: np.stack(v, 1) for k, v in buf.items()} | {"last_val": last.cpu().numpy(), "obs_next": obs}

    def update(self, batch: dict) -> dict:
        rew, done, val = batch["rew"], batch["done"], batch["val"]
        n, t = rew.shape
        adv = np.zeros_like(rew)
        lastgaelam = np.zeros(n)
        next_v = batch["last_val"]
        for i in reversed(range(t)):
            mask = 1.0 - done[:, i]
            delta = rew[:, i] + self.cfg.gamma * next_v * mask - val[:, i]
            lastgaelam = delta + self.cfg.gamma * self.cfg.lam * mask * lastgaelam
            adv[:, i] = lastgaelam
            next_v = val[:, i]
        ret = adv + val
        obs = batch["obs"].reshape(n * t, -1).astype(np.float32)
        act = batch["act"].reshape(n * t, -1).astype(np.float32)
        old = batch["logp"].reshape(n * t).astype(np.float32)
        adv_f = adv.reshape(n * t).astype(np.float32)
        ret_f = ret.reshape(n * t).astype(np.float32)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
        idx = np.arange(n * t)
        mb = max(n * t // self.cfg.num_minibatches, 1)
        last_kl = 0.0
        ent = 0.0
        self.model.reset_hidden(1, self.device)
        for _ in range(self.cfg.ppo_epochs):
            np.random.shuffle(idx)
            for start in range(0, n * t, mb):
                j = idx[start : start + mb]
                o = torch.as_tensor(obs[j], device=self.device)
                a = torch.as_tensor(act[j], device=self.device)
                logp, entropy, value = self.model.evaluate(o, a)
                ratio = torch.exp(logp - torch.as_tensor(old[j], device=self.device))
                adv_t = torch.as_tensor(adv_f[j], device=self.device)
                surr = torch.min(ratio * adv_t, torch.clamp(ratio, 1 - self.cfg.clip, 1 + self.cfg.clip) * adv_t)
                value_loss = 0.5 * (value - torch.as_tensor(ret_f[j], device=self.device)).pow(2).mean()
                loss = -surr.mean() + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy.mean()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                approx_kl = float((torch.as_tensor(old[j], device=self.device) - logp).mean().detach())
                if approx_kl > 1.5 * self.cfg.desired_kl:
                    break
                self.opt.step()
                last_kl = approx_kl
                ent = float(entropy.mean().detach())
        return {"kl": last_kl, "entropy": ent, "return": float(rew.mean())}
