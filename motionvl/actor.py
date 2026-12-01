import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(in_dim: int, hidden: list[int], out_dim: int) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ELU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=None, use_lstm: bool = True, lstm_hidden: int = 64, init_noise: float = 0.5) -> None:
        super().__init__()
        hidden = hidden or [512, 256, 128]
        self.use_lstm = use_lstm
        self.body = mlp(obs_dim, hidden, hidden[-1])
        feat = hidden[-1]
        self.lstm = nn.LSTM(feat, lstm_hidden, batch_first=True) if use_lstm else None
        feat = lstm_hidden if use_lstm else feat
        self.actor = nn.Linear(feat, act_dim)
        self.critic = nn.Linear(feat, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np_log(init_noise))))
        self._hidden = None

    def reset_hidden(self, n: int, device) -> None:
        if self.lstm is None:
            self._hidden = None
            return
        h = torch.zeros(1, n, self.lstm.hidden_size, device=device)
        self._hidden = (h, torch.zeros_like(h))

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.body(obs)
        if self.lstm is None:
            return x
        if self._hidden is None or self._hidden[0].shape[1] != obs.shape[0]:
            self.reset_hidden(obs.shape[0], obs.device)
        seq = x.unsqueeze(1) if x.ndim == 2 else x
        out, self._hidden = self.lstm(seq, self._hidden)
        return out[:, -1]

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        feat = self.features(obs)
        mu = self.actor(feat)
        dist = Normal(mu, self.log_std.exp().expand_as(mu))
        action = mu if deterministic else dist.rsample()
        return action, dist.log_prob(action).sum(-1), self.critic(feat).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        x = self.body(obs)
        if self.lstm is not None:
            x, _ = self.lstm(x.unsqueeze(1))
            x = x[:, -1]
        mu = self.actor(x)
        dist = Normal(mu, self.log_std.exp().expand_as(mu))
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)


def np_log(x: float) -> float:
    return float(torch.log(torch.tensor(x)))
