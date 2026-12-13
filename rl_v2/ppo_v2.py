"""Clean PyTorch PPO actor-critic, GAE, clipped surrogate update, and checkpoint loader for rl_v2."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def mlp(inp: int, out: int, hidden: int = 256, layers: int = 2, out_gain: float = 1.0) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = inp
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, np.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        mods.extend([lin, nn.Tanh()])
        d = hidden
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    mods.append(last)
    return nn.Sequential(*mods)


class ActorCriticV2(nn.Module):
    """Separate actor and critic MLPs (34 -> 256 -> 256 -> 5, ~150k params, <0.3 ms CPU inference)."""

    def __init__(self, obs_dim: int = 34, act_dim: int = 5, hidden: int = 256, init_std: float = 0.5):
        super().__init__()
        self.arch = "mlp"
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def reset_hidden(self) -> None:
        return

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp().clamp(0.08, 2.0))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)


class RecurrentActorCriticV2(nn.Module):
    """Temporal-memory GRU actor-critic for single-wrist-cam blind-flight juggling (<0.5 ms CPU/step)."""

    def __init__(self, obs_dim: int = 38, act_dim: int = 5, hidden: int = 128, init_std: float = 0.2):
        super().__init__()
        self.arch = "gru"
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.enc = nn.Sequential(nn.LayerNorm(obs_dim), nn.Linear(obs_dim, hidden), nn.SiLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, act_dim))
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        self._h: torch.Tensor | None = None

    def reset_hidden(self) -> None:
        self._h = None

    def forward_seq(self, obs_seq: torch.Tensor, h0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward `(B, T, obs_dim)` -> `(act_BTA, h_last)`."""
        z = self.enc(obs_seq)
        out, h_n = self.gru(z, h0)
        return self.head(out), h_n

    @torch.no_grad()
    def step_action(self, obs_1d: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs_1d, dtype=torch.float32).view(1, 1, -1)
        act, h_n = self.forward_seq(x, self._h)
        self._h = h_n.detach()
        return np.clip(act[0, 0].cpu().numpy(), -1.0, 1.0)


class TCNActorCriticV2(nn.Module):
    """Causal 1D-Conv Temporal Convolutional Network over L=16 ticks (~0.5s bounce window, zero hidden drift)."""

    def __init__(
        self,
        obs_dim: int = 38,
        act_dim: int = 5,
        hidden: int = 128,
        seq_len: int = 16,
        init_std: float = 0.2,
    ):
        super().__init__()
        self.arch = "tcn"
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.seq_len = int(seq_len)
        self.norm = nn.LayerNorm(obs_dim)
        self.conv1 = nn.Conv1d(obs_dim, hidden, kernel_size=3, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, dilation=4)
        self.act_fn = nn.SiLU()
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, act_dim))
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        self._buf: np.ndarray | None = None

    def reset_hidden(self) -> None:
        self._buf = None

    def forward_window(self, win_bld: torch.Tensor) -> torch.Tensor:
        """Forward `(B, L, obs_dim)` -> `(B, act_dim)` using causal left-padding."""
        x = self.norm(win_bld).transpose(1, 2)  # (B, D, L)
        x = self.act_fn(self.conv1(nn.functional.pad(x, (2, 0))))
        x = self.act_fn(self.conv2(nn.functional.pad(x, (4, 0))))
        x = self.act_fn(self.conv3(nn.functional.pad(x, (8, 0))))
        feat = x[:, :, -1]
        return self.head(feat)

    @torch.no_grad()
    def step_action(self, obs_1d: np.ndarray) -> np.ndarray:
        o = np.asarray(obs_1d, dtype=np.float32).reshape(-1)
        if self._buf is None:
            self._buf = np.repeat(o[None, :], self.seq_len, axis=0)
        else:
            self._buf = np.roll(self._buf, -1, axis=0)
            self._buf[-1] = o
        t = torch.as_tensor(self._buf[None], dtype=torch.float32)
        return np.clip(self.forward_window(t)[0].cpu().numpy(), -1.0, 1.0)


def compute_gae(rew: np.ndarray, val: np.ndarray, val_next: np.ndarray, done: np.ndarray, gamma: float = 0.99, lam: float = 0.95):
    """Generalized Advantage Estimation on (T, N) arrays.
    Caller sets val_next[t] = 0 on physical termination and V(final_obs) on time truncation."""
    T = rew.shape[0]
    delta = rew + gamma * val_next - val
    adv = np.zeros_like(rew)
    last = np.zeros_like(rew[0])
    for t in reversed(range(T)):
        last = delta[t] + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    return adv, adv + val


def ppo_update(
    ac: ActorCriticV2,
    opt: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    epochs: int = 10,
    minibatches: int = 8,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad: float = 0.5,
    target_kl: float = 0.03,
) -> dict[str, float]:
    n = batch["obs"].shape[0]
    mb = max(1, n // minibatches)
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "steps": 0}
    for _ in range(epochs):
        perm = torch.randperm(n, device=batch["obs"].device)
        for i in range(minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            d = ac.dist(batch["obs"][idx])
            logp = d.log_prob(batch["act"][idx]).sum(-1)
            log_ratio = logp - batch["logp"][idx]
            ratio = log_ratio.exp()
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
            v = ac.value(batch["obs"][idx])
            vf = 0.5 * (v - batch["ret"][idx]).pow(2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + vf_coef * vf - ent_coef * ent
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite PPO loss encountered: pg={pg.item()}, vf={vf.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1.0) - log_ratio).mean()
                stats["pg"] += pg.item()
                stats["vf"] += vf.item()
                stats["ent"] += ent.item()
                stats["kl"] += kl.item()
                stats["clipfrac"] += ((ratio - 1.0).abs() > clip).float().mean().item()
                stats["steps"] += 1
        if stats["kl"] / max(1, stats["steps"]) > target_kl:
            break
    k = max(1, stats.pop("steps"))
    return {key: val / k for key, val in stats.items()}


def load_controller_v2(path: str | Path) -> ActorCriticV2 | RecurrentActorCriticV2 | TCNActorCriticV2:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = str(ck.get("arch", "mlp")).lower()
    sd = ck["model"]
    if arch == "gru":
        obs_dim = int(ck.get("obs_dim", sd["enc.1.weight"].shape[1]))
        hidden = int(ck.get("hidden", sd["enc.1.weight"].shape[0]))
        ac: ActorCriticV2 | RecurrentActorCriticV2 | TCNActorCriticV2 = RecurrentActorCriticV2(
            obs_dim=obs_dim, act_dim=5, hidden=hidden
        )
    elif arch == "tcn":
        obs_dim = int(ck.get("obs_dim", sd["conv1.weight"].shape[1]))
        hidden = int(ck.get("hidden", sd["conv1.weight"].shape[0]))
        seq_len = int(ck.get("seq_len", 16))
        ac = TCNActorCriticV2(obs_dim=obs_dim, act_dim=5, hidden=hidden, seq_len=seq_len)
    else:
        obs_dim = int(next(v for k, v in sd.items() if k.startswith("actor.0.weight")).shape[1])
        hidden = int(next(v for k, v in sd.items() if k.startswith("actor.0.weight")).shape[0])
        ac = ActorCriticV2(obs_dim=obs_dim, act_dim=5, hidden=hidden)
    ac.load_state_dict(sd)
    ac.act_hist = (obs_dim - 14) // 5 if obs_dim == 34 else 3
    ac.sensor_mode = str(ck.get("sensor_mode", "wrist_top" if obs_dim == 41 else "wrist_only"))
    ac.train_args = ck.get("args", {})
    ac.reset_hidden()
    return ac.eval()


@torch.no_grad()
def controller_action_v2(
    ac: ActorCriticV2 | RecurrentActorCriticV2 | TCNActorCriticV2, obs: np.ndarray
) -> np.ndarray:
    if isinstance(ac, (RecurrentActorCriticV2, TCNActorCriticV2)):
        return ac.step_action(obs)
    t = torch.as_tensor(obs[None], dtype=torch.float32)
    return np.clip(ac.actor(t)[0].numpy(), -1.0, 1.0)
