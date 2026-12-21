"""PyTorch PPO actor-critics (V2-V6), Asymmetric Privileged Critic, Truncated-BPTT GRU, and Zone-Gated Raw-Action CAPS."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from rl_v2.control_contract import DeployContractV2, extract_deploy_contract_v2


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
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.critic_obs_dim = int(obs_dim)
        self.hidden = int(hidden)
        self.actor = mlp(self.obs_dim, self.act_dim, self.hidden, out_gain=0.01)
        self.critic = mlp(self.obs_dim, 1, self.hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), float(np.log(init_std))))
        self.deploy_contract: DeployContractV2 = extract_deploy_contract_v2(
            None, fallback_obs_dim=self.obs_dim, fallback_act_dim=self.act_dim
        )

    def reset_hidden(self) -> None:
        return

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp().clamp(0.05, 2.0))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dist(obs)
        a = d.sample()
        v_in = obs if critic_obs is None else critic_obs
        return a, d.log_prob(a).sum(-1), self.value(v_in)


class AsymmetricActorCriticV6(nn.Module):
    """V6 Operational-Space Actor + Privileged Zero-Delay Ground-Truth Critic (`mlp_v6` or `gru_v6`).

    - Actor consumes ONLY deployable 20-D (balance) or 24-D (juggle) operational-space observations,
      optionally passing through a 128-D residual GRU (`use_gru=True`) to identify per-episode servo lag,
      gear backlash, and 5V rail sag online.
    - Critic consumes 32-D / 33-D zero-delay ground-truth ball/spin/blade/DR privileged observations,
      eliminating partial-observability value bias during PPO GAE updates.
    """

    def __init__(
        self,
        obs_dim: int = 20,
        act_dim: int = 2,
        critic_obs_dim: int = 32,
        hidden: int = 128,
        critic_hidden: int = 256,
        use_gru: bool = False,
        init_std: float = 0.25,
    ):
        super().__init__()
        self.use_gru = bool(use_gru)
        self.arch = "gru_v6" if self.use_gru else "mlp_v6"
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.hidden = int(hidden)
        self.critic_hidden = int(critic_hidden)

        if self.use_gru:
            self.enc = nn.Sequential(
                nn.LayerNorm(self.obs_dim),
                nn.Linear(self.obs_dim, self.hidden),
                nn.SiLU(),
            )
            self.gru = nn.GRU(self.hidden, self.hidden, num_layers=1, batch_first=True)
            out_lin = nn.Linear(self.hidden, self.act_dim)
            nn.init.orthogonal_(out_lin.weight, 0.01)
            nn.init.zeros_(out_lin.bias)
            self.actor_head = nn.Sequential(
                nn.Linear(self.hidden, self.hidden),
                nn.Tanh(),
                out_lin,
            )
            self.actor = self.actor_head
        else:
            self.actor = mlp(self.obs_dim, self.act_dim, self.hidden, out_gain=0.01)

        self.critic = mlp(self.critic_obs_dim, 1, self.critic_hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), float(np.log(init_std))))
        self._h: torch.Tensor | None = None
        self.deploy_contract: DeployContractV2 = DeployContractV2(
            schema_version=2,
            control_space="wrist_2dof_residual" if self.act_dim == 2 else "task_juggle_4d_residual",
            act_dim=self.act_dim,
            obs_dim=self.obs_dim,
        )

    def reset_hidden(self, batch_size: int | None = None, device: torch.device | str = "cpu") -> None:
        if (not self.use_gru) or batch_size is None:
            self._h = None
        else:
            self._h = torch.zeros((1, int(batch_size), self.hidden), dtype=torch.float32, device=device)

    def forward_actor_seq(
        self,
        obs_seq: torch.Tensor,
        h0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward `(B, T, obs_dim)` through residual GRU -> `(mu_BTA, h_last)`."""
        if not self.use_gru:
            return self.actor(obs_seq), torch.zeros((1, obs_seq.shape[0], self.hidden), device=obs_seq.device)
        z = self.enc(obs_seq)
        g_out, h_n = self.gru(z, h0)
        feat = z + g_out  # Residual skip preserves instantaneous feed-forward responsiveness!
        return self.actor_head(feat), h_n

    def actor_mean(self, obs: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """Deterministic pre-LPF raw action mean for `(B, obs_dim)` or `(B, T, obs_dim)`."""
        if not self.use_gru:
            return self.actor(obs)
        if obs.dim() == 3:
            mu, _ = self.forward_actor_seq(obs, h0)
            return mu
        mu, _ = self.forward_actor_seq(obs.unsqueeze(1), h0)
        return mu.squeeze(1)

    def dist(self, obs: torch.Tensor, h0: torch.Tensor | None = None) -> torch.distributions.Normal:
        mu = self.actor_mean(obs, h0=h0)
        return torch.distributions.Normal(mu, self.log_std.exp().clamp(0.04, 1.5))

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        *,
        dones_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample rollout step action; maintains vectorized recurrent state `self._h` when `use_gru=True`."""
        if self.use_gru:
            bsz = obs.shape[0]
            if self._h is None or self._h.shape[1] != bsz or self._h.device != obs.device:
                self._h = torch.zeros((1, bsz, self.hidden), dtype=obs.dtype, device=obs.device)
            if dones_mask is not None:
                dm = torch.as_tensor(dones_mask, dtype=obs.dtype, device=obs.device).view(1, bsz, 1)
                self._h = self._h * (1.0 - dm)
            mu, h_next = self.forward_actor_seq(obs.unsqueeze(1), self._h)
            self._h = h_next.detach()
            d = torch.distributions.Normal(mu.squeeze(1), self.log_std.exp().clamp(0.04, 1.5))
        else:
            d = self.dist(obs)
        a = d.sample()
        v_in = critic_obs if critic_obs is not None else obs
        return a, d.log_prob(a).sum(-1), self.value(v_in)

    @torch.no_grad()
    def step_action(self, obs_1d: np.ndarray) -> np.ndarray:
        """Single-environment live 30 Hz deterministic inference (`< 0.3 ms` on CPU)."""
        x = torch.as_tensor(obs_1d, dtype=torch.float32)
        if self.use_gru:
            mu, h_n = self.forward_actor_seq(x.view(1, 1, -1), self._h)
            self._h = h_n.detach()
            raw = mu[0, 0].cpu().numpy()
        else:
            raw = self.actor(x.view(1, -1))[0].cpu().numpy()
        return np.clip(raw, -1.0, 1.0)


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
        self.deploy_contract: DeployContractV2 = extract_deploy_contract_v2(
            None, fallback_obs_dim=self.obs_dim, fallback_act_dim=self.act_dim
        )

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
        self.deploy_contract: DeployContractV2 = extract_deploy_contract_v2(
            None, fallback_obs_dim=self.obs_dim, fallback_act_dim=self.act_dim
        )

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


def _compute_calm_zone_weights(
    obs: torch.Tensor,
    *,
    calm_dist_norm: float = 0.45,
    calm_vel_norm: float = 0.25,
    edge_floor: float = 0.15,
) -> torch.Tensor:
    """Continuous calm-zone weight in `[edge_floor, 1.0]` from `[u/R, w/R, vu/0.5, vw/0.5]` in `obs[..., :4]`."""
    if obs.shape[-1] < 4:
        return torch.ones(obs.shape[:-1], dtype=obs.dtype, device=obs.device)
    r_norm = torch.linalg.norm(obs[..., 0:2], dim=-1)
    v_norm = torch.linalg.norm(obs[..., 2:4], dim=-1)
    g_r = ((float(calm_dist_norm) - r_norm) / 0.20).clamp(0.0, 1.0)
    g_v = ((float(calm_vel_norm) - v_norm) / 0.15).clamp(0.0, 1.0)
    return float(edge_floor) + (1.0 - float(edge_floor)) * (g_r * g_v)


def compute_caps_loss(
    ac: ActorCriticV2 | AsymmetricActorCriticV6,
    obs: torch.Tensor,
    obs_next: torch.Tensor | None = None,
    done: torch.Tensor | None = None,
    *,
    caps_lambda_t: float = 0.0,
    caps_lambda_s: float = 0.0,
    caps_spatial_std: float = 0.02,
    calm_zone_gated: bool = False,
    calm_dist_norm: float = 0.45,
    calm_vel_norm: float = 0.25,
    spatial_mask: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-LPF Zone-Gated Raw-Action CAPS (Mysore et al., ICRA 2021) smoothness regularization.

    Always regularizes the raw pre-LPF actor mean `mu(s_t)` so bang-bang chatter cannot hide behind
    an environment causal LPF. When `calm_zone_gated=True`, weights smoothness heavily inside the
    settled calm center while relaxing to `0.15x` at the outer blade rim to preserve fast edge saves.
    """
    zero = obs.new_zeros(())
    if caps_lambda_t <= 0.0 and caps_lambda_s <= 0.0:
        return zero, zero, zero

    raw_fn = ac.actor_mean if hasattr(ac, "actor_mean") else ac.actor
    mu_t = raw_fn(obs, h0=h0) if isinstance(ac, AsymmetricActorCriticV6) else raw_fn(obs)
    w_zone = (
        _compute_calm_zone_weights(obs, calm_dist_norm=calm_dist_norm, calm_vel_norm=calm_vel_norm)
        if calm_zone_gated
        else torch.ones(obs.shape[:-1], dtype=obs.dtype, device=obs.device)
    )

    caps_t = zero
    if caps_lambda_t > 0.0 and obs_next is not None:
        mu_next = raw_fn(obs_next, h0=h0) if isinstance(ac, AsymmetricActorCriticV6) else raw_fn(obs_next)
        diff_t = (mu_t - mu_next).pow(2).mean(dim=-1) * w_zone
        if done is not None:
            valid = (1.0 - done.to(dtype=diff_t.dtype)).clamp(0.0, 1.0)
            valid_sum = valid.sum()
            caps_t = (diff_t * valid).sum() / valid_sum.clamp_min(1.0) if valid_sum > 0 else zero
        else:
            caps_t = diff_t.mean()

    caps_s = zero
    if caps_lambda_s > 0.0:
        eps = torch.randn_like(obs) * float(caps_spatial_std)
        if spatial_mask is not None:
            eps = eps * spatial_mask.to(dtype=obs.dtype, device=obs.device)
        mu_bar = raw_fn(obs + eps, h0=h0) if isinstance(ac, AsymmetricActorCriticV6) else raw_fn(obs + eps)
        caps_s = ((mu_t - mu_bar).pow(2).mean(dim=-1) * w_zone).mean()

    total = float(caps_lambda_t) * caps_t + float(caps_lambda_s) * caps_s
    return total, caps_t, caps_s


def ppo_update(
    ac: ActorCriticV2 | AsymmetricActorCriticV6,
    opt: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    epochs: int = 10,
    minibatches: int = 8,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad: float = 0.5,
    target_kl: float = 0.03,
    caps_lambda_t: float = 0.0,
    caps_lambda_s: float = 0.0,
    caps_spatial_std: float = 0.02,
    calm_zone_gated: bool = False,
    spatial_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    n = batch["obs"].shape[0]
    mb = max(1, n // minibatches)
    use_caps = (float(caps_lambda_t) > 0.0) or (float(caps_lambda_s) > 0.0)
    obs_next_all = batch.get("obs_next")
    critic_obs_all = batch.get("critic_obs")
    done_all = batch.get("done")
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "steps": 0}
    if use_caps:
        stats["caps_t"] = 0.0
        stats["caps_s"] = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, device=batch["obs"].device)
        for i in range(minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            obs_mb = batch["obs"][idx]
            c_obs_mb = critic_obs_all[idx] if critic_obs_all is not None else obs_mb
            d = ac.dist(obs_mb)
            logp = d.log_prob(batch["act"][idx]).sum(-1)
            log_ratio = logp - batch["logp"][idx]
            ratio = log_ratio.exp()
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
            v = ac.value(c_obs_mb)
            vf = 0.5 * (v - batch["ret"][idx]).pow(2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + vf_coef * vf - ent_coef * ent
            if use_caps:
                caps_total, caps_t, caps_s = compute_caps_loss(
                    ac,
                    obs_mb,
                    obs_next=obs_next_all[idx] if obs_next_all is not None else None,
                    done=done_all[idx] if done_all is not None else None,
                    caps_lambda_t=float(caps_lambda_t),
                    caps_lambda_s=float(caps_lambda_s),
                    caps_spatial_std=float(caps_spatial_std),
                    calm_zone_gated=bool(calm_zone_gated),
                    spatial_mask=spatial_mask,
                )
                loss = loss + caps_total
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
                if use_caps:
                    stats["caps_t"] += caps_t.item()
                    stats["caps_s"] += caps_s.item()
                stats["steps"] += 1
        if stats["kl"] / max(1, stats["steps"]) > target_kl:
            break
    k = max(1, stats.pop("steps"))
    return {key: val / k for key, val in stats.items()}


def ppo_update_recurrent(
    ac: AsymmetricActorCriticV6,
    opt: torch.optim.Optimizer,
    seq_batch: dict[str, torch.Tensor],
    *,
    epochs: int = 6,
    minibatches: int = 4,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad: float = 0.5,
    target_kl: float = 0.03,
    caps_lambda_t: float = 0.0,
    caps_lambda_s: float = 0.0,
    caps_spatial_std: float = 0.02,
    calm_zone_gated: bool = True,
    spatial_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Truncated-BPTT PPO update for `AsymmetricActorCriticV6(use_gru=True)` on `(C, L, ...)` sequence chunks.

    Resets hidden state cleanly at mid-chunk episode boundaries (`done[:, t-1] == 1`) and applies
    Pre-LPF Zone-Gated Raw-Action CAPS directly across consecutive sequence steps.
    """
    obs_all = seq_batch["obs"]  # (C, L, obs_dim)
    c_obs_all = seq_batch.get("critic_obs", obs_all)  # (C, L, critic_obs_dim)
    act_all = seq_batch["act"]  # (C, L, act_dim)
    logp_all = seq_batch["logp"]  # (C, L)
    adv_all = seq_batch["adv"]  # (C, L)
    ret_all = seq_batch["ret"]  # (C, L)
    done_all = seq_batch["done"]  # (C, L)
    h0_all = seq_batch.get("h0")  # (1, C, hidden) or None

    n_chunks, seq_len = obs_all.shape[:2]
    mb = max(1, n_chunks // minibatches)
    use_caps = (float(caps_lambda_t) > 0.0) or (float(caps_lambda_s) > 0.0)
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "steps": 0}
    if use_caps:
        stats["caps_t"] = 0.0
        stats["caps_s"] = 0.0

    for _ in range(epochs):
        perm = torch.randperm(n_chunks, device=obs_all.device)
        for i in range(minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            if idx.numel() == 0:
                continue
            obs_c = obs_all[idx]
            c_obs_c = c_obs_all[idx]
            done_c = done_all[idx]
            h = (
                h0_all[:, idx, :].contiguous()
                if h0_all is not None
                else torch.zeros((1, idx.numel(), ac.hidden), dtype=obs_c.dtype, device=obs_c.device)
            )
            mus: list[torch.Tensor] = []
            for t in range(seq_len):
                if t > 0:
                    reset_mask = (1.0 - done_c[:, t - 1]).clamp(0.0, 1.0).view(1, -1, 1)
                    h = h * reset_mask
                mu_t, h = ac.forward_actor_seq(obs_c[:, t : t + 1, :], h)
                mus.append(mu_t)
            mu_seq = torch.cat(mus, dim=1)  # (B, L, act_dim)
            std = ac.log_std.exp().clamp(0.04, 1.5)
            d = torch.distributions.Normal(mu_seq, std)

            logp = d.log_prob(act_all[idx]).sum(-1)
            log_ratio = logp - logp_all[idx]
            ratio = log_ratio.exp()
            adv = adv_all[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
            v = ac.value(c_obs_c)
            vf = 0.5 * (v - ret_all[idx]).pow(2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + vf_coef * vf - ent_coef * ent

            caps_t_val = obs_c.new_zeros(())
            caps_s_val = obs_c.new_zeros(())
            if use_caps:
                w_zone = (
                    _compute_calm_zone_weights(obs_c)
                    if calm_zone_gated
                    else torch.ones(obs_c.shape[:2], dtype=obs_c.dtype, device=obs_c.device)
                )
                if float(caps_lambda_t) > 0.0 and seq_len >= 2:
                    diff_t = (mu_seq[:, :-1, :] - mu_seq[:, 1:, :]).pow(2).mean(dim=-1) * w_zone[:, :-1]
                    valid = (1.0 - done_c[:, :-1]).clamp(0.0, 1.0)
                    v_sum = valid.sum()
                    caps_t_val = (diff_t * valid).sum() / v_sum.clamp_min(1.0) if v_sum > 0 else caps_t_val
                if float(caps_lambda_s) > 0.0:
                    eps = torch.randn_like(obs_c) * float(caps_spatial_std)
                    if spatial_mask is not None:
                        eps = eps * spatial_mask.to(dtype=obs_c.dtype, device=obs_c.device)
                    h_bar = (
                        h0_all[:, idx, :].contiguous()
                        if h0_all is not None
                        else torch.zeros((1, idx.numel(), ac.hidden), dtype=obs_c.dtype, device=obs_c.device)
                    )
                    mus_bar: list[torch.Tensor] = []
                    obs_pert = obs_c + eps
                    for t in range(seq_len):
                        if t > 0:
                            reset_mask = (1.0 - done_c[:, t - 1]).clamp(0.0, 1.0).view(1, -1, 1)
                            h_bar = h_bar * reset_mask
                        mu_bt, h_bar = ac.forward_actor_seq(obs_pert[:, t : t + 1, :], h_bar)
                        mus_bar.append(mu_bt)
                    mu_bar_seq = torch.cat(mus_bar, dim=1)
                    caps_s_val = ((mu_seq - mu_bar_seq).pow(2).mean(dim=-1) * w_zone).mean()
                loss = loss + float(caps_lambda_t) * caps_t_val + float(caps_lambda_s) * caps_s_val

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite recurrent PPO loss: pg={pg.item()}, vf={vf.item()}")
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
                if use_caps:
                    stats["caps_t"] += caps_t_val.item()
                    stats["caps_s"] += caps_s_val.item()
                stats["steps"] += 1
        if stats["kl"] / max(1, stats["steps"]) > target_kl:
            break
    k = max(1, stats.pop("steps"))
    return {key: val / k for key, val in stats.items()}


AnyController = ActorCriticV2 | AsymmetricActorCriticV6 | RecurrentActorCriticV2 | TCNActorCriticV2


def load_controller_v2(path: str | Path) -> AnyController:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = str(ck.get("arch", "mlp")).lower()
    sd = ck["model"]
    act_dim = int(ck.get("act_dim", sd["log_std"].shape[0] if "log_std" in sd else 5))

    if arch in ("mlp_v6", "gru_v6"):
        use_gru = arch == "gru_v6"
        if use_gru:
            obs_dim = int(ck.get("obs_dim", sd["enc.1.weight"].shape[1]))
            hidden = int(ck.get("hidden", sd["enc.1.weight"].shape[0]))
        else:
            obs_dim = int(ck.get("obs_dim", sd["actor.0.weight"].shape[1]))
            hidden = int(ck.get("hidden", sd["actor.0.weight"].shape[0]))
        critic_obs_dim = int(ck.get("critic_obs_dim", sd["critic.0.weight"].shape[1]))
        critic_hidden = int(ck.get("critic_hidden", sd["critic.0.weight"].shape[0]))
        ac: AnyController = AsymmetricActorCriticV6(
            obs_dim=obs_dim,
            act_dim=act_dim,
            critic_obs_dim=critic_obs_dim,
            hidden=hidden,
            critic_hidden=critic_hidden,
            use_gru=use_gru,
        )
    elif arch == "gru":
        obs_dim = int(ck.get("obs_dim", sd["enc.1.weight"].shape[1]))
        hidden = int(ck.get("hidden", sd["enc.1.weight"].shape[0]))
        ac = RecurrentActorCriticV2(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    elif arch == "tcn":
        obs_dim = int(ck.get("obs_dim", sd["conv1.weight"].shape[1]))
        hidden = int(ck.get("hidden", sd["conv1.weight"].shape[0]))
        seq_len = int(ck.get("seq_len", 16))
        ac = TCNActorCriticV2(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden, seq_len=seq_len)
    else:
        obs_dim = int(next(v for k, v in sd.items() if k.startswith("actor.0.weight")).shape[1])
        hidden = int(next(v for k, v in sd.items() if k.startswith("actor.0.weight")).shape[0])
        ac = ActorCriticV2(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)

    ac.load_state_dict(sd)
    ac.deploy_contract = extract_deploy_contract_v2(ck, fallback_obs_dim=obs_dim, fallback_act_dim=act_dim)
    ac.act_hist = max(1, (obs_dim - 14) // 5) if (act_dim == 5 and obs_dim >= 19) else 4
    ac.sensor_mode = str(ck.get("sensor_mode", "wrist_top" if obs_dim == 41 else "wrist_only"))
    ac.train_args = ck.get("args", {})
    ac.reset_hidden()
    return ac.eval()


@torch.no_grad()
def controller_action_v2(ac: AnyController, obs: np.ndarray) -> np.ndarray:
    if isinstance(ac, (RecurrentActorCriticV2, TCNActorCriticV2, AsymmetricActorCriticV6)):
        return ac.step_action(obs)
    t = torch.as_tensor(obs[None], dtype=torch.float32)
    return np.clip(ac.actor(t)[0].numpy(), -1.0, 1.0)
