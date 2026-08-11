"""Minimal PPO with GAE for the factored per-entity action space."""
import numpy as np
import torch

from .model import masked_categorical

ACTION_KEYS = ("unit_type", "unit_cell", "unit_ptr", "bld_toggle", "bld_upgrade")


def _anchor_kl(cur_heads, ref_heads, mb_obs):
    """Per-sample KL(pi || pi_ref) summed over heads and live slots,
    normalized per slot (same scheme as the entropy term)."""
    umask = mb_obs["own_units_mask"].float()
    bmask = mb_obs["own_buildings_mask"].float()

    def kl(key, m):
        d_c = masked_categorical(*cur_heads[key])
        d_r = masked_categorical(*ref_heads[key])
        # clamp: rare states give the frozen ref an exactly-0 prob on an
        # action the policy samples -> inf KL -> nan grads (seen in v18)
        k = torch.distributions.kl.kl_divergence(d_c, d_r).clamp(max=100.0)
        return (k * m).sum(1)

    tot = (kl("type", umask) + kl("cx", umask) + kl("cy", umask)
           + kl("ptr", umask) + kl("toggle", bmask) + kl("upg", bmask))
    slots = umask.sum(1) * 4 + bmask.sum(1) * 2
    return tot / slots.clamp(min=1)


class RolloutBuffer:
    """Stores T steps of encoded obs (dicts of (M,...) arrays), actions,
    log-probs, values, rewards, dones."""

    def __init__(self, T, M):
        self.T, self.M = T, M
        self.obs = []          # list of dicts of (M, ...) numpy arrays
        self.actions = []      # list of dicts of (M, ...) numpy arrays
        self.logp = np.zeros((T, M), np.float32)
        self.value = np.zeros((T, M), np.float32)
        self.reward = np.zeros((T, M), np.float32)
        self.done = np.zeros((T, M), np.float32)
        self.t = 0

    def add(self, enc, actions, logp, value, reward, done):
        self.obs.append(enc)
        self.actions.append(actions)
        t = self.t
        self.logp[t] = logp
        self.value[t] = value
        self.reward[t] = reward
        self.done[t] = done
        self.t += 1

    def compute_gae(self, last_value, gamma, lam):
        T, M = self.T, self.M
        adv = np.zeros((T, M), np.float32)
        gae = np.zeros(M, np.float32)
        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else self.value[t + 1]
            nonterm = 1.0 - self.done[t]
            delta = self.reward[t] + gamma * next_v * nonterm - self.value[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        self.adv = adv
        self.ret = adv + self.value

    def stacked(self):
        """Stack the per-step dicts into flat (T*M, ...) arrays."""
        obs = {k: np.concatenate([o[k] for o in self.obs], axis=0)
               for k in self.obs[0]}
        act = {k: np.concatenate([a[k] for a in self.actions], axis=0)
               for k in ACTION_KEYS}
        return obs, act

    def clear(self):
        self.obs.clear()
        self.actions.clear()
        self.t = 0


def to_device(np_dict, device):
    out = {}
    for k, v in np_dict.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        if v.dtype == bool:
            t = t.to(torch.bool)
        elif np.issubdtype(v.dtype, np.integer):
            t = t.to(torch.long)
        out[k] = t.to(device, non_blocking=True)
    return out


def ppo_update(policy, optimizer, buf, cfg, device, anchor=None,
               value_only=False):
    obs_np, act_np = buf.stacked()
    N = buf.T * buf.M
    adv = buf.adv.reshape(N)
    ret = buf.ret.reshape(N)
    old_logp = buf.logp.reshape(N)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    adv_t = torch.from_numpy(adv).to(device)
    ret_t = torch.from_numpy(ret).to(device)
    old_logp_t = torch.from_numpy(old_logp).to(device)

    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0,
             "clip_frac": 0.0, "approx_kl": 0.0, "anchor_kl": 0.0}
    n_batches = 0
    stop = False
    for _ in range(cfg.ppo_epochs):
        if stop:
            break
        perm = np.random.permutation(N)
        for chunk in np.array_split(perm, cfg.minibatches):
            mb_obs = to_device({k: v[chunk] for k, v in obs_np.items()}, device)
            mb_act = to_device({k: v[chunk] for k, v in act_np.items()}, device)
            heads = policy._heads(mb_obs)
            logp, ent = policy._logp_ent(heads, mb_obs, mb_act)
            value = heads["value"]

            idx = torch.from_numpy(chunk).to(device)
            ratio = torch.exp(logp - old_logp_t[idx])
            mb_adv = adv_t[idx]
            s1 = ratio * mb_adv
            s2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * mb_adv
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = 0.5 * (value - ret_t[idx]).pow(2).mean()
            ent_mean = ent.mean()
            if value_only:
                loss = cfg.value_coef * v_loss
            else:
                loss = (pi_loss + cfg.value_coef * v_loss
                        - cfg.entropy_coef * ent_mean)
            if not value_only and anchor is not None:
                with torch.no_grad():
                    ref_heads = anchor._heads(mb_obs)
                akl = _anchor_kl(heads, ref_heads, mb_obs).mean()
                loss = loss + cfg.anchor_coef * akl
                stats["anchor_kl"] += akl.item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if value_only:
                # v_loss reaches the SHARED encoder and would shift the
                # policy logits — warmup must touch the value head only
                for name, prm in policy.named_parameters():
                    if not name.startswith("value"):
                        prm.grad = None
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                kl = (old_logp_t[idx] - logp).mean().item()
                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent_mean.item()
                stats["clip_frac"] += ((ratio - 1).abs() > cfg.clip_eps).float().mean().item()
                stats["approx_kl"] += kl
            n_batches += 1
            if kl > cfg.kl_stop:
                stop = True       # policy moved too far; stop this update early
                break
    return {k: v / n_batches for k, v in stats.items()}
