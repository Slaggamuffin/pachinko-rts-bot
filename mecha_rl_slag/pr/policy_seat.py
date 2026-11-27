"""Run a trained PachinkoNet as a seat: Obs -> (verbs, tgts, toggles, upgrade).

Coordinated sampling: units that currently share an order share one uniform draw
(inverse-CDF sampling), so a squad the model gives a 30% chance of "launch the
attack" launches together 30% of the time instead of trickling in one unit at a
time. Each unit's marginal action distribution is unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from .batch import collate, to_device
from .common import N_PATCHES, MAX_OWN_BLD, V_KEEP, MILITARY_KINDS
from .model import PachinkoNet, ModelConfig


def calibration_from_ckpt(ck):
    """BC up-weights rare classes; adding -log(weight) to their logits at inference
    restores calibrated probabilities. RL checkpoints (trained on-policy) need none."""
    import math
    if "rl_update" in ck:
        return dict(change_bias=0.0, tog_bias=0.0, upg_bias=0.0)
    f = lambda k: -math.log(float(ck[k])) if float(ck.get(k, 0) or 0) > 0 else 0.0
    return dict(change_bias=f("change_w"), tog_bias=f("tog_w"), upg_bias=f("upg_w"))


def obs_to_sample(obs):
    return {"ou": obs.ou, "eu": obs.eu, "eb": obs.eb, "nd": obs.nd, "st": obs.st,
            "it": obs.it, "ob": obs.ob, "gl": obs.gl, "upg_mask": obs.upg_mask,
            "terrain": obs.terrain}


def group_keys(ou):
    """Per own unit: a hashable key of its current order (units sharing it share noise)."""
    keys = []
    for r in ou:
        v = int(r[6])
        keys.append((v, int(r[7]) // 10, int(r[8]) // 10) if v > 0 else (0,))
    return keys


def coordinated_choice(probs: np.ndarray, keys, rng) -> np.ndarray:
    """probs (N,K) rows sum to 1 -> one index per row; rows with equal key share u."""
    u_of = {}
    u = np.empty(len(keys))
    for i, k in enumerate(keys):
        if k not in u_of:
            u_of[k] = rng.random()
        u[i] = u_of[k]
    c = np.cumsum(probs, axis=1)
    c[:, -1] = 1.0 + 1e-9
    return (c < u[:, None]).sum(1)


class PolicySeat:
    def __init__(self, model: PachinkoNet, temp: float = 1.0, device="cuda",
                 coordinated: bool = True, greedy: bool = False, change_bias: float = None):
        # BC up-weights non-KEEP verbs by change_w; adding log(1/change_w) to their logits
        # restores calibrated probabilities. RL checkpoints are trained on-policy -> 0.
        self.change_bias = change_bias
        self.temp_bld = 1.0           # building heads (toggles, upgrades) stay calibrated
        self.tog_bias = 0.0
        self.upg_bias = 0.0
        self.model = model.to(device).eval()
        self.temp = temp
        self.device = torch.device(device)
        self.coordinated = coordinated
        self.greedy = greedy
        self.rng = np.random.default_rng()

    @classmethod
    def load(cls, path, temp=1.0, device="cuda", **kw):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = PachinkoNet(ModelConfig(**ck["model_cfg"]))
        model.load_state_dict(ck["model"])
        seat = cls(model, temp=temp, device=device, **kw)
        cal = calibration_from_ckpt(ck)
        if seat.change_bias is None:
            seat.change_bias = cal["change_bias"]
        seat.tog_bias, seat.upg_bias = cal["tog_bias"], cal["upg_bias"]
        return seat

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def _choose(self, logits: torch.Tensor, keys, temp=None):
        if self.greedy:
            return logits.argmax(-1).cpu().numpy()
        t = self.temp if temp is None else temp
        p = torch.softmax(logits.float() / t, -1).cpu().numpy().astype(np.float64)
        if self.coordinated and keys is not None:
            return coordinated_choice(p, keys, self.rng)
        return coordinated_choice(p, list(range(len(p))), self.rng)

    @torch.no_grad()
    def decide(self, state, obs):
        b = to_device(collate([obs_to_sample(obs)], with_labels=False), self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.model(b)
        self.last_value = float(out["value"][0])
        n_ou = len(obs.ou)
        keys = group_keys(obs.ou)
        verbs = np.zeros(n_ou, np.int64)
        tgts = np.full(n_ou, -1, np.int64)
        if n_ou:
            vl = out["verb_logits"][0, :n_ou].clone()
            vl[:, 1:] += self.change_bias
            vl = vl.masked_fill(~out["verb_mask"][0, :n_ou], -1e4)
            verbs = self._choose(vl, keys)
            act = np.nonzero(verbs != V_KEEP)[0]
            if len(act):
                vt = torch.as_tensor(verbs, device=self.device)[None]
                pl = self.model.pointer_logits(out, vt)[0, act]
                ch = self._choose(pl, [(keys[i], int(verbs[i])) for i in act])
                tgts[act] = self._batch_to_sample_tgt(obs, out, ch)
        tl = out["toggle_logits"][0].clone()
        tl[:, 1] += self.tog_bias
        flips = self._choose(tl, None, self.temp_bld) if not self.greedy \
            else tl.argmax(-1).cpu().numpy()
        toggles = ((obs.ob[:, 6] > 0).astype(np.int64) ^ flips.astype(np.int64))
        ul = out["upg_logits"][0:1].clone()
        ul[:, 1:] += self.upg_bias
        upgrade = int(self._choose(ul, None, self.temp_bld)[0]) if not self.greedy \
            else int(ul.argmax(-1)[0])
        return verbs, tgts, toggles, upgrade

    @staticmethod
    def _batch_to_sample_tgt(obs, out, ch):
        sizes = out["group_sizes"]                       # padded per-group sizes (batch layout)
        b_off = np.concatenate([[0], np.cumsum(sizes)])
        s_off = obs.group_offsets
        g = np.searchsorted(b_off, ch, side="right") - 1
        idx = ch - b_off[g]
        real = idx < (s_off[g + 1] - s_off[g])
        return np.where(real, s_off[g] + idx, -1)
