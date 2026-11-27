"""Collation of stage-1 samples into padded tensors, and the in-RAM demo dataset."""
from __future__ import annotations

import glob
import os

import numpy as np
import torch

from .common import N_PATCHES, MAX_OWN_BLD, V_KEEP

RAGGED = ("ou", "eu", "eb", "nd", "st", "it")
RAGGED_DIM = {"ou": 14, "eu": 8, "eb": 9, "nd": 7, "st": 5, "it": 4}
# flat target groups (order = common.TARGET_GROUPS) and which ragged array sizes them
TGT_GROUP_SRC = (None, "ob", "eb", "nd", "st", "it", "eu", "patch")


def _sample_offsets(s):
    sizes = [1, MAX_OWN_BLD, len(s["eb"]), len(s["nd"]), len(s["st"]), len(s["it"]),
             len(s["eu"]), N_PATCHES]
    return np.concatenate([[0], np.cumsum(sizes)])


def collate(samples, with_labels=True):
    """samples: list of dicts (ou, eu, eb, nd, st, it ragged; ob, gl, upg_mask, terrain;
    optional labels verb, tgt, toggles, upgrade, value). Returns dict of CPU tensors."""
    B = len(samples)
    out = {}
    P = {k: max(1, max(len(s[k]) for s in samples)) for k in RAGGED}
    for k in RAGGED:
        arr = np.zeros((B, P[k], RAGGED_DIM[k]), np.float32)
        m = np.zeros((B, P[k]), bool)
        for i, s in enumerate(samples):
            n = len(s[k])
            if n:
                arr[i, :n] = s[k]
                m[i, :n] = True
        out[k] = torch.from_numpy(arr)
        out[k + "_mask"] = torch.from_numpy(m)
    out["ob"] = torch.from_numpy(np.stack([s["ob"] for s in samples]).astype(np.float32))
    out["gl"] = torch.from_numpy(np.stack([s["gl"] for s in samples]).astype(np.float32))
    out["upg_mask"] = torch.from_numpy(np.stack([s["upg_mask"] for s in samples]).astype(bool))
    out["terrain"] = torch.from_numpy(np.stack([s["terrain"] for s in samples]))
    if not with_labels:
        return out
    b_sizes = [1, MAX_OWN_BLD, P["eb"], P["nd"], P["st"], P["it"], P["eu"], N_PATCHES]
    b_off = np.concatenate([[0], np.cumsum(b_sizes)])
    verb = np.full((B, P["ou"]), -1, np.int64)
    tgt = np.full((B, P["ou"]), -1, np.int64)
    for i, s in enumerate(samples):
        n = len(s["ou"])
        if not n:
            continue
        verb[i, :n] = s["verb"]
        t = s["tgt"].astype(np.int64)
        ok = t >= 0
        if ok.any():
            s_off = _sample_offsets(s)
            g = np.searchsorted(s_off, t[ok], side="right") - 1
            tt = np.full(n, -1, np.int64)
            tt[ok] = b_off[g] + (t[ok] - s_off[g])
            tgt[i, :n] = tt
    out["verb"] = torch.from_numpy(verb)
    out["tgt"] = torch.from_numpy(tgt)
    out["toggles"] = torch.from_numpy(np.stack([s["toggles"] for s in samples]).astype(np.int64))
    out["upgrade"] = torch.from_numpy(np.asarray([s["upgrade"] for s in samples], np.int64))
    if "value" in samples[0]:
        out["value_t"] = torch.from_numpy(np.asarray([s["value"] for s in samples], np.float32))
    return out


def to_device(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


# ---------------------------------------------------------------------------
PLACEMENT_REWARD = (1.0, 0.25, 0.05, -0.1, -0.2, -0.3, -0.4, -0.5)


class DemoSet:
    """All demo episodes of one or more directories, held in RAM."""

    def __init__(self, dirs, gamma=0.9995, max_files=None, file_filter=None):
        files = []
        for d in dirs.split(",") if isinstance(dirs, str) else dirs:
            files += sorted(f for f in glob.glob(os.path.join(d, "*.npz"))
                            if not f.endswith(".tmp.npz"))
        if file_filter is not None:
            files = [f for f in files if file_filter(f)]
        if max_files:
            files = files[:max_files]
        self.files = files
        self.eps = []
        index = []
        for fi, f in enumerate(files):
            with np.load(f) as z:
                ep = {k: z[k] for k in z.files}
            T = len(ep["tick"])
            for k in RAGGED:
                ep[k + "_off"] = np.concatenate([[0], np.cumsum(ep[k + "_len"])]).astype(np.int64)
            ep["unit_off"] = ep["ou_off"]
            rank = int(ep["placement"][int(ep["seat"][0])])
            r = PLACEMENT_REWARD[min(max(rank, 1), 8) - 1]
            ep["value"] = (r * gamma ** (T - 1 - np.arange(T))).astype(np.float32)
            self.eps.append(ep)
            index.append(np.stack([np.full(T, fi), np.arange(T)], 1))
        self.index = np.concatenate(index, 0) if index else np.zeros((0, 2), np.int64)

    def __len__(self):
        return len(self.index)

    def sample(self, fi, t):
        ep = self.eps[fi]
        s = {}
        for k in RAGGED:
            a, b = ep[k + "_off"][t], ep[k + "_off"][t + 1]
            s[k] = ep[k][a:b]
        a, b = ep["unit_off"][t], ep["unit_off"][t + 1]
        s["verb"] = ep["verb"][a:b]
        s["tgt"] = ep["tgt"][a:b]
        s["ob"] = ep["ob"][t]
        s["gl"] = ep["gl"][t]
        s["upg_mask"] = ep["upg_mask"][t]
        s["toggles"] = ep["toggles"][t]
        s["upgrade"] = ep["upgrade"][t]
        s["terrain"] = ep["terrain"]
        s["value"] = ep["value"][t]
        return s

    def batch(self, idx):
        return collate([self.sample(int(fi), int(t)) for fi, t in self.index[idx]])


class BatchDataset(torch.utils.data.Dataset):
    """Each item is one whole collated batch (random steps), for a DataLoader with workers."""

    def __init__(self, demo: DemoSet, batch_size: int, n_batches: int, seed: int = 0):
        self.demo, self.bs, self.n, self.seed = demo, batch_size, n_batches, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        idx = rng.integers(0, len(self.demo), self.bs)
        return self.demo.batch(idx)
