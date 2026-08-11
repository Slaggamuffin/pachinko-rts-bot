"""End-to-end policy/value network.

Encoder: per-group entity embeddings -> transformer over the 920-token entity
sequence (512 own units + 256 collapsed owner-tagged enemies + 8 own / 64
collapsed enemy buildings + 32 nodes + 16 stars + 32 items), plus a small CNN
over spatial planes and an MLP over globals, fused into a core vector.

Action heads (all factored, sampled independently given the encoder):
  per own-unit slot i (512):
      type      : 5-way  (skip / move / attack_move / halt / attack_unit)
      cx, cy    : G-way each, factored target cell (cell = cy*G + cx) for
                  move/attack_move — factored so G can be large (fine micro)
      pointer   : 256-way over the collapsed enemy-unit table for attack_unit
  per own-building slot j (8):
      toggle    : 3-way  (no-op / on / off)
      upgrade   : 6-way  (none + 5 gym upgrades), masked by building kind
Dead/padded slots are masked out of the joint log-prob and entropy.

The joint log-prob of a decision is the sum over valid slots of the type
log-prob, plus the cell log-prob where type chose a targeted move, plus the
pointer log-prob where type chose attack_unit (conditional factorization).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .obs import (GROUPS, SEQ_LEN, OWN_UNIT_OFS, ENEMY_UNIT_OFS, OWN_BLD_OFS,
                  MAX_UNITS, MAX_ENEMY, MAX_BLD, N_PLANES, GLOBAL_DIM)

NEG_INF = -1e9
N_UNIT_ACTIONS = 5
A_MOVE, A_ATTACK_MOVE, A_ATTACK_UNIT = 1, 2, 4
N_TOGGLE = 3          # 0=no-op, 1=on, 2=off  (env encodes off as -1)
N_UPGRADE = 6


def masked_categorical(logits, mask=None):
    if mask is not None:
        logits = logits.masked_fill(~mask, NEG_INF)
    return torch.distributions.Categorical(logits=logits)


class Block(nn.Module):
    """Pre-norm transformer block on F.scaled_dot_product_attention so the
    memory-efficient kernel is used even in training (nn.TransformerEncoder
    falls back to math attention when given a padding mask under grad — the
    608-token sequence would need gigabytes per layer)."""

    def __init__(self, d, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))

    def forward(self, x, keep):          # keep: (M, 1, 1, S) bool, True=attend
        M, S, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q, k, v = (t.view(M, S, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        x = x + self.proj(a.transpose(1, 2).reshape(M, S, d))
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.embed = nn.ModuleDict({
            key: nn.Linear(dim, d) for key, _, dim in GROUPS
        })
        self.type_emb = nn.Embedding(len(GROUPS), d)
        self.blocks = nn.ModuleList(
            [Block(d, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.cnn = nn.Sequential(
            nn.Conv2d(N_PLANES, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * (cfg.plane_size // 8) ** 2, d), nn.ReLU(),
        )
        self.glob = nn.Sequential(nn.Linear(GLOBAL_DIM, d), nn.ReLU())
        self.core = nn.Sequential(
            nn.Linear(3 * d, cfg.d_core), nn.ReLU(),
            nn.Linear(cfg.d_core, cfg.d_core), nn.ReLU(),
        )

    def forward(self, batch):
        toks, masks = [], []
        for gi, (key, n, dim) in enumerate(GROUPS):
            t = self.embed[key](batch[key]) + self.type_emb.weight[gi]
            toks.append(t)
            masks.append(batch[key + "_mask"])
        seq = torch.cat(toks, dim=1)                     # (M, 608, d)
        mask = torch.cat(masks, dim=1)                   # (M, 608) True=real
        # every query must have >=1 attendable key or SDPA yields NaNs
        keep = mask.clone()
        keep[:, OWN_BLD_OFS] = True
        keep = keep[:, None, None, :]                    # (M,1,1,S)
        h = seq
        for blk in self.blocks:
            h = blk(h, keep)
        pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        core = self.core(torch.cat(
            [pooled, self.cnn(batch["planes"]), self.glob(batch["globals"])], dim=1))
        return h, core, mask


class Policy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, G = cfg.d_model, cfg.target_grid
        self.encoder = Encoder(cfg)
        self.unit_in = nn.Linear(d + cfg.d_core, d)
        self.unit_type = nn.Linear(d, N_UNIT_ACTIONS)
        self.unit_cx = nn.Linear(d, G)
        self.unit_cy = nn.Linear(d, G)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.bld_in = nn.Linear(d + cfg.d_core, d)
        self.bld_toggle = nn.Linear(d, N_TOGGLE)
        self.bld_upgrade = nn.Linear(d, N_UPGRADE)
        self.value = nn.Sequential(
            nn.Linear(cfg.d_core, 256), nn.ReLU(), nn.Linear(256, 1))

    def _heads(self, batch):
        h, core, _ = self.encoder(batch)
        M = h.shape[0]
        own_u = h[:, OWN_UNIT_OFS:OWN_UNIT_OFS + MAX_UNITS]          # (M,512,d)
        enemy_u = h[:, ENEMY_UNIT_OFS:ENEMY_UNIT_OFS + MAX_ENEMY]    # (M,256,d)
        own_b = h[:, OWN_BLD_OFS:OWN_BLD_OFS + MAX_BLD]              # (M,8,d)
        cexp = core.unsqueeze(1)

        hu = F.relu(self.unit_in(torch.cat(
            [own_u, cexp.expand(-1, MAX_UNITS, -1)], dim=-1)))
        hb = F.relu(self.bld_in(torch.cat(
            [own_b, cexp.expand(-1, MAX_BLD, -1)], dim=-1)))

        type_logits = self.unit_type(hu)                       # (M,256,5)
        # attack_unit invalid when no enemy unit is visible
        no_enemy = ~batch["enemy_units_mask"].any(dim=1)       # (M,)
        type_mask = torch.ones_like(type_logits, dtype=torch.bool)
        type_mask[:, :, A_ATTACK_UNIT] = ~no_enemy.unsqueeze(1)

        cx_logits = self.unit_cx(hu)                           # (M,256,G)
        cy_logits = self.unit_cy(hu)                           # (M,256,G)
        d = self.cfg.d_model
        ptr_logits = torch.einsum("mud,med->mue",
                                  self.ptr_q(hu), self.ptr_k(enemy_u)) / d ** 0.5
        ptr_mask = batch["enemy_units_mask"].unsqueeze(1).expand(-1, MAX_UNITS, -1)

        toggle_logits = self.bld_toggle(hb)                    # (M,8,3)
        upg_logits = self.bld_upgrade(hb)                      # (M,8,6)
        return dict(type=(type_logits, type_mask), cx=(cx_logits, None),
                    cy=(cy_logits, None),
                    ptr=(ptr_logits, ptr_mask), toggle=(toggle_logits, None),
                    upg=(upg_logits, batch["upgrade_mask"]),
                    value=self.value(core).squeeze(-1))

    def _logp_ent(self, heads, batch, actions):
        """Joint log-prob and entropy of `actions` under the current heads,
        masked to live slots and conditionally-active sub-heads."""
        umask = batch["own_units_mask"].float()
        bmask = batch["own_buildings_mask"].float()

        G = self.cfg.target_grid
        d_type = masked_categorical(*heads["type"])
        d_cx = masked_categorical(*heads["cx"])
        d_cy = masked_categorical(*heads["cy"])
        d_ptr = masked_categorical(*heads["ptr"])
        d_tog = masked_categorical(*heads["toggle"])
        d_upg = masked_categorical(*heads["upg"])

        at = actions["unit_type"]
        cell_active = ((at == A_MOVE) | (at == A_ATTACK_MOVE)).float() * umask
        ptr_active = (at == A_ATTACK_UNIT).float() * umask
        cx = actions["unit_cell"] % G
        cy = actions["unit_cell"] // G

        logp = (
            (d_type.log_prob(at) * umask).sum(1)
            + ((d_cx.log_prob(cx) + d_cy.log_prob(cy)) * cell_active).sum(1)
            + (d_ptr.log_prob(actions["unit_ptr"]) * ptr_active).sum(1)
            + (d_tog.log_prob(actions["bld_toggle"]) * bmask).sum(1)
            + (d_upg.log_prob(actions["bld_upgrade"]) * bmask).sum(1)
        )
        # entropy normalized per live slot so it doesn't scale with army size
        slots = umask.sum(1) * 3 + bmask.sum(1) * 2
        ent = (
            (d_type.entropy() * umask).sum(1)
            + ((d_cx.entropy() + d_cy.entropy()) * cell_active).sum(1)
            + (d_ptr.entropy() * ptr_active).sum(1)
            + (d_tog.entropy() * bmask).sum(1)
            + (d_upg.entropy() * bmask).sum(1)
        ) / slots.clamp(min=1)
        return logp, ent

    @torch.no_grad()
    def act(self, batch, deterministic=False):
        heads = self._heads(batch)
        G = self.cfg.target_grid
        def pick(key):
            dist = masked_categorical(*heads[key])
            return dist.probs.argmax(-1) if deterministic else dist.sample()
        actions = {
            "unit_type": pick("type"),
            "unit_cell": pick("cy") * G + pick("cx"),
            "unit_ptr": pick("ptr"), "bld_toggle": pick("toggle"),
            "bld_upgrade": pick("upg"),
        }
        logp, _ = self._logp_ent(heads, batch, actions)
        return actions, logp, heads["value"]

    def evaluate(self, batch, actions):
        heads = self._heads(batch)
        logp, ent = self._logp_ent(heads, batch, actions)
        return logp, ent, heads["value"]
