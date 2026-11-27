"""Entity-transformer policy/value network.

Input: a padded batch (pr.batch.collate) of stage-1 observations. Stage-2 features
(normalisation, one-hots, terrain lookups, pairwise unit/enemy/node features and
the spatial planes) are computed here on the GPU so stored demos stay compact and
train/serve share one code path.

Sequence: [global, home, own_bld(8), enemy_bld(Peb), node(Pnd), star(Pst), item(Pit),
           enemy_unit(Peu), patch(64), own_unit(Pou)]
Pointer targets are the contiguous slice home .. patch (flat target index t is
sequence position 1 + t), matching features.Obs's flat target order.

Heads:
  per own unit : verb (KEEP / attack-move / move / attack / kite), then a pointer over
                 targets conditioned on the verb (query = W_q h_u + E[verb])
  per own bld  : spawn toggle as [keep, flip] relative to the current spawn state
  upgrade      : one categorical over {none} + 8 building slots x 6 upgrade types
  value        : scalar
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (WORLD, N_VERBS, V_KEEP, V_AM, V_MV, V_AT, V_KT, N_PATCHES, PATCH_GRID,
                     PLANE, MAX_PLAYERS, MAX_OWN_BLD, N_UPGRADE_ACTIONS, MILITARY_KINDS,
                     TG_ENEMY_BLD, TG_STAR, TG_ENEMY_UNIT)

NEG = -1e4


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.0


def _onehot(x, n):
    return F.one_hot(x.long().clamp(0, n - 1), n).to(torch.float32)


class Block(nn.Module):
    def __init__(self, d, h, ffn_mult, dropout):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
        self.drop = dropout

    def forward(self, x, attn_mask):
        B, S, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, S, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, S, D))
        return x + self.ff(self.n2(x))


def _mlp(i, d, o):
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, o))


# stage-2 feature widths
F_OU, F_EU, F_OB, F_EB, F_ND, F_ST, F_IT, F_HOME, F_GL = 48, 33, 33, 29, 30, 12, 10, 7, 47
FEATURE_VERSION = 2   # v2: SDK 0.8.3 fields (server has_order/attacking, fogged nodes, hand)
UPG_BASE_COST = (150.0, 200.0, 200.0, 250.0, 100.0, 500.0)
N_PLANES = 17


class PachinkoNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.emb = nn.ModuleDict({
            "gl": _mlp(F_GL, d, d), "home": _mlp(F_HOME, d, d), "ob": _mlp(F_OB, d, d),
            "eb": _mlp(F_EB, d, d), "nd": _mlp(F_ND, d, d), "st": _mlp(F_ST, d, d),
            "it": _mlp(F_IT, d, d), "eu": _mlp(F_EU, d, d), "ou": _mlp(F_OU, d, d),
        })
        self.type_emb = nn.Embedding(10, d)
        self.patch_pos = nn.Parameter(torch.zeros(N_PATCHES, d))
        self.cnn = nn.Sequential(
            nn.Conv2d(N_PLANES, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GELU(),   # 16x16
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.GELU(),  # 8x8
            nn.Conv2d(128, d, 1),
        )
        self.blocks = nn.ModuleList([Block(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout)
                                     for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(d)
        self.verb_head = _mlp(d, d, N_VERBS)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.verb_q = nn.Embedding(N_VERBS, d)
        self.toggle_head = _mlp(d, d, 2)
        self.upg_head = _mlp(d, d, 6)
        self.upg_none = _mlp(d, d, 1)
        self.value_head = _mlp(2 * d, d, 1)
        nn.init.normal_(self.patch_pos, std=0.02)

    # ------------------------------------------------------------------ features
    @staticmethod
    def _terrain_at(terrain, xy):
        """terrain (B,H,W) uint8, xy (B,N,2) world -> (B,N) codes."""
        B, H, W = terrain.shape
        gx = (xy[..., 0] / WORLD * W).long().clamp(0, W - 1)
        gy = (xy[..., 1] / WORLD * H).long().clamp(0, H - 1)
        flat = terrain.reshape(B, H * W)
        return torch.gather(flat, 1, (gy * W + gx)).long()

    def features(self, b):
        """Stage-2: padded raw batch -> per-group feature tensors + masks + planes."""
        dev = b["ou"].device
        f32 = torch.float32
        hx, hy = b["gl"][:, 5:6], b["gl"][:, 6:7]                 # home (B,1)
        home = torch.stack([hx, hy], -1)                         # (B,1,2)
        terrain = b["terrain"]

        def pos_feats(xy):
            p = xy / WORLD
            rel = (xy - home) / WORLD
            dist = rel.norm(dim=-1, keepdim=True)
            return torch.cat([p, rel, dist], -1)                 # 5

        # float16 storage can overflow (order ages in 60-min games) -> sanitise
        ou = torch.nan_to_num(b["ou"].to(f32), nan=0.0, posinf=6e4, neginf=-6e4)
        eu = torch.nan_to_num(b["eu"].to(f32), nan=0.0, posinf=6e4, neginf=-6e4)
        m_ou, m_eu = b["ou_mask"], b["eu_mask"]
        ou_xy, eu_xy = ou[..., 0:2], eu[..., 0:2]
        # pairwise own-unit x enemy-unit distances (B,U,E)
        dmat = torch.cdist(ou_xy, eu_xy) if eu.shape[1] > 0 else None
        big = torch.full_like(dmat, 1e6) if dmat is not None else None
        if dmat is not None:
            dm = torch.where(m_eu[:, None, :], dmat, big)
            near_d, near_j = dm.min(-1)                              # (B,U)
            near_type = torch.gather(eu[..., 2], 1, near_j.clamp(min=0))
            near_xy = torch.gather(eu_xy, 1, near_j.clamp(min=0)[..., None].expand(-1, -1, 2))
            n_en_150 = ((dm < 150).to(f32)).sum(-1)
            de = torch.where(m_ou[:, :, None], dmat, big)
            eu_near_own, _ = de.min(1)                               # (B,E)
            n_own_150_e = ((de < 150).to(f32)).sum(1)
        else:
            B, U = ou.shape[:2]
            near_d = torch.full((B, U), 1e6, device=dev)
            near_type = torch.zeros(B, U, device=dev)
            near_xy = ou_xy
            n_en_150 = torch.zeros(B, U, device=dev)
            eu_near_own = torch.zeros(eu.shape[:2], device=dev)
            n_own_150_e = torch.zeros(eu.shape[:2], device=dev)
        has_en = (near_d < 1e5).to(f32)[..., None]
        near_d = near_d.clamp(max=WORLD)

        # ---- own units ----
        o_verb = ou[..., 6]
        o_t = ou[..., 7:9]
        has_order = (o_verb > 0).to(f32)[..., None]
        o_rel = (o_t - ou_xy) / WORLD * has_order
        f_ou = torch.cat([
            pos_feats(ou_xy),                                        # 5
            _onehot(ou[..., 2], 3),                                  # 3
            (ou[..., 3] / ou[..., 4].clamp(min=1))[..., None],       # 1
            (ou[..., 4] / 150.0)[..., None],                         # 1
            torch.sin(ou[..., 5:6]), torch.cos(ou[..., 5:6]),        # 2
            _onehot(self._terrain_at(terrain, ou_xy), 4),            # 4
            _onehot(o_verb, N_VERBS),                                # 5
            o_rel, o_rel.norm(dim=-1, keepdim=True),                 # 3
            (torch.log1p(ou[..., 9].clamp(min=0)) / 10.0)[..., None] * has_order,  # 1
            _onehot(ou[..., 10] + 1, 9) * has_order,                 # 9 (group -1..7)
            ou[..., 11:12] * has_order,                              # 1
            (near_d / WORLD)[..., None], has_en,                     # 2
            _onehot(near_type, 3) * has_en,                          # 3
            (near_xy - ou_xy) / 200.0 * has_en,                      # 2
            (n_en_150 / 10.0)[..., None],                            # 1
            (self._terrain_at(terrain, o_t) == 1).to(f32)[..., None] * has_order,  # 1 target on hill
            ((ou[..., 3] < ou[..., 4]).to(f32))[..., None],          # 1 damaged
            ((o_verb == V_KT).to(f32))[..., None],                   # 1
            ou[..., 12:14],                                          # 2 has_order, attacking
        ], -1)
        # ---- enemy units ----
        scores = b["gl"][:, 9:9 + MAX_PLAYERS]                       # (B,8), -1 = no player
        owner = eu[..., 6].long().clamp(0, MAX_PLAYERS - 1)
        own_score = torch.gather(scores, 1, owner) / 400.0
        f_eu = torch.cat([
            pos_feats(eu_xy),                                        # 5
            _onehot(eu[..., 2], 3),                                  # 3
            (eu[..., 3] / eu[..., 4].clamp(min=1))[..., None],       # 1
            (eu[..., 4] / 150.0)[..., None],                         # 1
            torch.sin(eu[..., 5:6]), torch.cos(eu[..., 5:6]),        # 2
            _onehot(self._terrain_at(terrain, eu_xy), 4),            # 4
            _onehot(owner, MAX_PLAYERS),                             # 8
            own_score[..., None],                                    # 1
            (eu_near_own.clamp(max=WORLD) / WORLD)[..., None],       # 1
            (n_own_150_e / 10.0)[..., None],                         # 1
            ((eu[..., 2] != 1).to(f32))[..., None],                  # 1 melee
            eu[..., 7:8],                                            # 1 attacking
            torch.zeros_like(eu[..., :4]),                           # 4 (reserved)
        ], -1)
        # ---- own buildings ----
        ob = b["ob"].to(f32)
        ob_xy = ob[..., 2:4]
        upm = b["upg_mask"][:, 1:].reshape(-1, MAX_OWN_BLD, 6).to(f32)
        base_cost = torch.tensor(UPG_BASE_COST, device=dev)
        margin = ((b["gl"][:, 1, None, None] - base_cost * (ob[..., 7:13] + 1.0)) / 1000.0)
        margin = margin.clamp(-2.0, 5.0) * ob[..., 0:1]          # resources minus next cost
        f_ob = torch.cat([
            ob[..., 0:1], _onehot(ob[..., 1], 5), pos_feats(ob_xy),  # 1+5+5
            (ob[..., 4] / ob[..., 5].clamp(min=1))[..., None],       # 1
            ob[..., 6:7],                                            # 1 toggle
            ob[..., 7:13] / 10.0,                                    # 6 upgrades
            upm,                                                     # 6 affordable
            margin,                                                  # 6 affordability margin
            (ob[..., 1:2] <= 2).to(f32) * ob[..., 0:1],              # 1 military
            (ob[..., 1:2] == 3).to(f32) * ob[..., 0:1],              # 1 refinery
        ], -1)
        # ---- enemy buildings (visible + memory) ----
        eb = b["eb"].to(f32)
        eb_owner = eb[..., 5].long().clamp(0, MAX_PLAYERS - 1)
        f_eb = torch.cat([
            _onehot(eb[..., 0], 5), pos_feats(eb[..., 1:3]),         # 5+5
            (eb[..., 3] / eb[..., 4].clamp(min=1))[..., None],       # 1
            _onehot(eb_owner, MAX_PLAYERS),                          # 8
            eb[..., 6:7],                                            # 1 visible
            (torch.log1p(eb[..., 7].clamp(min=0)) / 10.0)[..., None],  # 1 age
            (torch.gather(scores, 1, eb_owner) / 400.0)[..., None],  # 1
            ((eb[..., 0] <= 2).to(f32))[..., None],                  # 1 military
            torch.zeros_like(eb[..., :6]),                           # 6 reserved
        ], -1)
        # ---- nodes ----
        nd = b["nd"].to(f32)
        nd_xy = nd[..., 0:2]
        slot = b["gl"][:, 2:3]
        ctrl = nd[..., 3]
        c_own = (ctrl == slot).to(f32)
        c_neu = (ctrl < 0).to(f32)
        c_en = 1.0 - c_own - c_neu
        dn = torch.cdist(nd_xy, ou_xy)
        dn = torch.where(m_ou[:, None, :], dn, torch.full_like(dn, 1e6))
        own_in = (dn < 120).to(f32).sum(-1)
        own_near = dn.min(-1).values.clamp(max=WORLD) if dn.shape[-1] else torch.zeros_like(c_own)
        if eu.shape[1] > 0:
            de2 = torch.cdist(nd_xy, eu_xy)
            de2 = torch.where(m_eu[:, None, :], de2, torch.full_like(de2, 1e6))
            en_in = (de2 < 120).to(f32).sum(-1)
        else:
            en_in = torch.zeros_like(c_own)
        f_nd = torch.cat([
            pos_feats(nd_xy), (nd[..., 2] / 2.0)[..., None],         # 5+1
            torch.stack([c_own, c_neu, c_en], -1),                   # 3
            _onehot(ctrl + 1, MAX_PLAYERS + 1),                      # 9
            nd[..., 4:5],                                            # 1 contested
            (own_in / 10.0)[..., None], (en_in / 10.0)[..., None],   # 2
            (own_near / WORLD)[..., None],                           # 1
            _onehot(self._terrain_at(terrain, nd_xy), 4),            # 4
            ((own_in > 0) & (c_own < 1)).to(f32)[..., None],         # 1 capturing
            ((en_in > 0) & (c_own > 0)).to(f32)[..., None],          # 1 threatened
            nd[..., 5:6],                                            # 1 visible now
            (torch.log1p(nd[..., 6].clamp(min=0)) / 10.0)[..., None],  # 1 age of control info
        ], -1)
        # ---- stars / items ----
        st = b["st"].to(f32)
        f_st = torch.cat([pos_feats(st[..., 0:2]),
                          (st[..., 2] / st[..., 3].clamp(min=1))[..., None],
                          (st[..., 3] / 2000.0)[..., None], _onehot(st[..., 4], 3),
                          torch.zeros_like(st[..., :2])], -1)        # 5+1+1+3+2
        it = b["it"].to(f32)
        f_it = torch.cat([pos_feats(it[..., 0:2]), _onehot(it[..., 2], 4),
                          torch.zeros_like(it[..., :1])], -1)        # 5+4+1
        # ---- home ----
        dh = (ou_xy - home).norm(dim=-1)
        own_home = ((dh < 300) & m_ou).to(f32).sum(-1, keepdim=True)
        if eu.shape[1] > 0:
            deh = (eu_xy - home).norm(dim=-1)
            en_home = ((deh < 400) & m_eu).to(f32).sum(-1, keepdim=True)
        else:
            en_home = torch.zeros_like(own_home)
        f_home = torch.cat([home[:, 0] / WORLD, own_home / 50.0, en_home / 20.0,
                            ob[..., 0].sum(-1, keepdim=True) / 8.0,
                            (ob[..., 0] * (ob[..., 1] <= 2).to(f32)).sum(-1, keepdim=True) / 3.0,
                            torch.zeros_like(own_home)], -1)[:, None, :]   # 2+5 = 7
        # ---- global ----
        gl = b["gl"].to(f32)
        my_score = torch.gather(scores, 1, slot.long().clamp(0, MAX_PLAYERS - 1))
        sc_sorted, _ = torch.sort(scores, dim=1, descending=True)
        n_players = (scores >= 0).to(f32).sum(-1, keepdim=True)
        better = ((scores > my_score) & (scores >= 0)).to(f32).sum(-1, keepdim=True)
        t_cnt = torch.stack([((ou[..., 2] == k) & m_ou).to(f32).sum(-1) for k in range(3)], -1)
        e_cnt = torch.stack([((eu[..., 2] == k) & m_eu).to(f32).sum(-1) for k in range(3)], -1)
        mining = (ob[..., 11] * (ob[..., 1] == 3).to(f32)).sum(-1, keepdim=True)
        f_gl = torch.cat([
            (gl[:, 0:1] / 21600.0).clamp(max=4.0), gl[:, 0:1] / 86400.0,
            ((gl[:, 17:18] - gl[:, 0:1]) / 21600.0).clamp(0.0, 4.0),       # time left to cap
            gl[:, 17:18] / 86400.0,
            (gl[:, 1:2] / 1000.0).clamp(max=10.0),
            torch.log1p(gl[:, 1:2].clamp(min=0)) / 8.0,
            my_score / 400.0, sc_sorted.clamp(min=0) / 400.0,              # 1 + 8
            better / 8.0, n_players / 8.0, gl[:, 3:4] / 8.0,
            gl[:, 4:5] / 10.0,
            t_cnt / 100.0, e_cnt / 100.0,                                  # 3 + 3
            c_own.sum(-1, keepdim=True) / 20.0, c_en.sum(-1, keepdim=True) / 20.0,
            c_neu.sum(-1, keepdim=True) / 20.0,
            (c_own * nd[..., 2]).sum(-1, keepdim=True) / 20.0,
            mining / 10.0,
            (gl[:, 7:9] / WORLD),                                          # spawn 2
            gl[:, 18:33] / 3.0,                                            # hand 15
        ], -1)
        # ---- planes ----
        planes = self._planes(b, terrain, ou, eu, ob, eb, nd, st, it, c_own, c_neu, c_en)
        return dict(gl=f_gl[:, None, :], home=f_home, ob=f_ob, eb=f_eb, nd=f_nd, st=f_st,
                    it=f_it, eu=f_eu, ou=f_ou, planes=planes)

    def _planes(self, b, terrain, ou, eu, ob, eb, nd, st, it, c_own, c_neu, c_en):
        B = terrain.shape[0]
        dev = terrain.device
        S = PLANE
        t1h = F.one_hot(terrain.long().clamp(0, 3), 4).permute(0, 3, 1, 2).to(torch.float32)
        tpl = F.adaptive_avg_pool2d(t1h, S)                           # (B,4,S,S)
        cnt = torch.zeros(B, 13, S * S, device=dev)

        def stamp(ch, xy, w):
            gx = (xy[..., 0] / WORLD * S).long().clamp(0, S - 1)
            gy = (xy[..., 1] / WORLD * S).long().clamp(0, S - 1)
            cnt[:, ch].scatter_add_(1, gy * S + gx, w)

        f = torch.float32
        for k in range(3):
            stamp(k, ou[..., 0:2], ((ou[..., 2] == k) & b["ou_mask"]).to(f))
            stamp(3 + k, eu[..., 0:2], ((eu[..., 2] == k) & b["eu_mask"]).to(f))
        stamp(6, ob[..., 2:4], ob[..., 0])
        stamp(7, eb[..., 1:3], b["eb_mask"].to(f))
        rich = nd[..., 2] * b["nd_mask"].to(f)
        stamp(8, nd[..., 0:2], rich * c_own)
        stamp(9, nd[..., 0:2], rich * c_neu)
        stamp(10, nd[..., 0:2], rich * c_en)
        stamp(11, st[..., 0:2], b["st_mask"].to(f))
        stamp(12, it[..., 0:2], b["it_mask"].to(f))
        return torch.cat([tpl, torch.log1p(cnt.view(B, 13, S, S))], 1)

    # ------------------------------------------------------------------ forward
    def forward(self, b):
        feats = self.features(b)
        dt = next(self.parameters()).dtype
        B = b["ou"].shape[0]
        dev = b["ou"].device
        toks, masks = [], []
        order = ["gl", "home", "ob", "eb", "nd", "st", "it", "eu"]
        ones = lambda n: torch.ones(B, n, dtype=torch.bool, device=dev)
        mask_of = {"gl": ones(1), "home": ones(1), "ob": b["ob"][..., 0] > 0,
                   "eb": b["eb_mask"], "nd": b["nd_mask"], "st": b["st_mask"],
                   "it": b["it_mask"], "eu": b["eu_mask"]}
        for ti, k in enumerate(order):
            toks.append(self.emb[k](feats[k]) + self.type_emb.weight[ti])
            masks.append(mask_of[k])
        patches = self.cnn(feats["planes"]).flatten(2).transpose(1, 2)    # (B,64,d)
        toks.append(patches + self.patch_pos + self.type_emb.weight[8])
        masks.append(ones(N_PATCHES))
        toks.append(self.emb["ou"](feats["ou"]) + self.type_emb.weight[9])
        masks.append(b["ou_mask"])
        x = torch.cat(toks, 1)
        key_mask = torch.cat(masks, 1)
        attn = key_mask[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, attn)
        x = self.norm(x)

        n_ob = MAX_OWN_BLD
        sizes = [1, 1, n_ob, b["eb"].shape[1], b["nd"].shape[1], b["st"].shape[1],
                 b["it"].shape[1], b["eu"].shape[1], N_PATCHES]
        t0 = 1
        t1 = t0 + sum(sizes[1:])
        h_gl = x[:, 0]
        h_tgt = x[:, t0:t1]                                   # (B,T,d)
        tgt_mask = key_mask[:, t0:t1]
        h_ob = x[:, 2:2 + n_ob]
        h_ou = x[:, t1:]
        pooled = (x * key_mask[..., None]).sum(1) / key_mask.sum(1, keepdim=True)
        out = dict(h_ou=h_ou, h_tgt=h_tgt, tgt_mask=tgt_mask, h_ob=h_ob, h_gl=h_gl,
                   group_sizes=sizes[1:])
        out["verb_logits"] = self.verb_head(h_ou).float()
        out["tgt_k"] = self.ptr_k(h_tgt)
        out["toggle_logits"] = self.toggle_head(h_ob).float()
        upg = torch.cat([self.upg_none(h_gl), self.upg_head(h_ob).flatten(1)], 1).float()
        out["upg_logits"] = upg.masked_fill(~b["upg_mask"], NEG)
        out["value"] = self.value_head(torch.cat([h_gl, pooled], -1)).squeeze(-1).float()
        out["verb_mask"] = self.verb_mask(b, sizes[1:], tgt_mask)
        out["at_tgt_mask"] = self.at_target_mask(b, sizes[1:], tgt_mask)
        return out

    def verb_mask(self, b, sizes, tgt_mask):
        B, U = b["ou"].shape[:2]
        m = torch.ones(B, U, N_VERBS, dtype=torch.bool, device=b["ou"].device)
        m[..., V_KT] = b["ou"][..., 2] == 1                    # only circles kite
        at_any = self.at_target_mask(b, sizes, tgt_mask).any(-1)  # (B,)
        m[..., V_AT] = at_any[:, None]
        return m

    def at_target_mask(self, b, sizes, tgt_mask):
        """Targets an attack-by-id may point at: visible enemy buildings, stars, enemy units."""
        offs = [0]
        for s in sizes:
            offs.append(offs[-1] + s)
        m = torch.zeros_like(tgt_mask)
        eb0, eb1 = offs[TG_ENEMY_BLD], offs[TG_ENEMY_BLD + 1]
        m[:, eb0:eb1] = tgt_mask[:, eb0:eb1] & (b["eb"][..., 6] > 0)
        m[:, offs[TG_STAR]:offs[TG_STAR + 1]] = tgt_mask[:, offs[TG_STAR]:offs[TG_STAR + 1]]
        m[:, offs[TG_ENEMY_UNIT]:offs[TG_ENEMY_UNIT + 1]] = \
            tgt_mask[:, offs[TG_ENEMY_UNIT]:offs[TG_ENEMY_UNIT + 1]]
        return m

    def pointer_logits(self, out, verbs):
        """verbs (B,U) long -> (B,U,T) target logits for those verbs (masked)."""
        h = out["h_ou"]
        q = self.ptr_q(h.to(self.ptr_q.weight.dtype)) + self.verb_q(verbs.clamp(min=0))
        if torch.is_autocast_enabled():
            logits = torch.einsum("bud,btd->but", q, out["tgt_k"]).float()
        else:
            logits = torch.einsum("bud,btd->but", q.float(), out["tgt_k"].float())
        logits = logits / math.sqrt(q.shape[-1])
        mask = out["tgt_mask"][:, None, :].expand_as(logits)
        at = (verbs == V_AT)[..., None]
        mask = torch.where(at, out["at_tgt_mask"][:, None, :].expand_as(logits), mask)
        return logits.masked_fill(~mask, NEG)


def param_count(m):
    return sum(p.numel() for p in m.parameters())
