"""Win-probability models on the dense heterogeneous region+player graph.

Node layout per frame: [0, 64) regions | [64, 69) own players | [69, 74) enemies (true or belief nodes) | 74 global.
Encoders (config `model.encoder`):
  hgt        heterogeneous graph transformer: node-type-specific Q/K/V/O + relation-specific attention
             matrices W_att^phi and priors mu^phi (Hu et al. 2020), edge-feature biases; dense masked attention.
  gatv2      edge-aware GATv2 (Brody et al. 2022) with node-type-specific projections (alternative 1).
  gps        GraphGPS-style layer: local masked attention + global full attention (alternative 2).
  gcn        homogeneous GCN over the union of all relations (ablation A-GCN).
  player_gat player-only graph (own + enemy + global, no region nodes), GATv2 attention (Xenopoulos & Silva 2021 style).
  mlp / deepsets / settransformer   non-graph neural baselines on the same player features.
A GRU over the last K frame embeddings gives the temporal model (ablation A-noTemporal: K = 1).
Heads: round win logit, 5-s own/enemy death counts (aux), per-own-player 5-s survival (local value for attribution).
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (F_PLAYER, F_ENEMY, F_REG_DYN, F_REG_STATIC, F_GLOB, N_NODES, REL)  # noqa: E402
from geometry import R_MAX  # noqa: E402

N_TYPES = 4  # region, own, enemy, global
TYPE_OF_NODE = torch.tensor([0] * R_MAX + [1] * 5 + [2] * 5 + [3])
NREL = len(REL)


class TypedLinear(nn.Module):
    """Node-type-specific linear map on the fixed node layout."""

    def __init__(self, din, dout, bias=True):
        super().__init__()
        self.lin = nn.ModuleList([nn.Linear(din, dout, bias=bias) for _ in range(N_TYPES)])
        self.slices = [slice(0, R_MAX), slice(R_MAX, R_MAX + 5), slice(R_MAX + 5, R_MAX + 10), slice(R_MAX + 10, R_MAX + 11)]

    def forward(self, x):
        return torch.cat([self.lin[k](x[:, s]) for k, s in enumerate(self.slices)], 1)


class InputEncoder(nn.Module):
    def __init__(self, d, n_place=128):
        super().__init__()
        self.place = nn.Embedding(n_place, 16)
        self.reg = nn.Sequential(nn.Linear(F_REG_STATIC + F_REG_DYN + 16, d), nn.GELU(), nn.Linear(d, d))
        self.own = nn.Sequential(nn.Linear(F_PLAYER, d), nn.GELU(), nn.Linear(d, d))
        self.en = nn.Sequential(nn.Linear(F_ENEMY, d), nn.GELU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(F_GLOB, d), nn.GELU(), nn.Linear(d, d))
        self.slot = nn.Parameter(torch.zeros(10, d))

    def forward(self, g):
        xr = self.reg(torch.cat([g["xr"], self.place(g["place"])], -1))
        xo = self.own(g["xo"]) + self.slot[:5]; xe = self.en(g["xe"]) + self.slot[5:]
        return torch.cat([xr, xo, xe, self.glob(g["xg"])[:, None]], 1)


class RelBias(nn.Module):
    """Per-head additive attention bias from relation masks + relation edge features."""

    def __init__(self, heads):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(heads, NREL)); self.w = nn.Parameter(torch.zeros(heads, NREL))

    def forward(self, M, Fe):
        Mf = M.to(self.b.dtype)
        bias = torch.einsum("brnm,hr->bhnm", Mf, self.b) + torch.einsum("brnm,hr->bhnm", Mf * Fe.to(self.b.dtype), self.w)
        any_edge = M.any(1)[:, None]
        return bias.masked_fill(~any_edge, float("-inf"))


class HGTLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = TypedLinear(d, d), TypedLinear(d, d), TypedLinear(d, d), TypedLinear(d, d)
        self.w_att = nn.Parameter(torch.eye(self.dh).repeat(NREL, heads, 1, 1))   # [rel, h, dh, dh]
        self.mu = nn.Parameter(torch.ones(NREL, heads))
        self.rb = RelBias(heads)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d)) for _ in range(N_TYPES)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, M, Fe):
        B, N, d = x.shape
        hx = self.n1(x)
        q = self.q(hx).view(B, N, self.h, self.dh).transpose(1, 2)            # [B,h,N,dh]
        k = self.k(hx).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(hx).view(B, N, self.h, self.dh).transpose(1, 2)
        kr = torch.einsum("bhmd,rhde->brhme", k, self.w_att.to(k.dtype))        # relation-specific keys
        logit = torch.einsum("bhnd,brhmd->brhnm", q, kr) / math.sqrt(self.dh)
        Mf = M[:, :, None].to(logit.dtype)                                      # [B,rel,1,N,N]
        logit = (logit * self.mu.to(logit.dtype)[None, :, :, None, None] * Mf).sum(1)
        logit = logit + self.rb(M, Fe).to(logit.dtype)
        att = torch.softmax(logit.float(), -1).to(v.dtype)
        att = torch.nan_to_num(att)
        out = (self.drop(att) @ v).transpose(1, 2).reshape(B, N, d)
        x = x + self.drop(self.o(out))
        hx = self.n2(x)
        sl = self.q.slices
        x = x + torch.cat([self.ff[t](hx[:, s]) for t, s in enumerate(sl)], 1)
        return x, att


class GATv2Layer(nn.Module):
    """Dense edge-aware GATv2 attention with type-specific source/target projections."""

    def __init__(self, d, heads, dropout, att_dim=16):
        super().__init__()
        self.h, self.dh, self.da = heads, d // heads, att_dim
        self.ws, self.wt = TypedLinear(d, heads * att_dim), TypedLinear(d, heads * att_dim)
        self.a = nn.Parameter(torch.randn(heads, att_dim) / math.sqrt(att_dim))
        self.we = nn.Parameter(torch.zeros(NREL, heads, att_dim))
        self.v = TypedLinear(d, d); self.o = nn.Linear(d, d)
        self.rb = RelBias(heads)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, M, Fe):
        B, N, d = x.shape
        hx = self.n1(x)
        s = self.ws(hx).view(B, N, self.h, self.da); t = self.wt(hx).view(B, N, self.h, self.da)
        e = torch.einsum("brnm,rha->bnmha", (M.to(x.dtype) * Fe.to(x.dtype)), self.we.to(x.dtype))
        z = Fn.leaky_relu(t[:, :, None] + s[:, None, :] + e, 0.2)          # [B,N(target),N(source),h,a]
        logit = torch.einsum("bnmha,ha->bhnm", z, self.a.to(z.dtype)) + self.rb(M, Fe).to(z.dtype)
        att = torch.nan_to_num(torch.softmax(logit.float(), -1)).to(x.dtype)
        v = self.v(hx).view(B, N, self.h, self.dh).transpose(1, 2)
        out = (self.drop(att) @ v).transpose(1, 2).reshape(B, N, d)
        x = x + self.drop(self.o(out))
        return x + self.ff(self.n2(x)), att


class GPSLayer(nn.Module):
    """Local masked attention (relation biases) + global attention, summed (GraphGPS)."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.local = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.glob = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.rb = RelBias(heads)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x, M, Fe):
        B, N, d = x.shape
        hx = self.n1(x)
        bias = self.rb(M, Fe).to(hx.dtype).reshape(B * self.h, N, N)
        lo, att = self.local(hx, hx, hx, attn_mask=bias, need_weights=True, average_attn_weights=False)
        go, _ = self.glob(hx, hx, hx, need_weights=False)
        x = x + torch.nan_to_num(lo) + go
        return x + self.ff(self.n2(x)), att


class GCNLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.lin = nn.Linear(d, d); self.n = nn.LayerNorm(d); self.drop = nn.Dropout(dropout)

    def forward(self, x, M, Fe):
        A = M.any(1).to(x.dtype)                                            # union of relations (+ self loops)
        deg = A.sum(-1).clamp(min=1)
        An = A / deg.sqrt()[..., :, None] / deg.sqrt()[..., None, :]
        return x + self.drop(Fn.gelu(self.lin(An @ self.n(x)))), An[:, None]


ENCODERS = {"hgt": HGTLayer, "gatv2": GATv2Layer, "gps": GPSLayer, "gcn": GCNLayer, "player_gat": GATv2Layer}


class GraphWP(nn.Module):
    def __init__(self, encoder="hgt", d=128, heads=4, layers=3, dropout=0.1, temporal=True):
        super().__init__()
        self.encoder = encoder
        self.inp = InputEncoder(d)
        Layer = ENCODERS[encoder]
        self.layers = nn.ModuleList([Layer(d, heads, dropout) for _ in range(layers)])
        self.pool_q = nn.Linear(d, 1)
        self.readout = nn.Sequential(nn.Linear(4 * d, d), nn.GELU())
        self.temporal = temporal
        self.gru = nn.GRU(d, d, batch_first=True) if temporal else None
        self.win = nn.Linear(d, 1)
        self.aux = nn.Linear(d, 2)          # expected own / enemy deaths in next 5 s
        self.surv = nn.Linear(2 * d, 1)     # per own player survival in next 5 s
        self.proj = nn.Linear(d, d)         # student->teacher hidden alignment (KD)

    def encode_frame(self, g, M, Fe, return_att=False):
        x = self.inp(g)
        if self.encoder == "player_gat":    # drop region nodes entirely
            keep = torch.zeros(M.shape[-1], dtype=torch.bool, device=M.device); keep[R_MAX:] = True
            diag = M[:, REL.index("self")].clone()
            M = M & keep[None, None, :, None] & keep[None, None, None, :]
            M[:, REL.index("self")] = diag        # keep self-loops: a fully masked attention row gives NaN gradients
        atts = []
        for lyr in self.layers:
            x, att = lyr(x, M, Fe)
            if return_att: atts.append(att)
        R = R_MAX
        reg_valid = g["reg_valid"] & (self.encoder != "player_gat")
        oa, ea = g["o_alive"].to(x.dtype), g["e_alive"].to(x.dtype)
        own = (x[:, R:R + 5] * oa[..., None]).sum(1) / oa.sum(1, keepdim=True).clamp(min=1)
        en = (x[:, R + 5:R + 10] * ea[..., None]).sum(1) / ea.sum(1, keepdim=True).clamp(min=1)
        w = self.pool_q(x[:, :R]).squeeze(-1).float().masked_fill(~reg_valid, -1e4)
        w = torch.softmax(w, -1).to(x.dtype) * reg_valid.to(x.dtype)
        reg = (w[..., None] * x[:, :R]).sum(1)
        e = self.readout(torch.cat([x[:, -1], own, en, reg], -1))
        return e, x, atts

    def forward(self, frames, return_nodes=False):
        """frames: list (oldest..newest) of (g, M, Fe). Returns dict of outputs."""
        embs = []; last_nodes = None; atts = None
        for i, (g, M, Fe) in enumerate(frames):
            e, x, a = self.encode_frame(g, M, Fe, return_att=return_nodes and i == len(frames) - 1)
            embs.append(e); last_nodes = x; atts = a
        if self.temporal and len(embs) > 1:
            h, _ = self.gru(torch.stack(embs, 1).float())
            h = h[:, -1].to(embs[-1].dtype)
        else:
            h = embs[-1]
        R = R_MAX
        own_nodes = last_nodes[:, R:R + 5]
        out = {"logit": self.win(h).squeeze(-1), "aux": self.aux(h), "h": h,
               "surv": self.surv(torch.cat([own_nodes, h[:, None].expand(-1, 5, -1)], -1)).squeeze(-1),
               "proj": self.proj(h)}
        if return_nodes:
            out["nodes"] = last_nodes; out["att"] = atts
        return out


# ------------------------------------------------------------------ non-graph neural baselines
class SetWP(nn.Module):
    """MLP / DeepSets / Set Transformer on own + enemy player feature sets + global features (no regions)."""

    def __init__(self, kind="deepsets", d=128, heads=4, layers=2, dropout=0.1, temporal=False):
        super().__init__()
        self.kind = kind
        self.own = nn.Sequential(nn.Linear(F_PLAYER, d), nn.GELU(), nn.Linear(d, d))
        self.en = nn.Sequential(nn.Linear(F_ENEMY, d), nn.GELU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(F_GLOB, d), nn.GELU())
        if kind == "mlp":
            self.mlp = nn.Sequential(nn.Linear(5 * F_PLAYER + 5 * F_ENEMY + F_GLOB, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(2 * d, d), nn.GELU())
        elif kind == "settransformer":
            self.sab = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True) for _ in range(layers)])
            self.seed = nn.Parameter(torch.randn(1, 1, d) / math.sqrt(d))
            self.pma = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(3 * d if kind != "mlp" else d, d), nn.GELU())
        self.win = nn.Linear(d, 1); self.aux = nn.Linear(d, 2); self.surv = nn.Linear(d, 5); self.proj = nn.Linear(d, d)
        self.temporal = False

    def forward(self, frames, return_nodes=False):
        g = frames[-1][0]
        oa, ea = g["o_alive"].float(), g["e_alive"].float()
        if self.kind == "mlp":
            z = torch.cat([g["xo"].flatten(1), g["xe"].flatten(1), g["xg"]], -1)
            h = self.head(self.mlp(z))
        else:
            xo = self.own(g["xo"]); xe = self.en(g["xe"])
            if self.kind == "settransformer":
                x = torch.cat([xo, xe, self.glob(g["xg"])[:, None]], 1)
                pad = torch.cat([oa, ea, torch.ones_like(oa[:, :1])], 1) == 0
                for l in self.sab:
                    x = l(x, src_key_padding_mask=pad)
                pooled, _ = self.pma(self.seed.expand(x.shape[0], -1, -1), x, x, key_padding_mask=pad)
                h = self.head(torch.cat([pooled[:, 0], x[:, :5].mean(1), x[:, -1]], -1))
            else:
                h = self.head(torch.cat([(xo * oa[..., None]).sum(1), (xe * ea[..., None]).sum(1), self.glob(g["xg"])], -1))
        return {"logit": self.win(h).squeeze(-1), "aux": self.aux(h), "h": h, "surv": self.surv(h), "proj": self.proj(h)}


def build_model(cfg_model):
    enc = cfg_model["encoder"]
    if enc in ("mlp", "deepsets", "settransformer"):
        return SetWP(enc, d=cfg_model["d"], heads=cfg_model["heads"], dropout=cfg_model["dropout"])
    return GraphWP(enc, d=cfg_model["d"], heads=cfg_model["heads"], layers=cfg_model["layers"],
                   dropout=cfg_model["dropout"], temporal=cfg_model["temporal"])
