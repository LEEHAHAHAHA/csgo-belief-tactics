"""Spatial belief filtering over the tactical region graph (component A3).

Batched over rounds (same map) in torch so it runs on CPU (pre-processing) and GPU (training the neural kernel).
For one *view* (our team = T if view == 0 else CT) and the 5 enemy slots, the filter keeps b[j, r]:
  predict : b <- b @ K_t                       K_t = count-based HMM kernel or neural kernel (NeuralKernel)
  negative: b *= prod_i (1 - V[r_i, r, yaw_i, smoke])   for our alive players i (empirical visibility)
  sound   : soft data association of heard gunfire / running-footstep sources (Gaussian around the source)
  visible : spotted enemies collapse to their true region; dead enemies are removed.
Only information available to our team enters the update (our state, the game's spotted flag, audible events).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import R_MAX  # noqa: E402
from parse_esta import PC, ROUND_COLS  # noqa: E402
from build_dataset import FCI, RC, N_TB, YAW_SECT, time_bucket, yaw_sector, bits_of, MAPS  # noqa: E402

DEFAULT_SOUND = dict(fire_radius=2000.0, step_radius=1100.0, sigma=350.0, step_speed=150.0)


def hmm_kernel(stats, alpha=0.5):
    """Row-stochastic transition kernels [2 sides, N_TB, R_MAX, R_MAX] from TRAIN counts + Dirichlet on adjacency."""
    trans = stats["trans"].astype(np.float64)
    R = int(stats["n_regions"])
    support = stats["adj"].copy(); support[np.arange(R), np.arange(R)] = True
    support[R:, :] = False; support[:, R:] = False
    K = (trans + alpha * support[None, None]) * support[None, None]
    s = K.sum(-1, keepdims=True)
    K = np.where(s > 0, K / np.maximum(s, 1e-12), 0.0)
    for r in range(R_MAX):  # padded rows: self loop
        if r >= R:
            K[:, :, r, r] = 1.0
    return K.astype(np.float32)


class NeuralKernel(nn.Module):
    """Context-conditioned transition kernel on the region graph (neural graph-diffusion predictor).

    Region embeddings come from 2 rounds of message passing over the (augmented) walk adjacency on static
    region features; transition logits = <q(h_r, ctx), k(h_r')> + w * geo(r, r') restricted to r' in N(r) U {r}.
    """

    def __init__(self, n_static=12, n_place=128, d=64, n_ctx=10):
        super().__init__()
        self.place = nn.Embedding(n_place, 16)
        self.inp = nn.Linear(n_static + 16, d)
        self.mp = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(2)])
        self.ctx = nn.Sequential(nn.Linear(n_ctx, d), nn.GELU(), nn.Linear(d, d))
        self.q = nn.Linear(2 * d, d); self.k = nn.Linear(d, d)
        self.stay = nn.Linear(2 * d, 1)
        self.geo_w = nn.Parameter(torch.tensor(-1.0))

    def region_embed(self, static, place_id, adj):
        h = Fn.gelu(self.inp(torch.cat([static, self.place(place_id)], -1)))  # [R, d]
        A = adj.float(); A = A / A.sum(-1, keepdim=True).clamp(min=1)
        for lin in self.mp:
            h = h + Fn.gelu(lin(torch.cat([h, A @ h], -1)))
        return h

    def forward(self, h, ctx, support, geo_s):
        """h [R,d] region embeddings; ctx [B,n_ctx]; support [R,R] bool; geo_s [R,R] seconds -> K [B,R,R]."""
        c = self.ctx(ctx)                                    # [B,d]
        hb = torch.cat([h[None].expand(c.shape[0], -1, -1), c[:, None].expand(-1, h.shape[0], -1)], -1)
        q = self.q(hb)                                       # [B,R,d]
        k = self.k(h)                                        # [R,d]
        logits = torch.einsum("brd,sd->brs", q, k) / math.sqrt(q.shape[-1]) + self.geo_w * geo_s[None]
        eye = torch.eye(h.shape[0], device=h.device, dtype=torch.bool)
        logits = logits + torch.where(eye[None], self.stay(hb), torch.zeros((), device=h.device))
        logits = logits.masked_fill(~support[None], -1e9)
        return torch.softmax(logits, -1)


def round_tensors(P, F, smoke, rounds, ridx, view, device="cpu"):
    """Pad a list of rounds into [B, T, ...] tensors for one view. P/F may be memmaps."""
    starts = rounds[ridx, ROUND_COLS.index("frame_start")]; lens = rounds[ridx, ROUND_COLS.index("n_frames")]
    B, T = len(ridx), int(lens.max())
    our = slice(0, 5) if view == 0 else slice(5, 10); en = slice(5, 10) if view == 0 else slice(0, 5)
    out = {k: np.zeros((B, T, 5), dtype=np.int64) for k in ["our_reg", "our_yaw", "en_reg"]}
    for k in ["our_alive", "en_alive", "en_vis", "en_fire", "en_step"]:
        out[k] = np.zeros((B, T, 5), dtype=bool)
    out["our_xy"] = np.zeros((B, T, 5, 2), dtype=np.float32); out["en_xy"] = np.zeros((B, T, 5, 2), dtype=np.float32)
    out["tb"] = np.zeros((B, T), dtype=np.int64); out["valid"] = np.zeros((B, T), dtype=bool)
    out["smoke"] = np.zeros((B, T, R_MAX), dtype=bool); out["sec"] = np.zeros((B, T), dtype=np.float32)
    out["planted"] = np.zeros((B, T), dtype=np.float32)
    out["frame"] = -np.ones((B, T), dtype=np.int64)
    for b, (s, n) in enumerate(zip(starts, lens)):
        p = np.asarray(P[s:s + n]); f = np.asarray(F[s:s + n])
        fl = p[:, :, PC["flags"]].astype(np.int64)
        alive = (fl & 1) > 0
        reg = np.maximum(p[:, :, PC["region"]].astype(np.int64), 0)
        out["our_reg"][b, :n] = reg[:, our]; out["en_reg"][b, :n] = reg[:, en]
        out["our_yaw"][b, :n] = yaw_sector(p[:, our, PC["yaw50"]])
        out["our_alive"][b, :n] = alive[:, our]; out["en_alive"][b, :n] = alive[:, en]
        # revealed = game 'spotted' flag by our team, or a damage exchange with our team in this frame
        out["en_vis"][b, :n] = alive[:, en] & ((p[:, en, PC["spotted_by"]] > 0) | (p[:, en, PC["dmg_taken"]] > 0)
                                               | (p[:, en, PC["dmg_dealt"]] > 0))
        out["en_fire"][b, :n] = alive[:, en] & (p[:, en, PC["fires"]] > 0)
        walking = (fl[:, en] >> 6) & 1; ducking = (fl[:, en] >> 5) & 1
        out["en_step"][b, :n] = alive[:, en] & (walking == 0) & (ducking == 0) & (p[:, en, PC["speed"]] >= DEFAULT_SOUND["step_speed"])
        out["our_xy"][b, :n] = p[:, our, :2]; out["en_xy"][b, :n] = p[:, en, :2]
        out["tb"][b, :n] = time_bucket(f[:, FCI["seconds"]], f[:, FCI["bomb_planted"]])
        out["sec"][b, :n] = f[:, FCI["seconds"]]; out["planted"][b, :n] = f[:, FCI["bomb_planted"]]
        out["smoke"][b, :n] = bits_of(smoke[s:s + n].astype(np.int64))
        out["valid"][b, :n] = True
        out["frame"][b, :n] = np.arange(s, s + n)
    return {k: torch.as_tensor(v, device=device) for k, v in out.items()}


def context_features(rt, t, view):
    """Context for the neural kernel at step t: [B, 10]."""
    tb = Fn.one_hot(rt["tb"][:, t], N_TB).float()
    return torch.cat([tb, rt["sec"][:, t:t + 1] / 115.0, rt["planted"][:, t:t + 1],
                      rt["our_alive"][:, t].float().sum(-1, keepdim=True) / 5,
                      rt["en_alive"][:, t].float().sum(-1, keepdim=True) / 5,
                      torch.full_like(rt["sec"][:, t:t + 1], float(1 - view))], -1)  # enemy side flag (1 = enemy T)


def run_filter(rt, view, mstat, kernel="hmm", K_hmm=None, neural=None, sound=DEFAULT_SOUND,
               use_neg=True, use_sound=True, record=True, train_loss=False, capture=None):
    """Run the filter over padded rounds. mstat: dict of torch tensors (V, centroid, spawn, adj, geo, static, place_id).

    Returns dict with mass [B,T,R] (sum of enemy beliefs), per-enemy p_true/rank/entropy/argmax [B,T,5],
    last-seen region / dt [B,T,5], and (train_loss) the mean NLL of hidden enemies.
    """
    dev = rt["our_reg"].device
    B, T, _ = rt["our_reg"].shape
    R = R_MAX
    enemy_side = 1 - view  # 0 = T, 1 = CT
    V = mstat["V"]                                          # [R,R,8,2]
    cen = mstat["centroid"][:, :2]                          # [R,2]
    valid_r = mstat["static"][:, 10] > 0
    prior = mstat["spawn"][enemy_side].float() + 1e-3 * valid_r.float()
    prior = prior / prior.sum()
    b = prior[None, None].expand(B, 5, R).clone()
    last_reg = torch.full((B, 5), int(torch.argmax(prior)), device=dev, dtype=torch.long)
    last_t = torch.zeros((B, 5), device=dev)
    if kernel == "neural":
        support = mstat["adj"] | torch.eye(R, dtype=torch.bool, device=dev)
        h = neural.region_embed(mstat["static"], mstat["place_id"], mstat["adj"])
        geo_s = mstat["geo"] / 250.0
    rec = {}
    if record:
        for k in ["p_true", "entropy"]:
            rec[k] = torch.zeros((B, T, 5), device=dev)
        for k in ["rank", "ties", "argmax", "last_reg"]:
            rec[k] = torch.zeros((B, T, 5), device=dev, dtype=torch.long)
        rec["dt"] = torch.zeros((B, T, 5), device=dev)
        rec["mass"] = torch.zeros((B, T, R), device=dev, dtype=torch.float16)
        rec["topk"] = torch.zeros((B, T, 5, 3), device=dev, dtype=torch.long)
    nll_sum = torch.zeros((), device=dev); nll_n = torch.zeros((), device=dev)
    ar = torch.arange(B, device=dev)
    for t in range(T):
        vt = rt["valid"][:, t]
        if not bool(vt.any()):
            break
        # ---- predict
        if t > 0:
            if kernel == "hmm":
                Kt = K_hmm[enemy_side][rt["tb"][:, t]]          # [B,R,R]
            else:
                Kt = neural(h, context_features(rt, t, view), support, geo_s)
            b = torch.einsum("bjr,brs->bjs", b, Kt)
        prior_t = b
        alive = rt["en_alive"][:, t]; vis = rt["en_vis"][:, t]
        hidden = alive & ~vis
        # ---- negative information from our alive players' views
        if use_neg:
            ra = rt["our_reg"][:, t]; th = rt["our_yaw"][:, t]           # [B,5]
            sm = rt["smoke"][:, t]                                        # [B,R]
            Vrow = V[ra, :, th]                                           # [B,5,R,2]
            smk = sm.gather(1, ra)[:, :, None] | sm[:, None, :]           # [B,5,R]
            Vsel = torch.where(smk, Vrow[..., 1], Vrow[..., 0]).clamp(max=0.95)
            L = torch.prod(1.0 - Vsel * rt["our_alive"][:, t, :, None].float(), dim=1)  # [B,R]
            b = b * L[:, None, :]
        # ---- sound (soft data association over hidden enemies)
        if use_sound:
            d_our = torch.cdist(rt["en_xy"][:, t], rt["our_xy"][:, t])   # [B,5src,5our]
            d_our = d_our.masked_fill(~rt["our_alive"][:, t][:, None, :], 1e9).min(-1).values
            heard = hidden & ((rt["en_fire"][:, t] & (d_our < sound["fire_radius"])) |
                              (rt["en_step"][:, t] & (d_our < sound["step_radius"])))
            if bool(heard.any()):
                dd = torch.cdist(rt["en_xy"][:, t], cen[None].expand(B, -1, -1))  # [B,5src,R]
                g = torch.exp(-0.5 * (dd / sound["sigma"]) ** 2) + 1e-4
                for k in range(5):
                    hk = heard[:, k]
                    if not bool(hk.any()):
                        continue
                    gk = g[:, k]                                           # [B,R]
                    bn = b / b.sum(-1, keepdim=True).clamp(min=1e-30)
                    Z = (bn * gk[:, None]).sum(-1)                         # [B,5]
                    w = Z * hidden.float()
                    w = w / w.sum(-1, keepdim=True).clamp(min=1e-30)       # responsibilities
                    upd = bn * ((1 - w)[..., None] + w[..., None] * gk[:, None] / Z[..., None].clamp(min=1e-30))
                    b = torch.where(hk[:, None, None], upd, b)
        # ---- renormalise; fall back to prediction if negative info removed all mass
        s = b.sum(-1, keepdim=True)
        bad = s < 1e-12
        b = torch.where(bad, prior_t, b)
        b = b / b.sum(-1, keepdim=True).clamp(min=1e-30)
        # ---- visible enemies collapse; dead enemies removed
        onehot = Fn.one_hot(rt["en_reg"][:, t], R).float()
        b = torch.where(vis[..., None], onehot, b)
        last_reg = torch.where(vis, rt["en_reg"][:, t], last_reg)
        last_t = torch.where(vis, rt["sec"][:, t:t + 1].expand(-1, 5), last_t)
        bm = b * alive[..., None].float()
        p_true = b.gather(-1, rt["en_reg"][:, t][..., None]).squeeze(-1)
        if train_loss:
            m = hidden & vt[:, None]
            nll_sum = nll_sum + (-(p_true.clamp(min=1e-6)).log() * m.float()).sum()
            nll_n = nll_n + m.float().sum()
        if record:
            rec["p_true"][:, t] = p_true
            rec["rank"][:, t] = (b > p_true[..., None]).sum(-1)
            rec["ties"][:, t] = (b == p_true[..., None]).sum(-1)
            rec["entropy"][:, t] = -(b * (b.clamp(min=1e-12)).log()).sum(-1)
            rec["argmax"][:, t] = b.argmax(-1)
            rec["topk"][:, t] = b.topk(3, -1).indices
            rec["last_reg"][:, t] = last_reg
            rec["dt"][:, t] = rt["sec"][:, t:t + 1] - last_t
            rec["mass"][:, t] = bm.sum(1).half()
        if capture is not None:  # per-enemy beliefs at requested step indices (capture [B] long, -1 = none)
            if "b_cap" not in rec:
                rec["b_cap"] = torch.zeros((B, 5, R), device=dev)
            hit = capture == t
            rec["b_cap"] = torch.where(hit[:, None, None], b, rec["b_cap"])
        # keep a usable belief for dead enemies (not used) to avoid NaN
        b = torch.where(alive[..., None], b, prior[None, None].expand(B, 5, R))
    if train_loss:
        rec["nll"] = nll_sum / nll_n.clamp(min=1)
    return rec


def map_stats_tensors(stats_npz, device="cpu"):
    z = np.load(stats_npz)
    return {"V": torch.as_tensor(z["V"], device=device), "centroid": torch.as_tensor(z["centroid"], device=device),
            "spawn": torch.as_tensor(z["spawn"], device=device), "adj": torch.as_tensor(z["adj"], device=device),
            "geo": torch.as_tensor(z["geo"], device=device), "static": torch.as_tensor(z["static"], device=device),
            "place_id": torch.as_tensor(z["place_id"], device=device),
            "occ": torch.as_tensor(z["occ"], device=device), "n_regions": int(z["n_regions"])}


def baseline_beliefs(rt, view, mstat, rec):
    """Belief baselines at hidden-enemy steps: reach-uniform, static time prior, last-seen point.
    Returns dict name -> (p_true [B,T,5], n_greater [B,T,5], n_equal [B,T,5]) (ties handled as expected hits)."""
    R = R_MAX
    geo = mstat["geo"]; valid_r = mstat["static"][:, 10] > 0
    enemy_side = 1 - view
    out = {}
    last = rec["last_reg"]; dt = rec["dt"].clamp(min=0.5)
    reach = geo[last] <= (dt * 250.0 * 1.1 + 300.0)[..., None]        # [B,T,5,R]
    reach = reach & valid_r
    pu = reach.float() / reach.float().sum(-1, keepdim=True).clamp(min=1)
    occ = mstat["occ"][enemy_side].float() + 1e-3 * valid_r.float()   # [N_TB,R]
    occ = occ / occ.sum(-1, keepdim=True)
    pt = occ[rt["tb"]][:, :, None, :].expand(-1, -1, 5, -1)
    pl = torch.full_like(pu, 0.01 / max(int(valid_r.sum()), 1)) * valid_r.float()
    pl = pl.scatter(-1, last[..., None], 1.0); pl = pl / pl.sum(-1, keepdim=True)
    tr = rt["en_reg"][..., None]
    for name, p in (("reach_uniform", pu), ("time_prior", pt), ("last_seen", pl)):
        ptrue = p.gather(-1, tr).squeeze(-1)
        out[name] = (ptrue, (p > ptrue[..., None]).sum(-1), (p == ptrue[..., None]).sum(-1))
    return out
