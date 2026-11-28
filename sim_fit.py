"""Fit the components of the multi-agent Monte-Carlo simulator (MAMC) from TRAIN rounds only.

Per map (checkpoints/sim/<map>.npz):
  * tactic clusters: T executes (k=6, region-occupancy over the first 40 s) and CT setups (k=5, 5-25 s)
  * movement count tables with hierarchical contexts: base [side, tb, R, R]; full [side, tb, site3, adv3, role2, R, R];
    tactic-conditioned [k, tb<=2, R, R] for T (by tactic) and CT (by setup); unconditional [side, R, R]
  * smoke throw rate [side, tb] and landing-region distribution [side, tb, R]; plant hazard on bombsites
  * weapon-category distribution by buy type [side, buy, 9]
Global (all maps): kill-hazard MLP  P(i kills j within 0.5 s | pair state)  and the simulator value network
(omniscient 'Teacher' value on the simulator state representation) used for truncated bootstrapping.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, append_row, write_json, set_seed  # noqa: E402
from geometry import R_MAX  # noqa: E402
from parse_esta import PC, ROUND_COLS, WCAT  # noqa: E402
from build_dataset import FCI, RC, MAPS, N_TB, time_bucket, bits_of  # noqa: E402

K_T, K_CT = 6, 5
N_WCAT = 9


def player_wcat(p):
    wc = WCAT[np.clip(p[..., PC["primary_w"]].astype(np.int64), 0, len(WCAT) - 1)]
    pistol = WCAT[np.clip(p[..., PC["secondary_w"]].astype(np.int64), 0, len(WCAT) - 1)]
    return np.where(wc > 0, wc, np.where(pistol > 0, pistol, 0)).astype(np.int64)


# --------------------------------------------------------------------------- pair (kill hazard) features
def pair_features(reg_i, reg_j, wc_i, wc_j, hp_i, hp_j, arm_j, side_i, tb, planted, sup_i, sup_j, smk_i, smk_j,
                  vis, geo, cen, te, mi):
    """All inputs are torch tensors of identical leading shape. Returns [..., F_PAIR]."""
    reg_i, reg_j, wc_i, wc_j, side_i, tb, mi = (x.long() for x in (reg_i, reg_j, wc_i, wc_j, side_i, tb, mi))
    v_ij = vis[mi, reg_i, reg_j]; v_ji = vis[mi, reg_j, reg_i]
    d_geo = geo[mi, reg_i, reg_j] / 1000.0
    c_i = cen[mi, reg_i]; c_j = cen[mi, reg_j]
    d_euc = (c_i - c_j).norm(dim=-1) / 1000.0
    dz = (c_i[..., 2] - c_j[..., 2]) / 300.0
    tenc = te[mi, side_i, reg_i, reg_j]
    f = [torch.sqrt(v_ij), torch.sqrt(v_ji), d_geo.clamp(max=10), d_euc, dz, tenc,
         Fn.one_hot(wc_i, N_WCAT).float(), Fn.one_hot(wc_j, N_WCAT).float(),
         hp_i / 100.0, hp_j / 100.0, arm_j.float(), side_i.float(), Fn.one_hot(tb, N_TB).float(), planted.float(),
         sup_i / 5.0, sup_j / 5.0, smk_i.float(), smk_j.float(), Fn.one_hot(mi, len(MAPS)).float()]
    return torch.cat([x if x.dim() == reg_i.dim() + 1 else x[..., None] for x in f], -1)


F_PAIR = 6 + 2 * N_WCAT + 4 + N_TB + 1 + 4 + len(MAPS)


class HazardMLP(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(F_PAIR, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


# --------------------------------------------------------------------------- simulator-state value network
def sim_state_features(reg, alive, hp, arm, wc, defuser, carrier_alive, t, planted, site, t_plant, defuse_prog, mi):
    """reg/alive/hp/arm/wc/defuser: [S,10] (0-4 T, 5-9 CT). Returns [S, F_VAL] (T perspective)."""
    S = reg.shape[0]
    a = alive.float()
    feats = []
    for sl in (slice(0, 5), slice(5, 10)):
        aa = a[:, sl]
        feats += [aa.sum(1, keepdim=True) / 5, (hp[:, sl] * aa).sum(1, keepdim=True) / 500, (arm[:, sl].float() * aa).sum(1, keepdim=True) / 5,
                  (Fn.one_hot(wc[:, sl].long(), N_WCAT).float() * aa[..., None]).sum(1) / 5]
        occ = (Fn.one_hot(reg[:, sl].long().clamp(min=0), R_MAX).float() * aa[..., None]).sum(1) / 5
        feats.append(occ)
    feats += [(defuser[:, 5:].float() * a[:, 5:]).sum(1, keepdim=True) / 5, carrier_alive.float()[:, None],
              t[:, None] / 115.0, planted.float()[:, None], Fn.one_hot(site.long().clamp(0, 2), 3).float(),
              ((t - t_plant) * planted.float())[:, None] / 40.0, defuse_prog[:, None] / 10.0, Fn.one_hot(mi.long(), len(MAPS)).float()]
    return torch.cat(feats, -1)


F_VAL = 2 * (3 + N_WCAT + R_MAX) + 9 + len(MAPS)


class ValueMLP(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(F_VAL, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def frame_sim_state(P, F, rounds, fidx, mi_arr):
    """Simulator state tensors from real frames (numpy in, torch out)."""
    p = np.asarray(P[fidx]); f = np.asarray(F[fidx])
    fl = p[:, :, PC["flags"]].astype(np.int64)
    alive = (fl & 1) > 0
    reg = np.maximum(p[:, :, PC["region"]].astype(np.int64), 0)
    hp = p[:, :, PC["hp"]].astype(np.float32); arm = p[:, :, PC["armor"]] > 0
    wc = player_wcat(p); defuser = ((fl >> 2) & 1) > 0; carrier = (((fl >> 3) & 1) > 0) & alive
    planted = f[:, FCI["bomb_planted"]] > 0; site = f[:, FCI["bombsite"]].astype(np.int64)
    rr = rounds[f[:, FCI["round_idx"]].astype(np.int64)]
    pf = rr[:, ROUND_COLS.index("plant_frame")]
    t = f[:, FCI["seconds"]]
    t_plant = np.where((pf >= 0) & planted, np.asarray(F[np.maximum(pf, 0), FCI["seconds"]]), 0.0)
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x))
    return dict(reg=T(reg), alive=T(alive), hp=T(hp), arm=T(arm), wc=T(wc), defuser=T(defuser),
                carrier_alive=T(carrier[:, :5].any(1)), t=T(t.astype(np.float32)), planted=T(planted), site=T(site),
                t_plant=T(t_plant.astype(np.float32)), defuse_prog=T(np.zeros(len(fidx), np.float32)), mi=T(mi_arr.astype(np.int64)))


# --------------------------------------------------------------------------- fitting
def fit_map_tables(m, mi, P, F, rounds, smoke, grenades, bombev, stats, train_rounds, out_dir):
    R = R_MAX
    rs = rounds[train_rounds]
    fs, ln = rs[:, ROUND_COLS.index("frame_start")], rs[:, ROUND_COLS.index("n_frames")]
    # ---- tactic clustering features
    from sklearn.cluster import KMeans
    def occ_hist(r_ids, t0, t1, side):
        X = np.zeros((len(r_ids), R), np.float32)
        for k, ri in enumerate(r_ids):
            s, n = rounds[ri, ROUND_COLS.index("frame_start")], rounds[ri, ROUND_COLS.index("n_frames")]
            ff = np.asarray(F[s:s + n]); sel = (ff[:, FCI["seconds"]] >= t0) & (ff[:, FCI["seconds"]] < t1) & (ff[:, FCI["bomb_planted"]] == 0)
            if not sel.any():
                continue
            p = np.asarray(P[s:s + n][sel]); sl = slice(0, 5) if side == 0 else slice(5, 10)
            al = (p[:, sl, PC["flags"]] & 1) > 0; rg = p[:, sl, PC["region"]].astype(np.int64)
            np.add.at(X[k], rg[al], 1.0)
        return X / np.maximum(X.sum(1, keepdims=True), 1)
    Xt = occ_hist(train_rounds, 0, 40, 0); Xc = occ_hist(train_rounds, 5, 25, 1)
    km_t = KMeans(K_T, n_init=5, random_state=0).fit(np.sqrt(Xt)); km_c = KMeans(K_CT, n_init=5, random_state=0).fit(np.sqrt(Xc))
    # ---- movement counts
    full = np.zeros((2, N_TB, 3, 3, 2, R, R), np.float32)
    tac = [np.zeros((K_T, 3, R, R), np.float32), np.zeros((K_CT, 3, R, R), np.float32)]
    unc = np.zeros((2, R, R), np.float32)
    smoke_n = np.zeros((2, N_TB), np.float64); smoke_steps = np.zeros((2, N_TB), np.float64); smoke_land = np.zeros((2, N_TB, R), np.float64)
    plant_n = 0.0; plant_steps = 0.0
    names = None
    site_regions = stats["static"][:, 6] + stats["static"][:, 7] > 0
    gr = grenades[np.isin(grenades[:, 0].astype(np.int64), train_rounds)]
    be = bombev[np.isin(bombev[:, 0].astype(np.int64), train_rounds)]
    plant_frames = set(be[be[:, 3] == 0, 1].astype(np.int64).tolist())
    lab_t = dict(zip(train_rounds.tolist(), km_t.labels_.tolist())); lab_c = dict(zip(train_rounds.tolist(), km_c.labels_.tolist()))
    for ri in train_rounds:
        s, n = rounds[ri, ROUND_COLS.index("frame_start")], rounds[ri, ROUND_COLS.index("n_frames")]
        p = np.asarray(P[s:s + n]); f = np.asarray(F[s:s + n])
        fl = p[:, :, PC["flags"]].astype(np.int64); al = (fl & 1) > 0; rg = np.maximum(p[:, :, PC["region"]].astype(np.int64), 0)
        tb = time_bucket(f[:, FCI["seconds"]], f[:, FCI["bomb_planted"]])
        site3 = np.where(f[:, FCI["bomb_planted"]] > 0, f[:, FCI["bombsite"]].astype(np.int64), 0).clip(0, 2)
        na_t = al[:, :5].sum(1); na_c = al[:, 5:].sum(1)
        for side in (0, 1):
            sl = slice(0, 5) if side == 0 else slice(5, 10)
            adv = np.sign((na_t - na_c) * (1 if side == 0 else -1)).astype(np.int64) + 1
            role = ((fl[:, sl] >> 3) & 1) if side == 0 else np.zeros((n, 5), np.int64)
            ok = al[:-1, sl] & al[1:, sl]
            a = rg[:-1, sl][ok]; b = rg[1:, sl][ok]
            tt = np.broadcast_to(tb[:-1, None], ok.shape)[ok]; ss = np.broadcast_to(site3[:-1, None], ok.shape)[ok]
            dd = np.broadcast_to(adv[:-1, None], ok.shape)[ok]; ro = role[:-1][ok]
            np.add.at(full[side], (tt, ss, dd, ro, a, b), 1.0)
            np.add.at(unc[side], (a, b), 1.0)
            lab = lab_t[ri] if side == 0 else lab_c[ri]
            pre = tt <= 2
            np.add.at(tac[side][lab], (tt[pre], a[pre], b[pre]), 1.0)
            # smoke holders x steps
            nd = p[:-1, sl, PC["nades"]].astype(np.int64) & 1
            hold = al[:-1, sl] & (nd > 0)
            np.add.at(smoke_steps[side], np.broadcast_to(tb[:-1, None], hold.shape)[hold], 1.0)
        # plant hazard: carrier inside a bombsite region before the plant
        carrier = ((fl[:, :5] >> 3) & 1 > 0) & al[:, :5]
        pre = f[:, FCI["bomb_planted"]] == 0
        cr = np.where(carrier.any(1), rg[np.arange(n), np.argmax(carrier, 1)], -1)
        insite = pre & (cr >= 0) & site_regions[np.maximum(cr, 0)]
        plant_steps += insite.sum()
        plant_n += sum(1 for k in range(n) if (s + k) in plant_frames)
    for g in gr[gr[:, 4] == 0]:  # smoke landings
        side = 0 if g[3] < 5 else 1
        ff = int(g[1]); tbk = int(time_bucket(np.array([F[ff, FCI["seconds"]]]), np.array([F[ff, FCI["bomb_planted"]]]))[0])
        smoke_n[side, tbk] += 1
        if g[8] >= 0: smoke_land[side, tbk, int(g[8])] += 1
    smoke_rate = smoke_n / np.maximum(smoke_steps, 1)
    smoke_land = (smoke_land + 0.1 * site_regions[None, None] + 1e-3) / (smoke_land.sum(-1, keepdims=True) + 1e-3 * R + 0.1 * site_regions.sum())
    # weapon category by buy type
    wbuy = np.ones((2, 4, N_WCAT), np.float64) * 0.1
    nades_buy = np.zeros((2, 4)); nades_cnt = np.zeros((2, 4))
    for ri in train_rounds[::3]:
        s = rounds[ri, ROUND_COLS.index("frame_start")]
        p = np.asarray(P[s + 2]); wc = player_wcat(p[None])[0]
        for side, col in ((0, "t_buy"), (1, "ct_buy")):
            bt = rounds[ri, ROUND_COLS.index(col)]
            if bt < 0: continue
            sl = range(0, 5) if side == 0 else range(5, 10)
            for k in sl:
                wbuy[side, bt, wc[k]] += 1
                nades_buy[side, bt] += (p[k, PC["nades"]] & 1); nades_cnt[side, bt] += 1
    wbuy /= wbuy.sum(-1, keepdims=True)
    smoke_hold = nades_buy / np.maximum(nades_cnt, 1)
    # T-execute cluster descriptions: top regions of the centroid
    np.savez(os.path.join(out_dir, f"{m}.npz"), full=full, tac_t=tac[0], tac_ct=tac[1], unc=unc,
             km_t=km_t.cluster_centers_, km_c=km_c.cluster_centers_, smoke_rate=smoke_rate, smoke_land=smoke_land,
             plant_hazard=plant_n / max(plant_steps, 1), wbuy=wbuy, smoke_hold=smoke_hold,
             tac_prior_t=np.bincount(km_t.labels_, minlength=K_T) / len(km_t.labels_),
             tac_prior_ct=np.bincount(km_c.labels_, minlength=K_CT) / len(km_c.labels_))
    return km_t, km_c, plant_n / max(plant_steps, 1)


def assign_tactics(m, P, F, rounds, ridx, sim_dir):
    """Tactic / setup label of each round from its first 40 s (T) / 5-25 s (CT) occupancy (nearest centroid)."""
    z = np.load(os.path.join(sim_dir, f"{m}.npz"))
    out = np.zeros((len(ridx), 2), np.int64)
    for k, ri in enumerate(ridx):
        s, n = rounds[ri, ROUND_COLS.index("frame_start")], rounds[ri, ROUND_COLS.index("n_frames")]
        ff = np.asarray(F[s:s + n]); p = np.asarray(P[s:s + n])
        for side, (t0, t1, cen) in enumerate(((0, 40, z["km_t"]), (5, 25, z["km_c"]))):
            sel = (ff[:, FCI["seconds"]] >= t0) & (ff[:, FCI["seconds"]] < t1) & (ff[:, FCI["bomb_planted"]] == 0)
            x = np.zeros(R_MAX)
            if sel.any():
                sl = slice(0, 5) if side == 0 else slice(5, 10)
                al = (p[sel][:, sl, PC["flags"]] & 1) > 0; rg = p[sel][:, sl, PC["region"]].astype(np.int64)
                np.add.at(x, rg[al], 1.0); x /= max(x.sum(), 1)
            out[k, side] = int(np.argmin(((np.sqrt(x)[None] - cen) ** 2).sum(1)))
    return out


def fit_hazard_and_value(cfg, P, F, rounds, smoke, kills, vis, geo, cen, dev, max_frames=1_500_000, seed=0, epochs=3):
    """Kill-hazard MLP on sampled (frame, attacker, victim) pairs + simulator value net, TRAIN split only."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    fr_round = np.asarray(F[:, FCI["round_idx"]]).astype(np.int64)
    split = rounds[fr_round, RC["split"]]; mi_f = rounds[fr_round, RC["map_idx"]]
    tr_frames = np.where(split == 0)[0]
    # kills: label at the frame preceding the kill frame
    kk = kills[(split[kills[:, 1].astype(np.int64)] == 0) & (kills[:, 2] >= 0) & (kills[:, 3] >= 0)]
    kk = kk[(kk[:, 2] < 5) != (kk[:, 3] < 5)]
    pos_f = np.maximum(kk[:, 1].astype(np.int64) - 1, 0); pos_i = kk[:, 2].astype(np.int64); pos_j = kk[:, 3].astype(np.int64)
    neg_f = rng.choice(tr_frames, size=min(max_frames, len(tr_frames)), replace=False)
    neg_i = rng.integers(0, 5, len(neg_f)); neg_j = rng.integers(0, 5, len(neg_f)); flip = rng.random(len(neg_f)) < 0.5
    neg_i, neg_j = np.where(flip, neg_i + 5, neg_i), np.where(flip, neg_j, neg_j + 5)
    # target encoding of region-pair kill rate per side (train)
    te_k = np.zeros((len(MAPS), 2, R_MAX, R_MAX)); te_n = np.zeros_like(te_k)
    def gather(fi, ii, jj):
        p = np.asarray(P[np.sort(fi)]); order = np.argsort(np.argsort(fi))
        p = p[order]
        f = np.asarray(F[fi])
        a = np.arange(len(fi))
        fl = p[:, :, PC["flags"]].astype(np.int64); al = (fl & 1) > 0
        reg = np.maximum(p[:, :, PC["region"]].astype(np.int64), 0)
        wc = player_wcat(p)
        xy = p[:, :, :2].astype(np.float32)
        side_i = (ii >= 5).astype(np.int64)
        own = np.where(side_i[:, None] == 0, np.arange(10)[None] < 5, np.arange(10)[None] >= 5)
        d_i = np.sqrt(((xy - xy[a, ii][:, None]) ** 2).sum(-1)); d_j = np.sqrt(((xy - xy[a, jj][:, None]) ** 2).sum(-1))
        sup_i = ((d_i < 1000) & al & own).sum(1) - 1; sup_j = ((d_j < 1000) & al & ~own).sum(1) - 1
        sm = smoke[fi]
        return dict(reg_i=reg[a, ii], reg_j=reg[a, jj], wc_i=wc[a, ii], wc_j=wc[a, jj], hp_i=p[a, ii, PC["hp"]].astype(np.float32),
                    hp_j=p[a, jj, PC["hp"]].astype(np.float32), arm_j=p[a, jj, PC["armor"]] > 0, side_i=side_i,
                    tb=time_bucket(f[:, FCI["seconds"]], f[:, FCI["bomb_planted"]]), planted=f[:, FCI["bomb_planted"]] > 0,
                    sup_i=np.maximum(sup_i, 0).astype(np.float32), sup_j=np.maximum(sup_j, 0).astype(np.float32),
                    smk_i=((sm >> reg[a, ii]) & 1) > 0, smk_j=((sm >> reg[a, jj]) & 1) > 0, mi=mi_f[fi],
                    ok=al[a, ii] & al[a, jj])
    pos = gather(pos_f, pos_i, pos_j); neg = gather(neg_f, neg_i, neg_j)
    w_neg = (len(tr_frames) * 50) / max(len(neg_f), 1)   # each sampled negative represents this many pairs
    np.add.at(te_k, (pos["mi"], pos["side_i"], pos["reg_i"], pos["reg_j"]), 1.0)
    okn = neg["ok"]
    np.add.at(te_n, (neg["mi"][okn], neg["side_i"][okn], neg["reg_i"][okn], neg["reg_j"][okn]), w_neg)
    base = te_k.sum() / max(te_n.sum(), 1)
    te = np.log((te_k + 20 * base) / (te_n + 20)).astype(np.float32)
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)
    vis_t, geo_t, cen_t, te_t = T(vis), T(geo), T(cen), T(te)
    def feats(d):
        return pair_features(T(d["reg_i"]), T(d["reg_j"]), T(d["wc_i"]), T(d["wc_j"]), T(d["hp_i"]), T(d["hp_j"]), T(d["arm_j"]),
                             T(d["side_i"]), T(d["tb"]), T(d["planted"]), T(d["sup_i"]), T(d["sup_j"]), T(d["smk_i"]), T(d["smk_j"]),
                             vis_t, geo_t, cen_t, te_t, T(d["mi"]))
    Xp = feats(pos)[torch.as_tensor(pos["ok"], device=dev)]; Xn = feats(neg)[torch.as_tensor(neg["ok"], device=dev)]
    X = torch.cat([Xp, Xn]); y = torch.cat([torch.ones(len(Xp), device=dev), torch.zeros(len(Xn), device=dev)])
    w = torch.cat([torch.ones(len(Xp), device=dev), torch.full((len(Xn),), w_neg, device=dev)])
    w = w / w.mean()
    haz = HazardMLP().to(dev); opt = torch.optim.AdamW(haz.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for c0 in range(0, len(X), 8192):
            b = perm[c0:c0 + 8192]
            loss = (Fn.binary_cross_entropy_with_logits(haz(X[b]), y[b], reduction="none") * w[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        rate_pred = (torch.sigmoid(haz(Xn)) ).mean().item()
    # global hazard scale (Platt-style intercept recalibration on VALIDATION frames): expected kills per frame
    va_frames = np.where(split == 1)[0]
    vf = rng.choice(va_frames, size=min(20000, len(va_frames)), replace=False)
    ii = np.concatenate([np.repeat(np.arange(5), 5), np.repeat(np.arange(5, 10), 5)])
    jj = np.concatenate([np.tile(np.arange(5, 10), 5), np.tile(np.arange(5), 5)])
    fi = np.repeat(vf, 50); d = gather(fi, np.tile(ii, len(vf)), np.tile(jj, len(vf)))
    with torch.no_grad():
        hp_ = torch.sigmoid(haz(feats(d))) * torch.as_tensor(d["ok"], device=dev).float()
    pred_per_frame = hp_.sum().item() / len(vf)
    kv = kills[np.isin(kills[:, 1].astype(np.int64) - 1, vf) & (kills[:, 2] >= 0) & (kills[:, 3] >= 0)]
    kv = kv[(kv[:, 2] < 5) != (kv[:, 3] < 5)]
    act_per_frame = len(kv) / len(vf)
    scale = act_per_frame / max(pred_per_frame, 1e-9)
    hz_info = {"n_pos": int(len(Xp)), "n_neg": int(len(Xn)), "w_neg": float(w_neg), "base_rate": float(base),
               "mean_pred_on_neg": rate_pred, "val_kills_per_frame": act_per_frame,
               "val_pred_kills_per_frame": pred_per_frame, "hazard_scale": scale}
    # ---- simulator value net (omniscient, T perspective), sampled train frames
    vf = rng.choice(tr_frames, size=min(max_frames, len(tr_frames)), replace=False)
    st = frame_sim_state(P, F, rounds, np.sort(vf), mi_f[np.sort(vf)])
    Xv = sim_state_features(*(st[k].to(dev) for k in ["reg", "alive", "hp", "arm", "wc", "defuser", "carrier_alive", "t", "planted",
                                                      "site", "t_plant", "defuse_prog", "mi"]))
    yv = T(rounds[fr_round[np.sort(vf)], 1].astype(np.float32))
    val = ValueMLP().to(dev); opt = torch.optim.AdamW(val.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(Xv), device=dev)
        for c0 in range(0, len(Xv), 4096):
            b = perm[c0:c0 + 4096]
            loss = Fn.binary_cross_entropy_with_logits(val(Xv[b]), yv[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return haz, val, te, hz_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    D = cfg["paths"]["processed"]
    out = os.path.join(cfg["paths"]["checkpoints"], "sim"); os.makedirs(out, exist_ok=True)
    fi = os.path.join(out, "fit_info.json")
    if not a.smoke and os.path.exists(fi) and os.path.exists(os.path.join(out, "value.pt")):
        print("simulator already fitted:", fi); return
    P = np.load(os.path.join(D, "players.npy"), mmap_mode="r"); F = np.load(os.path.join(D, "frames.npy"), mmap_mode="r")
    rounds = np.load(os.path.join(D, "rounds.npy")); smoke = np.load(os.path.join(D, "smoke_mask.npy"))
    gren = np.load(os.path.join(D, "grenades.npy")); bombev = np.load(os.path.join(D, "bombev.npy")); kills = np.load(os.path.join(D, "kills.npy"))
    vis = np.zeros((len(MAPS), R_MAX, R_MAX), np.float32); geo = np.full((len(MAPS), R_MAX, R_MAX), 1e5, np.float32); cen = np.zeros((len(MAPS), R_MAX, 3), np.float32)
    info = {}
    t0 = time.time()
    for mi, m in enumerate(MAPS):
        sp = os.path.join(cfg["paths"]["maps"], f"{m}_stats.npz")
        if not os.path.exists(sp): continue
        st = np.load(sp); vis[mi], geo[mi], cen[mi] = st["vis_any"], st["geo"], st["centroid"]
        tr = np.where((rounds[:, RC["map_idx"]] == mi) & (rounds[:, RC["split"]] == 0))[0]
        if a.smoke: tr = tr[:150]
        km_t, km_c, ph = fit_map_tables(m, mi, P, F, rounds, smoke, gren, bombev, st, tr, out)
        info[m] = {"train_rounds": int(len(tr)), "plant_hazard": float(ph)}
        print(f"{m}: tables fitted ({len(tr)} rounds) {time.time()-t0:.0f}s", flush=True)
    haz, val, te, hz = fit_hazard_and_value(cfg, P, F, rounds, smoke, kills, vis, geo, cen, a.device,
                                            max_frames=50_000 if a.smoke else 1_500_000, epochs=1 if a.smoke else 3)
    torch.save(haz.state_dict(), os.path.join(out, "hazard.pt")); torch.save(val.state_dict(), os.path.join(out, "value.pt"))
    np.savez(os.path.join(out, "global.npz"), te=te, vis=vis, geo=geo, cen=cen)
    info["hazard"] = hz; info["seconds"] = time.time() - t0
    write_json(os.path.join(out, "fit_info.json"), info)
    append_row(os.path.join(cfg["paths"]["results"], "rows.jsonl"), {"experiment": "sim_fit", "status": "ok", "smoke": a.smoke, **info})
    print(info)


if __name__ == "__main__":
    main()
