"""Device-resident data store and graph-feature assembly for Teacher (omniscient) / Student (own-team visible).

All arrays live on one device (GPU in the GPU step; ~6 GB); a batch is a set of (frame, view) pairs and features
are gathered with tensor indexing, so no DataLoader workers are needed.

Information boundary (Student / real-time):
  * own team: full state;   * enemies: alive flag (kill feed), true state ONLY while spotted by our team
    (game 'spotted' flag), otherwise belief summary (argmax region, last-seen region, time since seen, entropy);
  * regions: own occupancy, visible-enemy count, belief mass, smoke/fire (public), bomb only if planted or own=T;
  * global: clock, bomb state, alive counts, own equipment, enemy buy posterior from public history, score.
Teacher sees the true state of all 10 players and the true enemy buy type / equipment.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import R_MAX  # noqa: E402
from parse_esta import PC, ROUND_COLS, WCAT  # noqa: E402
from build_dataset import FCI, RC, MAPS  # noqa: E402

N_MAPS = len(MAPS)
F_PLAYER = 50
F_ENEMY = F_PLAYER + 9
F_REG_DYN = 6
F_REG_STATIC = 12
F_GLOB = 29
N_NODES = R_MAX + 5 + 5 + 1
REL = ["walk", "los", "our_reg", "en_reg", "our_our", "en_en", "our_en", "global", "self"]


class Store:
    def __init__(self, processed, device="cpu", belief_variant="hmm", frame_subset=None):
        D = processed
        self.device = device
        ld = lambda n, **kw: np.load(os.path.join(D, n), **kw)
        rounds = ld("rounds.npy")
        t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), device=device) if dt is None else torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=dt)
        self.rounds_np = rounds
        self.rounds = t(rounds.astype(np.int64))
        P = ld("players.npy", mmap_mode="r"); F = ld("frames.npy", mmap_mode="r")
        self.N = len(F)
        self.players = t(P)                      # int16 [N,10,20]
        self.frames = t(F)                       # float32 [N,17]
        self.smoke = t(ld("smoke_mask.npy")); self.fire = t(ld("fire_mask.npy"))
        bdir = os.path.join(D, "beliefs", belief_variant)
        if os.path.exists(os.path.join(bdir, "mass.npy")):
            self.bmass = t(ld(os.path.join("beliefs", belief_variant, "mass.npy"), mmap_mode="r"))
            self.benemy = t(ld(os.path.join("beliefs", belief_variant, "enemy.npy"), mmap_mode="r"))
        else:
            print(f"WARNING: belief cache {bdir} missing -> zeros (smoke test only)")
            self.bmass = torch.zeros((self.N, 2, R_MAX), dtype=torch.uint8, device=device)
            self.benemy = torch.zeros((self.N, 2, 5, 4), dtype=torch.uint8, device=device)
        self.buy_prob = t(ld("buy_prob.npy"))
        fr = self.frames[:, FCI["round_idx"]].long()
        self.frame_round = fr
        self.round_start = self.rounds[fr, ROUND_COLS.index("frame_start")]
        self.round_end = self.round_start + self.rounds[fr, ROUND_COLS.index("n_frames")] - 1
        self.map_idx = self.rounds[fr, RC["map_idx"]]
        self.split = self.rounds[fr, RC["split"]]
        # per-map static tensors
        st = np.zeros((N_MAPS, R_MAX, F_REG_STATIC), np.float32); pid = np.zeros((N_MAPS, R_MAX), np.int64)
        adj = np.zeros((N_MAPS, R_MAX, R_MAX), bool); geo = np.full((N_MAPS, R_MAX, R_MAX), 1e5, np.float32)
        vis = np.zeros((N_MAPS, R_MAX, R_MAX), np.float32); cen = np.zeros((N_MAPS, R_MAX, 3), np.float32)
        for mi, m in enumerate(MAPS):
            p = os.path.join(D, "maps", f"{m}_stats.npz")
            if os.path.exists(p):
                z = np.load(p)
                st[mi], pid[mi], adj[mi], geo[mi], cen[mi] = z["static"], z["place_id"], z["adj"], z["geo"], z["centroid"]
                vis[mi] = z["vis_any"]
        self.static, self.place_id, self.adj, self.geo, self.vis, self.cen = t(st), t(pid), t(adj), t(geo), t(vis), t(cen)
        # nonkill mask: frames farther than 2 s from any kill in the same round
        kills = ld("kills.npy")
        kf = np.zeros(self.N, bool)
        if len(kills):
            k = kills[:, 1].astype(np.int64)
            for o in range(-4, 5):
                kk = np.clip(k + o, 0, self.N - 1)
                same = rounds[np.asarray(F[kk, FCI["round_idx"]]).astype(np.int64), 0] == rounds[np.asarray(F[k, FCI["round_idx"]]).astype(np.int64), 0]
                kf[kk[same]] = True
        self.near_kill = t(kf)

    # ------------------------------------------------------------------ sample index
    def sample_index(self, split, stride=1, views=(0, 1), maps=None, max_n=0, seed=0):
        f = torch.arange(self.N, device=self.device)
        ok = (self.split == split) & (((f - self.round_start) % stride) == 0)
        if maps is not None:
            ok &= torch.isin(self.map_idx, torch.as_tensor(maps, device=self.device))
        fr = f[ok]
        idx = torch.cat([torch.stack([fr, torch.full_like(fr, v)], 1) for v in views])
        if max_n and len(idx) > max_n:
            g = torch.Generator(device="cpu").manual_seed(seed)
            idx = idx[torch.randperm(len(idx), generator=g)[:max_n].to(self.device)]
        return idx

    def labels(self, fidx, view):
        tw = self.rounds[self.frame_round[fidx], 1].float()
        return torch.where(view == 0, tw, 1 - tw)

    def future(self, fidx, view, horizon=10):
        """Aux labels: deaths of own / enemy team within the next `horizon` frames, own-player survival."""
        g = torch.minimum(fidx + horizon, self.round_end[fidx])
        a0 = (self.players[fidx, :, PC["flags"]] & 1) > 0; a1 = (self.players[g, :, PC["flags"]] & 1) > 0
        own = torch.where(view[:, None] == 0, torch.arange(10, device=fidx.device)[None] < 5,
                          torch.arange(10, device=fidx.device)[None] >= 5)
        died = a0 & ~a1
        own_d = (died & own).sum(1).float(); en_d = (died & ~own).sum(1).float()
        oi = torch.where(view[:, None] == 0, torch.arange(5, device=fidx.device)[None], torch.arange(5, 10, device=fidx.device)[None])
        surv = a1.gather(1, oi).float(); alive0 = a0.gather(1, oi)
        return own_d, en_d, surv, alive0

    # ------------------------------------------------------------------ features
    def _player_feats(self, p, mi, reg):
        """p: int16 [B,5,20] -> float [B,5,F_PLAYER]."""
        pf = p.float()
        fl = p[..., PC["flags"]].long()
        bits = ((fl[..., None] >> torch.arange(12, device=p.device)) & 1).float()
        wc = torch.as_tensor(WCAT, device=p.device).long()
        prim = Fn.one_hot(wc[p[..., PC["primary_w"]].long().clamp(0, len(WCAT) - 1)], 9).float()
        act = Fn.one_hot(wc[p[..., PC["active_w"]].long().clamp(0, len(WCAT) - 1)], 9).float()
        nd = p[..., PC["nades"]].long()
        nades = torch.stack([(nd & 1), ((nd >> 1) & 3), ((nd >> 3) & 1), ((nd >> 4) & 1), ((nd >> 5) & 1)], -1).float()
        nades[..., 1] /= 2
        yaw = pf[..., PC["yaw50"]] / 50.0 * (np.pi / 180)
        st = self.static[mi[:, None].expand_as(reg), reg.clamp(min=0)]
        f = torch.cat([pf[..., 0:1] / 2000, pf[..., 1:2] / 2000, pf[..., 2:3] / 300, torch.sin(yaw)[..., None],
                       torch.cos(yaw)[..., None], pf[..., PC["hp"]:PC["hp"] + 1] / 100, pf[..., PC["armor"]:PC["armor"] + 1] / 100,
                       bits, prim, act, nades, pf[..., PC["eqval"]:PC["eqval"] + 1] / 5000, pf[..., PC["cash"]:PC["cash"] + 1] / 16000,
                       pf[..., PC["speed"]:PC["speed"] + 1] / 250, (pf[..., PC["fires"]:PC["fires"] + 1] > 0).float(),
                       pf[..., PC["dmg_taken"]:PC["dmg_taken"] + 1] / 100, pf[..., PC["dmg_dealt"]:PC["dmg_dealt"] + 1] / 100,
                       st[..., 2:4]], -1)
        alive = (fl & 1) > 0
        return f * alive[..., None].float(), alive

    def frame_graph(self, fidx, view, mode="student", use_belief=True, use_util=True, use_equip=True):
        """Return dict of per-frame graph inputs for B samples."""
        B = fidx.shape[0]; dev = fidx.device
        mi = self.map_idx[fidx]
        P = self.players[fidx]                                   # [B,10,20]
        ar5 = torch.arange(5, device=dev)
        oi = torch.where(view[:, None] == 0, ar5[None], ar5[None] + 5)
        ei = torch.where(view[:, None] == 0, ar5[None] + 5, ar5[None])
        Po = P.gather(1, oi[..., None].expand(-1, -1, P.shape[-1])); Pe = P.gather(1, ei[..., None].expand(-1, -1, P.shape[-1]))
        o_reg = Po[..., PC["region"]].long(); e_reg_true = Pe[..., PC["region"]].long()
        xo, o_alive = self._player_feats(Po, mi, o_reg)
        xe_true, e_alive = self._player_feats(Pe, mi, e_reg_true)
        if not use_equip:  # ablation: drop equipment / weapon information of everybody
            for x in (xo, xe_true):
                x[..., 19:44] = 0   # weapons (19:37), grenades (37:42), equipment value / cash (42:44)
        rnd = self.frame_round[fidx]
        fr = self.frames[fidx]
        bp_true = Fn.one_hot(torch.where(view == 0, self.rounds[rnd, ROUND_COLS.index("ct_buy")],
                                         self.rounds[rnd, ROUND_COLS.index("t_buy")]).clamp(min=0), 4).float()
        bp_pub = self.buy_prob[rnd].gather(1, (1 - view)[:, None, None].expand(-1, 1, 4)).squeeze(1)
        if mode == "teacher":
            vis = e_alive
            xe = torch.cat([xe_true, vis[..., None].float(), torch.zeros((B, 5, 2), device=dev),
                            xe_true[..., 0:2], bp_true[:, None].expand(-1, 5, -1)], -1)
            e_reg = e_reg_true
        else:
            vis = e_alive & ((Pe[..., PC["spotted_by"]] > 0) | (Pe[..., PC["dmg_taken"]] > 0) | (Pe[..., PC["dmg_dealt"]] > 0))
            be = self.benemy[fidx, view].long() if use_belief else torch.zeros((B, 5, 4), dtype=torch.long, device=dev)
            last = be[..., 0].clamp(max=R_MAX - 1); dt = be[..., 1].float() / 4; amax = be[..., 2].clamp(max=R_MAX - 1); ent = be[..., 3].float() / 40
            cen = self.cen[mi[:, None].expand(-1, 5), amax]; lcen = self.cen[mi[:, None].expand(-1, 5), last]
            pos_src = cen if use_belief else lcen
            xh = torch.zeros_like(xe_true)
            xh[..., 0] = pos_src[..., 0] / 2000; xh[..., 1] = pos_src[..., 1] / 2000; xh[..., 2] = pos_src[..., 2] / 300
            xh[..., 7] = 1.0  # alive bit (kill feed is public)
            xv = xe_true.clone(); xv[..., 42:44] = 0     # enemy equipment value / cash are not public
            xv[..., 37:42] = 0                            # enemy grenade inventory not visible
            xbase = torch.where(vis[..., None], xv, xh) * e_alive[..., None].float()
            xe = torch.cat([xbase, vis[..., None].float(), (dt / 30)[..., None], (ent / 4)[..., None],
                            lcen[..., :2] / 2000, bp_pub[:, None].expand(-1, 5, -1)], -1) * e_alive[..., None].float()
            e_reg = torch.where(vis, e_reg_true, amax if use_belief else last)
        # ---- region nodes
        Rr = torch.arange(R_MAX, device=dev)
        def count(reg, alive):
            oh = Fn.one_hot(reg.clamp(min=0), R_MAX).float() * alive[..., None].float()
            return oh.sum(1)
        own_cnt = count(o_reg, o_alive)
        if mode == "teacher":
            en_vis_cnt = count(e_reg_true, e_alive); mass = en_vis_cnt
        else:
            en_vis_cnt = count(e_reg_true, vis)
            mass = self.bmass[fidx, view].float() / 51.0 if use_belief else torch.zeros_like(own_cnt)
        sm = ((self.smoke[fidx][:, None] >> Rr[None]) & 1).float(); fi = ((self.fire[fidx][:, None] >> Rr[None]) & 1).float()
        if not use_util:
            sm = torch.zeros_like(sm); fi = torch.zeros_like(fi)
        planted = fr[:, FCI["bomb_planted"]]
        breg = fr[:, FCI["bomb_region"]].long().clamp(0, R_MAX - 1)
        bomb_known = (planted > 0) | (view == 0) | torch.full_like(planted, mode == "teacher", dtype=torch.bool)
        bomb = Fn.one_hot(breg, R_MAX).float() * bomb_known[:, None].float()
        xr = torch.cat([self.static[mi], torch.stack([own_cnt / 5, en_vis_cnt / 5, mass / 5, sm, fi, bomb], -1)], -1)
        reg_valid = self.static[mi][..., 10] > 0
        # ---- global node
        sgn = torch.where(view == 0, 1.0, -1.0)
        own_eq = (Po[..., PC["eqval"]].float() * o_alive.float()).sum(1) / 30000
        en_eq = (Pe[..., PC["eqval"]].float() * e_alive.float()).sum(1) / 30000 if mode == "teacher" else torch.zeros_like(own_eq)
        site = Fn.one_hot(fr[:, FCI["bombsite"]].long().clamp(0, 2), 3).float()
        rr = self.rounds[rnd]
        ls_own = torch.where(view == 0, rr[:, RC["t_loss_streak"]], rr[:, RC["ct_loss_streak"]]).float()
        ls_en = torch.where(view == 0, rr[:, RC["ct_loss_streak"]], rr[:, RC["t_loss_streak"]]).float()
        xg = torch.cat([torch.stack([fr[:, FCI["seconds"]] / 115, fr[:, FCI["clock"]] / 115, planted], -1), site,
                        torch.stack([o_alive.float().sum(1) / 5, e_alive.float().sum(1) / 5, own_eq, en_eq], -1),
                        bp_true if mode == "teacher" else bp_pub,
                        torch.stack([sgn * rr[:, RC["score_diff_t"]].float() / 10, rr[:, RC["round_in_half"]].float() / 15,
                                     rr[:, RC["is_ot"]].float(), view.float()], -1),
                        Fn.one_hot(mi, N_MAPS).float(), torch.stack([ls_own / 5, ls_en / 5], -1)], -1)
        return dict(xr=xr, place=self.place_id[mi], reg_valid=reg_valid, xo=xo, o_alive=o_alive, o_reg=o_reg,
                    xe=xe, e_alive=e_alive, e_reg=e_reg, e_vis=vis, xg=xg, map_idx=mi)

    def relations(self, g, use_regions=True):
        """Dense relation masks [B, n_rel, N, N] (bool) and features [B, n_rel, N, N] for the hetero graph."""
        B = g["xr"].shape[0]; dev = g["xr"].device; N = N_NODES; R = R_MAX
        mi = g["map_idx"]
        M = torch.zeros((B, len(REL), N, N), dtype=torch.bool, device=dev)
        Fe = torch.zeros((B, len(REL), N, N), dtype=torch.float32, device=dev)
        rv = g["reg_valid"] & use_regions
        geo = self.geo[mi] / 1000.0
        if use_regions:
            M[:, 0, :R, :R] = self.adj[mi] & rv[:, :, None] & rv[:, None, :]; Fe[:, 0, :R, :R] = -geo
            los = self.vis[mi]
            M[:, 1, :R, :R] = (los > 0.05) & rv[:, :, None] & rv[:, None, :]; Fe[:, 1, :R, :R] = los
            for k, (sl, reg, al) in enumerate(((slice(R, R + 5), g["o_reg"], g["o_alive"]), (slice(R + 5, R + 10), g["e_reg"], g["e_alive"]))):
                d = torch.gather(geo, 1, reg.clamp(min=0)[..., None].expand(-1, -1, R))   # [B,5,R]
                near = (d <= 1.2) & al[..., None] & rv[:, None, :]
                M[:, 2 + k, sl, :R] = near; M[:, 2 + k, :R, sl] = near.transpose(1, 2)
                Fe[:, 2 + k, sl, :R] = -d; Fe[:, 2 + k, :R, sl] = -d.transpose(1, 2)
        oa, ea = g["o_alive"], g["e_alive"]
        def pd(xa, xb):
            return torch.cdist(xa[..., :2] * 2.0, xb[..., :2] * 2.0)  # thousands of units
        M[:, 4, R:R + 5, R:R + 5] = oa[:, :, None] & oa[:, None, :]; Fe[:, 4, R:R + 5, R:R + 5] = -pd(g["xo"], g["xo"])
        M[:, 5, R + 5:R + 10, R + 5:R + 10] = ea[:, :, None] & ea[:, None, :]; Fe[:, 5, R + 5:R + 10, R + 5:R + 10] = -pd(g["xe"], g["xe"])
        vv = self.vis[mi[:, None, None], g["o_reg"].clamp(min=0)[:, :, None], g["e_reg"].clamp(min=0)[:, None, :]]
        oe = oa[:, :, None] & ea[:, None, :]
        M[:, 6, R:R + 5, R + 5:R + 10] = oe; M[:, 6, R + 5:R + 10, R:R + 5] = oe.transpose(1, 2)
        Fe[:, 6, R:R + 5, R + 5:R + 10] = vv; Fe[:, 6, R + 5:R + 10, R:R + 5] = vv.transpose(1, 2)
        alive_nodes = torch.cat([rv, oa, ea, torch.ones((B, 1), dtype=torch.bool, device=dev)], 1)
        M[:, 7, -1, :] = alive_nodes; M[:, 7, :, -1] = alive_nodes
        M[:, 8] = torch.diag_embed(torch.ones((B, N), dtype=torch.bool, device=dev))
        return M, Fe, alive_nodes


def teacher_inputs_from_knowledge(store, g_t, g_s, samp=None):
    """Teacher-layout inputs that contain ONLY own-team-visible information plus a hypothesis for hidden enemies.

    g_t: teacher-mode frame graph, g_s: student-mode graph of the same frames/views; samp [B,5] sampled regions for
    hidden enemies (None -> belief argmax). Hidden enemies get: sampled/argmax position, hp 100, weapon & armour from
    the public buy posterior, no grenades / money; enemy equipment value and buy type are replaced by public
    expectations. Revealed enemies keep their (visible) true state. Used for belief-sampled Teacher CVaR (A7).
    """
    g = dict(g_t)
    B = g_t["xe"].shape[0]; dev = g_t["xe"].device
    hidden = g_s["e_alive"] & ~g_s["e_vis"]
    reg = g_s["e_reg"] if samp is None else torch.where(hidden, samp, g_s["e_reg"])
    mi = g_t["map_idx"]
    c = store.cen[mi[:, None].expand(-1, 5), reg]
    st = store.static[mi[:, None].expand(-1, 5), reg]
    bp = g_s["xg"][:, 10:14]                                     # public buy posterior of the enemy
    buy = (bp[:, 2] + bp[:, 3])[:, None].expand(-1, 5)            # P(semi/full buy)
    xh = torch.zeros_like(g_t["xe"])
    xh[..., 0] = c[..., 0] / 2000; xh[..., 1] = c[..., 1] / 2000; xh[..., 2] = c[..., 2] / 300
    xh[..., 5] = 1.0; xh[..., 6] = buy                            # hp 100, expected armour
    xh[..., 7] = 1.0; xh[..., 8] = buy                            # alive, helmet
    xh[..., 19 + 4] = buy; xh[..., 19 + 1] = 1 - buy              # primary: rifle vs pistol (expected)
    xh[..., 28 + 4] = buy; xh[..., 28 + 1] = 1 - buy              # active weapon
    xh[..., 48:50] = st[..., 2:4]
    xh[..., 50] = 1.0                                             # Teacher was trained with the 'known' flag = 1
    xh[..., 53] = c[..., 0] / 2000; xh[..., 54] = c[..., 1] / 2000
    xh[..., 55:59] = bp[:, None, :]
    xe = torch.where(hidden[..., None], xh, g_t["xe"])
    xe[..., 42:44] = 0.0                                          # enemy money / equipment value are never public
    xe[..., 55:59] = bp[:, None, :]
    xe = xe * g_t["e_alive"][..., None].float()
    g["xe"], g["e_reg"] = xe, reg
    # region dynamic features: enemy counts from revealed + hypothesised positions; bomb as known to our team
    xr = g_t["xr"].clone()
    oh = Fn.one_hot(reg.clamp(min=0), R_MAX).float() * g_t["e_alive"][..., None].float()
    cnt = oh.sum(1) / 5
    xr[..., F_REG_STATIC + 1] = cnt; xr[..., F_REG_STATIC + 2] = cnt
    xr[..., F_REG_STATIC + 5] = g_s["xr"][..., F_REG_STATIC + 5]
    g["xr"] = xr
    xg = g_t["xg"].clone()
    exp_eq = (bp * torch.tensor([0.05, 0.12, 0.45, 0.80], device=dev)).sum(-1)   # ~ team equipment / 30000 by buy type
    xg[:, 9] = exp_eq * g_t["e_alive"].float().sum(1) / 5
    xg[:, 10:14] = bp
    g["xg"] = xg
    return g
