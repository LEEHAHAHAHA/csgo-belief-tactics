"""Multi-agent Monte-Carlo simulator (MAMC) on the tactical region graph, vectorised over rollouts (torch).

State per rollout: 10 agents (region, alive, hp, armor, weapon category, defuser, smoke), bomb (carrier / planted /
site / plant time / plant & defuse progress), active smokes per region, clock, tactic labels.
Step (0.5 s): kills from the learned pair kill-hazard -> plant / defuse progress -> learned movement policy
(hierarchical back-off count model, optionally conditioned on a T-execute / CT-setup cluster) -> smokes -> rules.
Enemy positions at t0 are sampled from the Student's belief (only own-team-visible information), enemy weapons from
the public buy-type posterior.  Rollouts stop at round end or after H seconds, where the simulator value network
(omniscient value on the simulated full state) bootstraps the outcome.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import R_MAX  # noqa: E402
from build_dataset import MAPS, N_TB, FCI, RC  # noqa: E402
from parse_esta import PC, ROUND_COLS  # noqa: E402
from sim_fit import (HazardMLP, ValueMLP, pair_features, sim_state_features, frame_sim_state, player_wcat,  # noqa: E402
                     K_T, K_CT, N_WCAT)

DT = 0.5
ROUND_TIME, BOMB_TIME, PLANT_TIME, DEFUSE_KIT, DEFUSE_NOKIT, SMOKE_TIME = 115.0, 40.0, 3.2, 5.0, 10.0, 18.0
II = torch.tensor([i for i in range(5) for _ in range(5)] + [i for i in range(5, 10) for _ in range(5)])
JJ = torch.tensor([j for _ in range(5) for j in range(5, 10)] + [j for _ in range(5) for j in range(5)])


class Simulator:
    def __init__(self, sim_dir, maps_dir, device="cpu", move="full", duel="learned", hazard_scale=None):
        self.dev = device
        g = np.load(os.path.join(sim_dir, "global.npz"))
        T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=device)
        self.vis, self.geo, self.cen, self.te = T(g["vis"]), T(g["geo"]), T(g["cen"]), T(g["te"])
        self.haz = HazardMLP().to(device); self.haz.load_state_dict(torch.load(os.path.join(sim_dir, "hazard.pt"), map_location=device)); self.haz.eval()
        self.val = ValueMLP().to(device); self.val.load_state_dict(torch.load(os.path.join(sim_dir, "value.pt"), map_location=device)); self.val.eval()
        import json
        info = json.load(open(os.path.join(sim_dir, "fit_info.json")))
        self.hscale = hazard_scale if hazard_scale is not None else info["hazard"].get("hazard_scale", 1.0)
        self.tables = {}
        self.sim_dir, self.maps_dir = sim_dir, maps_dir
        self.move, self.duel = move, duel
        self.mean_hazard = info["hazard"].get("val_kills_per_frame", 0.035) / 50.0
        self.neural = None
        if move == "neural":
            from belief import NeuralKernel
            ck = os.path.join(os.path.dirname(sim_dir), "neural_belief_s0", "kernel.pt")
            self.neural = NeuralKernel().to(device); self.neural.load_state_dict(torch.load(ck, map_location=device)); self.neural.eval()

    def map_tables(self, mi):
        if mi in self.tables:
            return self.tables[mi]
        z = np.load(os.path.join(self.sim_dir, f"{MAPS[mi]}.npz"))
        st = np.load(os.path.join(self.maps_dir, f"{MAPS[mi]}_stats.npz"))
        T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=self.dev, dtype=torch.float32)
        R = R_MAX
        adj = torch.as_tensor(st["adj"], device=self.dev) | torch.eye(R, dtype=torch.bool, device=self.dev)
        valid = torch.as_tensor(st["static"][:, 10] > 0, device=self.dev)
        site_reg = torch.as_tensor((st["static"][:, 6] + st["static"][:, 7]) > 0, device=self.dev)
        site_of = torch.as_tensor(np.where(st["static"][:, 6] > 0, 1, np.where(st["static"][:, 7] > 0, 2, 0)), device=self.dev)
        tb_ = {"full": T(z["full"]).reshape(-1, R, R), "tac_t": T(z["tac_t"]), "tac_ct": T(z["tac_ct"]), "unc": T(z["unc"]),
               "smoke_rate": T(z["smoke_rate"]), "smoke_land": T(z["smoke_land"]), "plant_hazard": float(z["plant_hazard"]),
               "wbuy": T(z["wbuy"]), "smoke_hold": T(z["smoke_hold"]), "adj": adj, "valid": valid, "site_reg": site_reg,
               "site_of": site_of, "tac_prior_t": T(z["tac_prior_t"]), "tac_prior_ct": T(z["tac_prior_ct"])}
        # base kernel [side, tb, R, R] = full counts summed over site/adv/role
        full = T(z["full"])
        tb_["base"] = full.sum((2, 3, 4))
        self.tables[mi] = tb_
        return tb_

    # ------------------------------------------------------------------ movement
    def _move_probs(self, tb_, st, side, ag):
        """Next-region distribution for agent slot ag of all rollouts: [S, R]."""
        R = R_MAX
        r = st["reg"][:, ag]
        adjr = tb_["adj"][r].float()                                     # [S,R]
        if self.move == "neural":
            # learned GNN transition kernel (the neural belief kernel, trained on true region transitions)
            if mi_key := ("neural_h", int(st["mi"][0])):
                if mi_key not in self.tables:
                    from belief import map_stats_tensors
                    ms = map_stats_tensors(os.path.join(self.maps_dir, f"{MAPS[mi_key[1]]}_stats.npz"), self.dev)
                    self.tables[mi_key] = (self.neural.region_embed(ms["static"], ms["place_id"], ms["adj"]),
                                           ms["adj"] | torch.eye(R, dtype=torch.bool, device=self.dev), ms["geo"] / 250.0)
                h, sup, geo_s = self.tables[mi_key]
            a_ = st["alive"].float()
            own = a_[:, :5].sum(1) if side == 0 else a_[:, 5:].sum(1); opp = a_[:, 5:].sum(1) if side == 0 else a_[:, :5].sum(1)
            ctx = torch.cat([Fn.one_hot(st["tb"], N_TB).float(), (st["t"] / 115.0)[:, None], st["planted"].float()[:, None],
                             (opp / 5)[:, None], (own / 5)[:, None], torch.full_like(st["t"][:, None], float(side == 0))], -1)
            Kt = self.neural(h, ctx, sup, geo_s)                              # [S,R,R]
            return Kt[torch.arange(r.shape[0], device=self.dev), r] * tb_["valid"][None].float() + 1e-12
        if self.move == "uncond":
            c = tb_["unc"][side][r]
            return (c + 0.5 * adjr) / (c + 0.5 * adjr).sum(-1, keepdim=True)
        tb = st["tb"]
        planted = st["planted"]
        site3 = torch.where(planted, st["site"], torch.zeros_like(st["site"])).clamp(0, 2)
        a = st["alive"].float()
        nt, nc = a[:, :5].sum(1), a[:, 5:].sum(1)
        adv = (torch.sign((nt - nc) * (1 if side == 0 else -1)) + 1).long()
        role = (st["carrier"] == ag).long() if side == 0 else torch.zeros_like(r)
        idx = ((((side * N_TB + tb) * 3 + site3) * 3 + adv) * 2 + role) * R + r
        cf = tb_["full"].reshape(-1, R)[idx]                              # [S,R]
        cb = tb_["base"][side][tb, r]                                     # [S,R]
        pb = (cb + 0.5 * adjr) / (cb + 0.5 * adjr).sum(-1, keepdim=True)
        nf = cf.sum(-1, keepdim=True); lf = nf / (nf + 5.0)
        p = lf * cf / nf.clamp(min=1e-9) + (1 - lf) * pb
        # tactic conditioning (pre-plant, first 60 s)
        pre = (~planted) & (tb <= 2)
        if side == 0:
            ct_ = tb_["tac_t"][st["tac_t"], tb.clamp(max=2), r]
        else:
            ct_ = tb_["tac_ct"][st["tac_ct"], tb.clamp(max=2), r]
        nc_ = ct_.sum(-1, keepdim=True); lc = (nc_ / (nc_ + 5.0)) * pre[:, None].float()
        p = lc * ct_ / nc_.clamp(min=1e-9) + (1 - lc) * p
        return p * tb_["valid"][None].float() + 1e-12

    # ------------------------------------------------------------------ init from real frames
    def init_states(self, P, F, rounds, fidx, view, n_roll, enemy_belief=None, mode="belief", buy_prob=None, rng=None, last_reg=None, last_dt=None):
        """Replicate each real frame n_roll times. enemy_belief: [n_states, 5, R] for the enemy slots of `view`."""
        g = torch.Generator(device="cpu").manual_seed(0) if rng is None else rng
        mi_np = rounds[np.asarray(F[fidx, FCI["round_idx"]]).astype(np.int64), RC["map_idx"]]
        st0 = frame_sim_state(P, F, rounds, fidx, mi_np)
        S = len(fidx) * n_roll
        rep = lambda x: x.repeat_interleave(n_roll, 0).to(self.dev)
        st = {k: rep(v) for k, v in st0.items()}
        p = np.asarray(P[fidx])
        fl = p[:, :, PC["flags"]].astype(np.int64)
        carrier = np.where((((fl[:, :5] >> 3) & 1) > 0).any(1), np.argmax(((fl[:, :5] >> 3) & 1) > 0, 1), -1)
        st["carrier"] = rep(torch.as_tensor(carrier))
        st["smokes"] = rep(torch.as_tensor((p[:, :, PC["nades"]].astype(np.int64) & 1)))
        st["plant_prog"] = torch.zeros(S, device=self.dev); st["defuse_prog"] = torch.zeros(S, device=self.dev)
        st["smoke_reg"] = torch.zeros((S, R_MAX), device=self.dev)
        st["done"] = torch.zeros(S, dtype=torch.bool, device=self.dev); st["outcome"] = torch.zeros(S, device=self.dev)
        st["tb"] = torch.zeros(S, dtype=torch.long, device=self.dev)
        f_np = np.asarray(F[fidx])
        st["bomb_reg"] = rep(torch.as_tensor(np.where(f_np[:, FCI["bomb_planted"]] > 0, f_np[:, FCI["bomb_region"]], -1).astype(np.int64)))
        en = list(range(5, 10)) if view == 0 else list(range(0, 5))
        vis = ((p[:, :, PC["spotted_by"]] > 0) | (p[:, :, PC["dmg_taken"]] > 0) | (p[:, :, PC["dmg_dealt"]] > 0))
        mi = int(mi_np[0]); tb_ = self.map_tables(mi)
        if mode != "true":
            vis_t = rep(torch.as_tensor(vis[:, en]))                                # [S,5]
            if mode == "belief":
                b = enemy_belief.to(self.dev).repeat_interleave(n_roll, 0)          # [S,5,R]
            else:  # reach-uniform from last seen
                lr = rep(torch.as_tensor(last_reg)); ldt = rep(torch.as_tensor(last_dt))
                reach = self.geo[mi][lr] <= (ldt * 250.0 * 1.1 + 300.0)[..., None]
                b = (reach & tb_["valid"]).float() + 1e-9
            b = b / b.sum(-1, keepdim=True)
            samp = torch.multinomial(b.reshape(-1, R_MAX).cpu(), 1, generator=g).reshape(S, 5).to(self.dev)
            for k, e in enumerate(en):
                hid = ~vis_t[:, k]
                st["reg"][:, e] = torch.where(hid, samp[:, k], st["reg"][:, e])
                st["hp"][:, e] = torch.where(hid, torch.full_like(st["hp"][:, e], 100.0), st["hp"][:, e])
            # hidden enemy equipment from the public buy posterior
            side_e = 1 if view == 0 else 0
            bp = buy_prob[np.asarray(F[fidx, FCI["round_idx"]]).astype(np.int64), side_e]           # [n,4]
            bp_t = rep(torch.as_tensor(bp, dtype=torch.float32))
            bt = torch.multinomial(bp_t.cpu() + 1e-6, 1, generator=g).squeeze(1).to(self.dev)        # [S]
            wdist = tb_["wbuy"][side_e][bt]                                                         # [S,9]
            for k, e in enumerate(en):
                hid = ~vis_t[:, k]
                w = torch.multinomial(wdist.cpu(), 1, generator=g).squeeze(1).to(self.dev)
                st["wc"][:, e] = torch.where(hid, w, st["wc"][:, e])
                st["arm"][:, e] = torch.where(hid, bt >= 2, st["arm"][:, e])
                sm = (torch.rand(S, generator=g).to(self.dev) < tb_["smoke_hold"][side_e][bt]).long()
                st["smokes"][:, e] = torch.where(hid, sm, st["smokes"][:, e])
        st["tac_t"] = torch.multinomial(tb_["tac_prior_t"].cpu().expand(S, -1), 1, replacement=True, generator=g).squeeze(1).to(self.dev)
        st["tac_ct"] = torch.multinomial(tb_["tac_prior_ct"].cpu().expand(S, -1), 1, replacement=True, generator=g).squeeze(1).to(self.dev)
        st["mi"] = torch.full((S,), mi, dtype=torch.long, device=self.dev)
        st["reg"] = st["reg"].long(); st["wc"] = st["wc"].long(); st["site"] = st["site"].long()
        return st

    # ------------------------------------------------------------------ dynamics
    @torch.no_grad()
    def step(self, st, gen):
        S = st["reg"].shape[0]; dev = self.dev
        mi = int(st["mi"][0]); tb_ = self.map_tables(mi)
        live = ~st["done"]
        st["tb"] = torch.where(st["planted"], torch.full_like(st["tb"], 4),
                               torch.bucketize(st["t"], torch.tensor([20.0, 40.0, 60.0], device=dev), right=True))
        a = st["alive"]
        # ---- kills
        ii, jj = II.to(dev), JJ.to(dev)
        reg_i, reg_j = st["reg"][:, ii], st["reg"][:, jj]
        smk = st["smoke_reg"] > 0
        pair_ok = a[:, ii] & a[:, jj] & live[:, None]
        if self.duel == "const":
            h = torch.full(reg_i.shape, self.mean_hazard, device=dev) * (self.vis[mi][reg_i, reg_j] > 0.0005).float() * 5.0
        else:
            cen = self.cen[mi][st["reg"]]                                                     # [S,10,3]
            d = torch.cdist(cen[..., :2], cen[..., :2])                                       # [S,10,10]
            own = torch.zeros(10, 10, dtype=torch.bool, device=dev); own[:5, :5] = True; own[5:, 5:] = True
            near = (d < 1000) & a[:, None, :] & a[:, :, None]
            sup = (near & own[None]).sum(-1).float() - 1                                       # teammates near each agent
            x = pair_features(reg_i, reg_j, st["wc"][:, ii], st["wc"][:, jj], st["hp"][:, ii], st["hp"][:, jj], st["arm"][:, jj],
                              (ii >= 5).long()[None].expand(S, -1), st["tb"][:, None].expand(-1, 50), st["planted"][:, None].expand(-1, 50),
                              sup[:, ii].clamp(min=0), sup[:, jj].clamp(min=0), smk.gather(1, reg_i), smk.gather(1, reg_j),
                              self.vis, self.geo, self.cen, self.te, st["mi"][:, None].expand(-1, 50))
            h = torch.sigmoid(self.haz(x)) * self.hscale
        h = h.clamp(max=0.9) * pair_ok.float()
        ev = torch.rand(h.shape, generator=gen, device=dev) < h
        kj = torch.zeros((S, 10), device=dev).scatter_add(1, jj[None].expand(S, -1), ev.float()) > 0
        st["kills"] = st.get("kills", torch.zeros(S, device=dev)) + kj.float().sum(1)
        st["alive"] = a & ~kj
        a = st["alive"]
        # bomb carrier death -> nearest alive T picks it up (simplification)
        carr = st["carrier"]
        cdead = (carr >= 0) & ~a.gather(1, carr.clamp(min=0)[:, None]).squeeze(1) & ~st["planted"]
        if bool(cdead.any()):
            dd = self.geo[mi][st["reg"].gather(1, carr.clamp(min=0)[:, None]).squeeze(1)][torch.arange(S, device=dev)[:, None], st["reg"][:, :5]]
            dd = dd.masked_fill(~a[:, :5], 1e9)
            newc = torch.where(a[:, :5].any(1), dd.argmin(1), torch.full_like(carr, -1))
            st["carrier"] = torch.where(cdead, newc, carr)
            st["plant_prog"] = torch.where(cdead, torch.zeros_like(st["plant_prog"]), st["plant_prog"])
        # ---- plant
        carr = st["carrier"]
        c_reg = st["reg"].gather(1, carr.clamp(min=0)[:, None]).squeeze(1)
        can = live & (carr >= 0) & ~st["planted"] & tb_["site_reg"][c_reg]
        start = can & (st["plant_prog"] == 0) & (torch.rand(S, generator=gen, device=dev) < tb_["plant_hazard"])
        planting = can & ((st["plant_prog"] > 0) | start)
        st["plant_prog"] = torch.where(planting, st["plant_prog"] + DT, torch.where(can, st["plant_prog"], torch.zeros_like(st["plant_prog"])))
        done_plant = planting & (st["plant_prog"] >= PLANT_TIME)
        st["planted"] = st["planted"] | done_plant
        st["site"] = torch.where(done_plant, tb_["site_of"][c_reg], st["site"])
        st["t_plant"] = torch.where(done_plant, st["t"], st["t_plant"])
        st["bomb_reg"] = torch.where(done_plant, c_reg, st.get("bomb_reg", torch.full_like(c_reg, -1)))
        # ---- defuse: an alive CT in the bomb region with no alive T there
        breg = st["bomb_reg"]
        if bool(st["planted"].any()):
            in_b = (st["reg"] == breg[:, None]) & a & (breg[:, None] >= 0)
            ct_in = in_b[:, 5:].any(1); t_in = in_b[:, :5].any(1)
            kit = (in_b[:, 5:] & st["defuser"][:, 5:]).any(1)
            dfz = live & st["planted"] & ct_in & ~t_in
            st["defuse_prog"] = torch.where(dfz, st["defuse_prog"] + DT, torch.zeros_like(st["defuse_prog"]))
            need = torch.where(kit, DEFUSE_KIT, DEFUSE_NOKIT)
            defused = dfz & (st["defuse_prog"] >= need)
        else:
            defused = torch.zeros(S, dtype=torch.bool, device=dev)
        # ---- movement (planting carrier and defusing CT stay)
        newreg = st["reg"].clone()
        for ag in range(10):
            side = 0 if ag < 5 else 1
            pm = self._move_probs(tb_, st, side, ag)
            nr = torch.multinomial(pm, 1, generator=gen).squeeze(1)
            stay = ~a[:, ag] | (planting & (carr == ag)) | (st["defuse_prog"] > 0) & (side == 1) & (st["reg"][:, ag] == breg)
            newreg[:, ag] = torch.where(stay | ~live, st["reg"][:, ag], nr)
        st["reg"] = newreg
        # ---- smokes
        st["smoke_reg"] = (st["smoke_reg"] - DT).clamp(min=0)
        for side, sl in ((0, slice(0, 5)), (1, slice(5, 10))):
            rate = tb_["smoke_rate"][side][st["tb"]]                                          # [S]
            throw = (torch.rand((S, 5), generator=gen, device=dev) < rate[:, None]) & (st["smokes"][:, sl] > 0) & a[:, sl] & live[:, None]
            if bool(throw.any()):
                land = torch.multinomial(tb_["smoke_land"][side][st["tb"]], 5, replacement=True, generator=gen)
                st["smoke_reg"].scatter_(1, land, torch.where(throw, torch.full(throw.shape, SMOKE_TIME, device=dev),
                                                              st["smoke_reg"].gather(1, land)))
                st["smokes"][:, sl] = st["smokes"][:, sl] - throw.long()
        # ---- clock and rules
        st["t"] = st["t"] + DT * live.float()
        a = st["alive"]
        t_dead = ~a[:, :5].any(1); ct_dead = ~a[:, 5:].any(1)
        exploded = st["planted"] & (st["t"] - st["t_plant"] >= BOMB_TIME)
        timeout = ~st["planted"] & (st["t"] >= ROUND_TIME)
        t_win = live & (ct_dead | exploded) & ~defused
        ct_win = live & ~t_win & (defused | (t_dead & ~st["planted"]) | timeout)
        st["outcome"] = torch.where(t_win, torch.ones_like(st["outcome"]), torch.where(ct_win, torch.zeros_like(st["outcome"]), st["outcome"]))
        st["done"] = st["done"] | t_win | ct_win
        return st

    @torch.no_grad()
    def value(self, st):
        carr_alive = (st["carrier"] >= 0) & st["alive"].gather(1, st["carrier"].clamp(min=0)[:, None]).squeeze(1)
        x = sim_state_features(st["reg"], st["alive"], st["hp"], st["arm"], st["wc"], st["defuser"], carr_alive, st["t"],
                               st["planted"], st["site"], st["t_plant"], st["defuse_prog"], st["mi"])
        return torch.sigmoid(self.val(x))

    @torch.no_grad()
    def rollout(self, st, horizon=20.0, seed=0, max_time=160.0):
        """Advance until done or `horizon` seconds; returns P(T wins) per rollout (bootstrapped if truncated)."""
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        t0 = st["t"].clone()
        if "bomb_reg" not in st:
            st["bomb_reg"] = torch.where(st["planted"], st["reg"].gather(1, st["carrier"].clamp(min=0)[:, None]).squeeze(1), torch.full_like(st["carrier"], -1))
        steps = int(np.ceil((horizon if horizon else max_time) / DT))
        for _ in range(steps):
            if bool(st["done"].all()):
                break
            st = self.step(st, gen)
        v = self.value(st) if horizon else torch.full_like(st["outcome"], 0.5)
        return torch.where(st["done"], st["outcome"], v), st
