"""Coach-facing tool: real-time advice and post-match review of one CS:GO round (CPU; own-team-visible inputs only).

  # list candidate test rounds on a map (largest non-kill swings first)
  python3 code/review_tool.py find --map de_inferno --side T --n 10
  # post-match review: win-probability curve, non-kill turning points, belief / attribution maps, tactic evaluation
  python3 code/review_tool.py review --round_idx 35389 --side T --out_dir results/tool/case1
  # real-time advice at t seconds after freeze end: uses only frames <= t (no future, no hidden enemy state)
  python3 code/review_tool.py realtime --round_idx 35389 --side T --t 30 --out_dir results/tool/case1_rt

Outputs (out_dir): advice.json (machine-readable advice / review), review_panel.{pdf,png} (review) or realtime_panel.{pdf,png},
tactic_map.{pdf,png} (map schematic: region nodes, own players + view cones, enemy belief contours, support / threat
edges from Integrated-Gradients region attribution, counterfactual moves, Monte-Carlo rollout density, candidate-tactic
win-probability distribution). Information boundary: the Student model, the belief filter, the attribution, the POS
search and the simulator initialisation only read own-team state, exposed enemies (spotted or exchanging damage),
public information and sound cues up to the query frame. True hidden-enemy positions are drawn only in post-match
review mode (hollow markers, label 'revealed after round') and never enter any computation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, write_json  # noqa: E402
from features import Store  # noqa: E402
from eval_tools import load_run, integrated_gradients, forward_with, candidate_moves  # noqa: E402
from build_dataset import FCI, RC, MAPS  # noqa: E402
from parse_esta import ROUND_COLS, PC, BUY_TYPES  # noqa: E402
from geometry import R_MAX  # noqa: E402

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Tool:
    def __init__(self, run="student_gatv2_s0", threads=8, config=None):
        torch.set_num_threads(threads)
        os.chdir(EXP)
        self.cfg = load_config(config)
        self.dev = "cpu"
        self.store = Store(self.cfg["paths"]["processed"], device="cpu", belief_variant=self.cfg["belief"]["kernel"])
        self.model, self.mcfg, mj = load_run(self.cfg, run, "cpu")
        self.T = float(mj["temperature"]); self.run = run
        self.rounds = self.store.rounds_np
        self.kills = np.load(os.path.join(self.cfg["paths"]["processed"], "kills.npy"))
        self._ctx = self._sim = None

    # ------------------------------------------------------------------ pieces
    def round_frames(self, ri):
        s, n = int(self.rounds[ri, ROUND_COLS.index("frame_start")]), int(self.rounds[ri, ROUND_COLS.index("n_frames")])
        return np.arange(s, s + n)

    def sec(self, fr):
        return self.store.frames[torch.as_tensor(fr), FCI["seconds"]].numpy()

    @torch.no_grad()
    def wp(self, fr, view, bs=256):
        idx = torch.stack([torch.as_tensor(fr), torch.full((len(fr),), view)], 1)
        lg = torch.cat([forward_with(self.model, self.store, idx[c:c + bs], "student", self.mcfg, self.cfg["data"])["logit"] for c in range(0, len(idx), bs)])
        return torch.sigmoid(lg / self.T).numpy()

    def turning_points(self, fr, wp, view, thr=0.03):
        kf = set(self.kills[:, 1].astype(np.int64).tolist())
        sec = self.sec(fr); out = []
        for k in range(2, len(fr)):
            d = float(wp[k] - wp[k - 2])
            if abs(d) < thr:
                continue
            near = any((int(fr[k]) + o) in kf for o in range(-3, 2))
            g0 = self.store.frame_graph(torch.tensor([fr[k - 2]]), torch.tensor([view])); g1 = self.store.frame_graph(torch.tensor([fr[k]]), torch.tensor([view]))
            cues = []
            if int(g1["e_vis"].sum()) > int(g0["e_vis"].sum()): cues.append("enemy_revealed")
            if int(g1["e_vis"].sum()) < int(g0["e_vis"].sum()): cues.append("enemy_lost")
            if float(g1["xr"][0, :, 15].sum()) > float(g0["xr"][0, :, 15].sum()): cues.append("smoke_landed")
            if float(g1["xr"][0, :, 16].sum()) > float(g0["xr"][0, :, 16].sum()): cues.append("fire_landed")
            if bool(g1["xg"][0, 2] > g0["xg"][0, 2]): cues.append("bomb_planted")
            if not torch.equal(g1["o_reg"], g0["o_reg"]): cues.append("own_rotation")
            out.append({"k": k, "frame": int(fr[k]), "sec": float(sec[k]), "dWP": d, "kill": bool(near), "cues": cues})
        return out

    def ctx(self):
        if self._ctx is None:
            from simulate import Ctx
            from simulator import Simulator
            self._ctx = Ctx(self.cfg, "cpu")
            self._sim = Simulator(os.path.join(self.cfg["paths"]["checkpoints"], "sim"), self.cfg["paths"]["maps"], device="cpu")
        return self._ctx, self._sim

    def explain(self, f, view, names, pos_threshold=0.0):
        """Belief, region attribution, POS suggestions at frame f (own-team-visible inputs)."""
        b = torch.tensor([[int(f), view]])
        I = integrated_gradients(self.model, self.store, b, self.mcfg, self.cfg["data"])[0].detach().numpy()   # [6,R]
        g = self.store.frame_graph(b[:, 0], b[:, 1])
        with torch.no_grad():
            v0 = float(torch.sigmoid(forward_with(self.model, self.store, b, "student", self.mcfg, self.cfg["data"])["logit"] / self.T))
        ctx, _ = self.ctx()
        bel, lr, ldt = ctx.beliefs_at(np.array([int(f)]), view)
        bel = bel[0].numpy()                                                    # [5,R] per enemy slot
        e_vis = g["e_vis"][0].numpy().astype(bool); e_alive = g["e_alive"][0].numpy().astype(bool)
        players = []
        for p in range(5):
            if not bool(g["o_alive"][0, p]):
                continue
            cand = candidate_moves(self.store, g, self.store.map_idx[b[:, 0]], p)[0]
            best = (v0, int(g["o_reg"][0, p]))
            for r in torch.where(cand)[0].tolist():
                def edit(gg, MM, FF, p=p, r=r):
                    gg = dict(gg); xo = gg["xo"].clone(); oreg = gg["o_reg"].clone(); xr = gg["xr"].clone()
                    c = self.store.cen[gg["map_idx"], r]
                    xo[:, p, 0] = c[:, 0] / 2000; xo[:, p, 1] = c[:, 1] / 2000; xo[:, p, 2] = c[:, 2] / 300
                    xr[0, oreg[0, p].clamp(min=0), 12] -= 0.2; xr[0, r, 12] += 0.2; oreg[:, p] = r
                    gg["xo"], gg["o_reg"], gg["xr"] = xo, oreg, xr
                    M2, F2, _ = self.store.relations(gg, use_regions=self.mcfg["use_regions"]); return gg, M2, F2
                with torch.no_grad():
                    v1 = float(torch.sigmoid(forward_with(self.model, self.store, b, "student", self.mcfg, self.cfg["data"], edit)["logit"] / self.T))
                if v1 > best[0]:
                    best = (v1, r)
            order = np.argsort(-np.abs(I[p]))[:3]
            players.append({"slot": p, "region": int(g["o_reg"][0, p]), "region_name": names[int(g["o_reg"][0, p])], "POS": v0 - best[0],
                            "suggest_region": best[1], "suggest_region_name": names[best[1]], "suggest_WP": best[0],
                            "top_influences": [{"region": names[int(r)], "I": float(I[p, r])} for r in order]})
        return {"frame": int(f), "WP": v0, "I": I, "belief": bel, "e_vis": e_vis, "e_alive": e_alive, "players": players,
                "last_seen_region": lr[0].tolist(), "dt_since_seen": ldt[0].tolist()}

    def tactics(self, f, view, n_cfg=16, n_per=16, horizon=None, seed=0):
        """Every candidate tactic from frame f: per-belief-configuration WP, mean, CVaR10%, rollout occupancy."""
        from sim_fit import K_T, K_CT
        ctx, sim = self.ctx()
        if horizon is None:
            hp = os.path.join(self.cfg["paths"]["results"], "tactic_horizon.txt")
            horizon = float(open(hp).read().strip()) if os.path.exists(hp) else 10.0
        f0 = np.array([int(f)]); bel, lr, ldt = ctx.beliefs_at(f0, view)
        K = K_T if view == 0 else K_CT
        st = sim.init_states(ctx.P, ctx.F, ctx.rounds, f0, view, n_cfg, enemy_belief=bel, mode="belief", buy_prob=ctx.buy,
                             rng=torch.Generator().manual_seed(seed))
        st = {k: (v.repeat_interleave(K * n_per, 0) if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n_cfg else v) for k, v in st.items()}
        key = "tac_t" if view == 0 else "tac_ct"
        st[key] = (torch.arange(n_cfg * K * n_per) // n_per) % K
        tac_of = st[key].clone()
        # rollout with occupancy recording (same dynamics as Simulator.rollout)
        from simulator import DT
        gen = torch.Generator(device="cpu").manual_seed(seed)
        if "bomb_reg" not in st:
            st["bomb_reg"] = torch.where(st["planted"], st["reg"].gather(1, st["carrier"].clamp(min=0)[:, None]).squeeze(1), torch.full_like(st["carrier"], -1))
        own = slice(0, 5) if view == 0 else slice(5, 10); en = slice(5, 10) if view == 0 else slice(0, 5)
        occ_own = torch.zeros((K, R_MAX)); occ_en = torch.zeros((K, R_MAX))
        for _ in range(int(np.ceil(horizon / DT))):
            if bool(st["done"].all()):
                break
            st = sim.step(st, gen)
            for side_sl, occ in ((own, occ_own), (en, occ_en)):
                reg = st["reg"][:, side_sl]; al = st["alive"][:, side_sl] & ~st["done"][:, None]
                w = al.float(); idx = tac_of[:, None].expand_as(reg) * R_MAX + reg.clamp(min=0)
                occ.view(-1).index_add_(0, idx.reshape(-1), w.reshape(-1))
        v = sim.value(st)
        pT = torch.where(st["done"], st["outcome"], v)
        p_our = (pT if view == 0 else 1 - pT).reshape(n_cfg, K, n_per).mean(2).numpy()     # [n_cfg,K]
        q = max(1, int(np.ceil(0.1 * n_cfg)))
        wp = p_our.mean(0); cvar = np.sort(p_our, 0)[:q].mean(0)
        occ_own = (occ_own / occ_own.sum(1, keepdim=True).clamp(min=1)).numpy(); occ_en = (occ_en / occ_en.sum(1, keepdim=True).clamp(min=1)).numpy()
        return {"wp": wp, "cvar10": cvar, "per_cfg": p_our, "occ_own": occ_own, "occ_en": occ_en, "horizon": horizon, "K": K}

    def tactic_names(self, mname, view, names_place):
        z = np.load(os.path.join(self.cfg["paths"]["checkpoints"], "sim", f"{mname}.npz"))
        cen = z["km_t"] if view == 0 else z["km_c"]
        out = []
        for k, c in enumerate(cen):
            w = c ** 2; agg = {}
            for r, pl in enumerate(names_place):
                if "Spawn" in pl:
                    continue
                agg[pl] = agg.get(pl, 0.0) + float(w[r])
            out.append(sorted(agg, key=lambda x: -agg[x]))
        names = []
        for k, top in enumerate(out):   # two dominant places; a third one when two plans would share a name
            n = 2
            while n < len(top) and sum(o[:n] == top[:n] for o in out) > 1:
                n += 1
            names.append(f"{'T' if view == 0 else 'CT'}{k + 1}: {'/'.join(top[:n])}")
        return names

    def actual_tactic(self, mname, ri):
        from sim_fit import assign_tactics
        ctx, _ = self.ctx()
        return assign_tactics(mname, ctx.P, ctx.F, ctx.rounds, np.array([ri]), os.path.join(self.cfg["paths"]["checkpoints"], "sim"))[0]


def round_info(tool, ri, view):
    r = tool.rounds[ri]
    import pandas as pd
    demos = pd.read_csv(os.path.join(tool.cfg["paths"]["processed"], "demos.csv"))
    d = demos.iloc[int(r[RC["demo_idx"]])]
    y = int(r[1]) if view == 0 else 1 - int(r[1])
    return {"round_idx": int(ri), "map": MAPS[int(r[RC["map_idx"]])], "round_num": int(r[0]), "side": "T" if view == 0 else "CT",
            "our_win": y, "match": str(d["matchName"]), "competition": str(d["competitionName"]), "demoId": str(d["demoId"]),
            "split": int(r[RC["split"]]), "t_buy": BUY_TYPES[int(r[ROUND_COLS.index("t_buy")])], "ct_buy": BUY_TYPES[int(r[ROUND_COLS.index("ct_buy")])],
            "score_T_CT": [int(r[ROUND_COLS.index("t_score")]), int(r[ROUND_COLS.index("ct_score")])]}


def player_state(tool, f, view):
    P = tool.store.players[int(f)].numpy().astype(np.float64)
    own = slice(0, 5) if view == 0 else slice(5, 10); en = slice(5, 10) if view == 0 else slice(0, 5)
    alive = (P[:, PC["flags"]].astype(np.int64) & 1) > 0
    return {"own": {"x": P[own, PC["x"]], "y": P[own, PC["y"]], "yaw": P[own, PC["yaw50"]] / 50.0, "alive": alive[own]},
            "en": {"x": P[en, PC["x"]], "y": P[en, PC["y"]], "yaw": P[en, PC["yaw50"]] / 50.0, "alive": alive[en]}}


def advice_text(ex, names, tac=None, tac_names=None, actual=None):
    msgs = []
    for p in sorted(ex["players"], key=lambda q: q["POS"]):
        if p["POS"] < -0.005:
            msgs.append(f"Player slot {p['slot'] + 1}: move {p['region_name']} -> {p['suggest_region_name']} (+{-100 * p['POS']:.1f} pp win probability)")
    mass = ex["belief"].sum(0)
    top = np.argsort(-mass)[:3]
    msgs.append("Most likely enemy regions: " + ", ".join(f"{names[int(r)]} ({mass[r]:.2f} players)" for r in top))
    I = ex["I"][5]; neg = np.argsort(I)[:2]; pos = np.argsort(-I)[:2]
    thr = 0.05 * max(np.abs(I).max(), 1e-9)
    if any(I[r] < -thr for r in neg):
        msgs.append("Largest threats: " + ", ".join(f"{names[int(r)]} ({I[r]:+.3f})" for r in neg if I[r] < -thr))
    if any(I[r] > thr for r in pos):
        msgs.append("Largest support: " + ", ".join(f"{names[int(r)]} ({I[r]:+.3f})" for r in pos if I[r] > thr))
    if tac is not None:
        k = int(np.argmax(tac["wp"]))
        msgs.append(f"Simulator ({tac['horizon']:.0f} s): best tactic {tac_names[k]} (WP {tac['wp'][k]:.3f}, CVaR10% {tac['cvar10'][k]:.3f})"
                    + (f"; executed {tac_names[actual]} (WP {tac['wp'][actual]:.3f})" if actual is not None else ""))
    return msgs


def serial_ex(ex, names):
    I = ex["I"]; mass = ex["belief"].sum(0)
    return {"frame": ex["frame"], "WP": ex["WP"],
            "win_attribution_top": [{"region": names[int(r)], "I": float(I[5, r])} for r in np.argsort(-np.abs(I[5]))[:8]],
            "enemy_belief_top": [{"region": names[int(r)], "expected_players": float(mass[r])} for r in np.argsort(-mass)[:6]],
            "exposed_enemies": int(ex["e_vis"].sum()), "players": ex["players"]}


# ------------------------------------------------------------------ figures
def draw_tactic_map(tool, mv, ex, ps, view, ax, show_truth=False, top_edges=1, label_places=None, move_labels=True):
    from mapviz import C
    names = mv.region_name
    I = ex["I"]; mass = ex["belief"].sum(0)[: mv.n]
    win = I[5, : mv.n]; s = 18 + 260 * np.abs(win) / max(np.abs(win).max(), 1e-9)
    big = np.abs(win) >= 0.08 * max(np.abs(win).max(), 1e-9)
    col = [("#7F9CE0" if w > 0 else "#E58A93") if bg else "#B8C2D3" for w, bg in zip(win, big)]
    mv.base(ax, labels=True, label_places=label_places, node_size=s, node_color=col)
    mv.belief(ax, mass)
    px, py = mv.players(ax, ps["own"]["x"], ps["own"]["y"], ps["own"]["yaw"], ps["own"]["alive"])
    epx, epy = mv.to_px(ps["en"]["x"], ps["en"]["y"])
    for k in range(5):
        if ps["en"]["alive"][k] and ex["e_vis"][k]:
            ax.scatter([epx[k]], [epy[k]], s=28, c=C["enemy"], marker="D", edgecolors="white", linewidths=0.6, zorder=6)
        elif ps["en"]["alive"][k] and show_truth:
            ax.scatter([epx[k]], [epy[k]], s=26, facecolors="none", edgecolors=C["enemy_dark"], marker="X", linewidths=0.8, zorder=6)
    amax = max(np.abs(I[:5, : mv.n]).max(), 1e-9)
    for p in range(5):
        if not ps["own"]["alive"][p]:
            continue
        Ip = I[p, : mv.n]
        for sgn, colr in ((1, C["support"]), (-1, C["threat"])):
            order = np.argsort(-sgn * Ip)[:top_edges]
            for r in order:
                if sgn * Ip[r] <= 0.15 * amax:
                    continue
                mv.arc(ax, (mv.cx[r], mv.cy[r]), (px[p], py[p]), colr, 0.5 + 2.0 * abs(Ip[r]) / amax, rad=0.3 * sgn)
    for pl in ex["players"]:
        if pl["POS"] < -0.005:
            r = pl["suggest_region"]; p = pl["slot"]
            mv.arc(ax, (px[p], py[p]), (mv.cx[r], mv.cy[r]), C["move"], 1.3, rad=0.0, ls="--", zorder=7)
            if move_labels:
                from mapviz import label_fits
                for dy in (16, 44, -30, 72, -58):      # first free slot below/above the target region
                    t = ax.text(mv.cx[r], mv.cy[r] + dy, f"+{-100 * pl['POS']:.1f} pp", fontsize=7, color="#1F6F66", ha="center",
                                va="top" if dy > 0 else "bottom", zorder=8, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
                    if label_fits(ax, t):
                        break
                    t.remove()


def map_legend(fig, ax_or_loc, show_truth=False, ncol=4, fontsize=7, rollout=False):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from mapviz import C, BELIEF_RAMP
    h = [Line2D([], [], marker="o", ls="", color="#B8C2D3", ms=6, label="region node (size = |win attribution|)"),
         Line2D([], [], marker="o", ls="", color=C["ally"], ms=5, label="own player + view cone"),
         Patch(fc=BELIEF_RAMP[2], alpha=0.7, label="enemy position belief"),
         Line2D([], [], marker="D", ls="", color=C["enemy"], ms=5, label="exposed enemy"),
         Line2D([], [], color=C["support"], lw=1.5, label="support edge (I>0)"),
         Line2D([], [], color=C["threat"], lw=1.5, label="threat edge (I<0)"),
         Line2D([], [], color=C["move"], lw=1.3, ls="--", label="counterfactual move (+WP)")]
    if show_truth:
        h.append(Line2D([], [], marker="X", ls="", mfc="none", mec=C["enemy_dark"], ms=6, label="hidden enemy, revealed after round"))
    if rollout:
        h.append(Line2D([], [], color=C["roll"], lw=1.0, label="rollout occupancy (own)"))
        h.append(Line2D([], [], color=C["enemy"], lw=0.8, ls=":", label="rollout occupancy (enemy)"))
    return h


def fig_review(tool, info, fr, wp, tps, exs, mv, view, tac, tac_names, actual, out_base):
    import matplotlib.pyplot as plt
    from figstyle import style, save
    from mapviz import C
    style()
    n = len(exs)
    fig = plt.figure(figsize=(7.16, 4.75))
    gs = fig.add_gridspec(3, n, height_ratios=[1.0, 1.5, 0.12], hspace=0.85, wspace=0.06)
    ax = fig.add_subplot(gs[0, :])
    sec = tool.sec(fr)
    ax.plot(sec, wp, color=C["ally"], lw=1.3)
    ax.axhline(0.5, color="#9CA3AF", lw=0.6, ls=":")
    kk = tool.kills[tool.kills[:, 0] == info["round_idx"]]
    own0 = 0 if view == 0 else 5
    for k in kk:
        f = int(k[1]); j = np.searchsorted(fr, f)
        if 0 <= j < len(fr):
            ours = own0 <= int(k[2]) < own0 + 5
            ax.scatter([sec[j]], [wp[j]], marker="v" if not ours else "^", s=18, c=C["enemy"] if not ours else C["ally"], zorder=4, edgecolors="white", linewidths=0.4)
    for i, ex in enumerate(exs):
        j = int(np.where(fr == ex["frame"])[0][0])
        ax.scatter([sec[j]], [wp[j]], s=60, facecolors="none", edgecolors=C["move"], linewidths=1.3, zorder=5)
        ax.annotate(f"({chr(98 + i)})", (sec[j], wp[j]), xytext=(4, 8 if wp[j] < 0.75 else -12), textcoords="offset points", fontsize=7, color="#1F6F66")
    ax.set_ylim(0, 1); ax.set_xlim(sec[0], sec[-1]); ax.set_ylabel("Win prob. (own)")
    ax.set_xlabel(f"(a) Seconds since freeze end ({info['map']}, round {info['round_num']}, {info['side']} side, {'won' if info['our_win'] else 'lost'})")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="^", ls="", color=C["ally"], ms=4, label="kill by own team"),
                       Line2D([], [], marker="v", ls="", color=C["enemy"], ms=4, label="kill by enemy team"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=C["move"], ms=6, label="non-kill turning point")],
              loc="upper left", frameon=False, fontsize=7, ncol=3, bbox_to_anchor=(0.0, 1.22))
    for i, ex in enumerate(exs):
        a = fig.add_subplot(gs[1, i])
        ps = player_state(tool, ex["frame"], view)
        draw_tactic_map(tool, mv, ex, ps, view, a, show_truth=True, label_places=LABELS.get(info["map"]), move_labels=False)
        zoom_to_action(mv, ex, ps, a)
        tp = [t for t in tps if t["frame"] == ex["frame"]]
        cue = ", ".join(c.replace("_", " ") for c in tp[0]["cues"][:2]) if tp and tp[0]["cues"] else "no kill nearby"
        dwp = tp[0]["dWP"] if tp else 0.0
        a.set_title(f"({chr(98 + i)}) t = {tool.sec([ex['frame']])[0]:.0f} s, ΔWP {dwp:+.2f}\n{cue}", fontsize=7.5, pad=2)
    lg = fig.add_subplot(gs[2, :]); lg.axis("off")
    lg.legend(handles=map_legend(fig, lg, show_truth=True), loc="center", ncol=4, frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.0)
    save(fig, out_base, check=False)


def zoom_to_action(mv, ex, ps, ax, min_size=330, margin=55):
    """Zoom a map panel to own players, exposed enemies, high-belief regions and suggested moves (same orientation)."""
    px, py = mv.to_px(ps["own"]["x"], ps["own"]["y"]); al = ps["own"]["alive"]
    xs, ys = list(px[al]), list(py[al])
    epx, epy = mv.to_px(ps["en"]["x"], ps["en"]["y"])
    for k in range(5):
        if ps["en"]["alive"][k] and ex["e_vis"][k]:
            xs.append(epx[k]); ys.append(epy[k])
    mass = ex["belief"].sum(0)[: mv.n]
    for r in np.where(mass >= 0.35 * mass.max())[0]:
        xs.append(mv.cx[r]); ys.append(mv.cy[r])
    for pl in ex["players"]:
        if pl["POS"] < -0.005:
            xs.append(mv.cx[pl["suggest_region"]]); ys.append(mv.cy[pl["suggest_region"]])
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    cx, cy, w = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, min_size)
    ax.set_xlim(cx - w / 2, cx + w / 2); ax.set_ylim(cy + w / 2, cy - w / 2)
    for t in list(ax.texts):   # keep only place labels inside the zoomed view
        x, y = t.get_position()
        if not (cx - w / 2 + 20 < x < cx + w / 2 - 20 and cy - w / 2 + 10 < y < cy + w / 2 - 10):
            t.remove()


LABELS = {"de_inferno": ["BombsiteA", "BombsiteB", "Banana", "Middle", "TSpawn", "Apartments", "Arch", "Ruins", "Library", "Pit"],
          "de_mirage": ["BombsiteA", "BombsiteB", "Middle", "TSpawn", "CTSpawn", "Apartments", "Connector", "PalaceInterior", "Jungle", "Shop", "Catwalk"],
          "de_dust2": ["BombsiteA", "BombsiteB", "LongDoors", "Middle", "TSpawn", "CTSpawn", "UpperTunnel", "LongA", "ShortStairs", "OutsideLong"],
          "de_nuke": ["BombsiteA", "BombsiteB", "Outside", "TSpawn", "CTSpawn", "Ramp"],
          "de_overpass": ["BombsiteA", "BombsiteB", "Connector", "TSpawn", "CTSpawn", "Fountain"],
          "de_ancient": ["BombsiteA", "BombsiteB", "Middle", "TSpawn", "CTSpawn"], "de_vertigo": ["BombsiteA", "BombsiteB", "Middle", "TSpawn", "CTSpawn"]}


def fig_tactic(tool, info, ex, mv, view, tac, tac_names, actual, out_base, t_label, show_truth, curve=None):
    """Attachment-form tactical schematic + attribution bars + rollout density + tactic WP distribution."""
    import matplotlib.pyplot as plt
    from figstyle import style, save
    from mapviz import C
    style()
    if curve is not None:   # real-time mode: win-probability curve up to the query time on top
        fig = plt.figure(figsize=(7.16, 6.6))
        gs0 = fig.add_gridspec(2, 1, height_ratios=[0.2, 1.0], hspace=0.45)
        ca = fig.add_subplot(gs0[0]); sec_, wp_ = curve
        ca.plot(sec_, wp_, color=C["ally"], lw=1.2); ca.axhline(0.5, color="#9CA3AF", lw=0.6, ls=":")
        ca.set_xlim(0, max(sec_[-1], 1)); ca.set_ylim(0, 1); ca.set_ylabel("WP", fontsize=7.5)
        ca.set_xlabel("Seconds since freeze end (information up to the query time only)", fontsize=7.5)
        gs = gs0[1].subgridspec(2, 3, width_ratios=[1.35, 1.0, 1.0], height_ratios=[1.0, 0.78], hspace=0.32, wspace=0.28)
    else:
        fig = plt.figure(figsize=(7.16, 5.6))
        gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 1.0], height_ratios=[1.0, 0.78], hspace=0.32, wspace=0.28)
    a = fig.add_subplot(gs[0, 0:2])
    ps = player_state(tool, ex["frame"], view)
    draw_tactic_map(tool, mv, ex, ps, view, a, show_truth=show_truth, label_places=LABELS.get(info["map"]))
    a.set_title(f"(a) {info['map']} round {info['round_num']}, {info['side']} view, {t_label}: WP {ex['WP']:.2f}", fontsize=8, pad=2)
    # (b) diverging region attribution (attachment figure_2 grammar)
    b = fig.add_subplot(gs[0, 2])
    I = ex["I"][5, : mv.n]; order = np.argsort(-np.abs(I))[:8][::-1]
    cols = [C["ally"] if I[r] > 0 else C["enemy"] for r in order]
    b.barh(np.arange(len(order)), I[order], color=cols, alpha=0.85, height=0.62, edgecolor="none")
    b.axvline(0, color=C["ink"], lw=1.0)
    b.set_yticks(np.arange(len(order))); b.set_yticklabels([mv.region_name[r] for r in order], fontsize=7)
    b.xaxis.tick_top(); b.xaxis.set_label_position("top"); b.tick_params(axis="x", labelsize=7)
    b.set_xlabel("(b) Region attribution to win logit", fontsize=7.5)
    b.grid(axis="y", visible=False)
    lim = np.abs(I[order]).max() * 1.25; b.set_xlim(-lim, lim)
    # (c) rollout occupancy for the recommended tactic
    c = fig.add_subplot(gs[1, 0])
    k_rec = int(np.argmax(tac["wp"]))
    mv.base(c, labels=False, node_size=np.full(mv.n, 8.0), edges=False)
    mv.belief(c, tac["occ_own"][k_rec, : mv.n] * 5, colors=[C["roll"]], lines=True, rel_levels=(0.1, 0.35, 0.7), sigma=7)
    mv.belief(c, tac["occ_en"][k_rec, : mv.n] * 5, colors=[C["enemy"]], lines=True, rel_levels=(0.15, 0.5), sigma=7, ls="dotted")
    c.set_title(f"(c) Rollout occupancy, {tac_names[k_rec]}", fontsize=7.5, pad=2)
    # (d) candidate tactic WP distribution
    d = fig.add_subplot(gs[1, 1:])
    K = tac["K"]; pc = tac["per_cfg"]
    bp = d.boxplot([pc[:, k] for k in range(K)], positions=np.arange(K), widths=0.5, patch_artist=True, showfliers=False,
                   medianprops=dict(color=C["ink"], lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for k, box in enumerate(bp["boxes"]):
        box.set_facecolor("#9DB4E0" if k != k_rec else C["ally"]); box.set_alpha(0.7); box.set_edgecolor(C["ink3"]); box.set_linewidth(0.6)
    d.scatter(np.arange(K), tac["wp"], marker="o", s=14, c=C["ink"], zorder=5, label="mean WP")
    d.scatter(np.arange(K), tac["cvar10"], marker="_", s=60, c=C["enemy"], zorder=5, label="CVaR$_{10\\%}$")
    if actual is not None:
        d.scatter([actual], [0.97], marker="v", s=24, c="#C9A227", zorder=6, label="executed", transform=d.get_xaxis_transform(), clip_on=False)
    d.set_xticks(np.arange(K)); d.set_xticklabels([n.split(":")[0] for n in tac_names], fontsize=7)
    d.set_ylabel("Win prob. per belief config.", fontsize=7.5)
    d.set_xlabel(f"(d) Candidate tactics, {tac['horizon']:.0f}-s Monte-Carlo rollouts (16 configs x 16)", fontsize=7.5)
    d.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7, handletextpad=0.3)
    fig.legend(handles=map_legend(fig, None, show_truth=show_truth, rollout=True), loc="lower center", ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.07), handlelength=1.5, columnspacing=0.9)
    save(fig, out_base, check=False)


# ------------------------------------------------------------------ commands
def cmd_find(a):
    tool = Tool(threads=a.threads)
    mi = MAPS.index(a.map); view = 0 if a.side == "T" else 1
    z = np.load(os.path.join(EXP, "results", "eval", "turning", "events.npz"))["events"]
    ev = z[(z[:, 1] == view) & (z[:, 3] == 0)]
    rr = tool.rounds
    ok = (rr[ev[:, 5].astype(int), RC["map_idx"]] == mi) & (rr[ev[:, 5].astype(int), RC["split"]] == 2)
    ev = ev[ok]
    best = {}
    for e in ev:
        r = int(e[5]); best[r] = max(best.get(r, 0), abs(e[2]))
    tac_rounds = set()
    p = os.path.join(EXP, "results", "sim", f"tactics_{a.side}", "rounds.jsonl")
    if os.path.exists(p):
        tac_rounds = {json.loads(l)["round"] for l in open(p)}
    for r in sorted(best, key=lambda r: -best[r])[: a.n]:
        print(json.dumps({**round_info(tool, r, view), "max_nonkill_abs_dWP": round(best[r], 3), "in_tactic_eval": r in tac_rounds}))


def cmd_review(a, realtime=False):
    t0 = time.time()
    tool = Tool(run=a.run, threads=a.threads)
    view = 0 if a.side == "T" else 1
    ri = a.round_idx
    info = round_info(tool, ri, view)
    from mapviz import MapView
    mv = MapView(info["map"], tool.cfg["paths"]["maps"])
    names = mv.region_name + [f"pad{k}" for k in range(R_MAX - mv.n)]
    fr = tool.round_frames(ri)
    if realtime:
        fr = fr[tool.sec(fr) <= a.t]
    wp = tool.wp(fr, view)
    tps = tool.turning_points(fr, wp, view)
    if realtime:
        focus = [int(fr[-1])]
    else:
        nk = sorted([t for t in tps if not t["kill"]], key=lambda t: -abs(t["dWP"]))
        focus = []
        for t in nk:   # largest non-kill turning points, at least 4 s apart
            if all(abs(t["sec"] - tool.sec([f])[0]) >= 4 for f in focus):
                focus.append(t["frame"])
            if len(focus) == a.n_focus:
                break
        focus = sorted(focus)
    t1 = time.time()
    exs = [tool.explain(f, view, names) for f in focus]
    t_explain = time.time() - t1
    tnames = tool.tactic_names(info["map"], view, list(mv.region_place) + ["pad"] * (R_MAX - mv.n))
    actual = None if realtime else int(tool.actual_tactic(info["map"], ri)[view])
    t2 = time.time()
    if realtime:
        f_tac, ex_tac = focus[-1], exs[-1]
    else:   # pre-execute decision point of the round (default 15 s after freeze end)
        sec_all = tool.sec(fr); f_tac = int(fr[int(np.argmin(np.abs(sec_all - a.t_decision)))])
        ex_tac = tool.explain(f_tac, view, names)
    tac = tool.tactics(f_tac, view, horizon=a.horizon, seed=a.seed)
    t_sim = time.time() - t2
    out = {"info": info, "mode": "realtime" if realtime else "review", "run": tool.run, "information_boundary":
           "own-team state, exposed enemies (spotted / damage exchange), public information and sound cues up to the query frame",
           "realtime_t": a.t if realtime else None,
           "curve": {"sec": tool.sec(fr).round(2).tolist(), "wp": np.round(wp, 4).tolist()},
           "turning_points": [{k: v for k, v in t.items() if k != "k"} for t in tps],
           "explanations": [serial_ex(ex, names) for ex in exs],
           "decision_point": None if realtime else serial_ex(ex_tac, names),
           "tactics": {"frame": int(f_tac), "sec": float(tool.sec([f_tac])[0]), "names": tnames, "wp": tac["wp"].tolist(), "cvar10": tac["cvar10"].tolist(),
                       "horizon_s": tac["horizon"], "recommended": int(np.argmax(tac["wp"])), "executed": actual,
                       "note": ("tactic clusters are round plans fitted on the first 40 s (T) / 5-25 s (CT); evaluations after 40 s are indicative only"
                                if tool.sec([f_tac])[0] > 40 else "")},
           "advice": advice_text(exs[-1] if realtime else ex_tac, names, tac, tnames, actual),
           "timing_s": {"explain_per_frame": t_explain / max(len(exs), 1), "simulate": t_sim, "total": None}}
    os.makedirs(a.out_dir, exist_ok=True)
    if not a.no_plot:
        if realtime:
            fig_tactic(tool, info, exs[-1], mv, view, tac, tnames, None, os.path.join(a.out_dir, "realtime_panel"), f"t = {a.t:.0f} s (real time)",
                       show_truth=False, curve=(tool.sec(fr), wp))
        else:
            fig_review(tool, info, fr, wp, tps, exs, mv, view, tac, tnames, actual, os.path.join(a.out_dir, "review_panel"))
            fig_tactic(tool, info, ex_tac, mv, view, tac, tnames, actual, os.path.join(a.out_dir, "tactic_map"),
                       f"t = {tool.sec([f_tac])[0]:.0f} s", show_truth=True)
    out["timing_s"]["total"] = time.time() - t0
    write_json(os.path.join(a.out_dir, "advice.json"), out)
    print("\n".join(out["advice"]))
    print(f"wrote {a.out_dir} ({out['timing_s']['total']:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("find"); f.add_argument("--map", required=True); f.add_argument("--side", default="T", choices=["T", "CT"]); f.add_argument("--n", type=int, default=10)
    for name in ("review", "realtime"):
        p = sp.add_parser(name)
        p.add_argument("--round_idx", type=int, required=True); p.add_argument("--side", default="T", choices=["T", "CT"])
        p.add_argument("--run", default="student_gatv2_s0"); p.add_argument("--out_dir", required=True)
        p.add_argument("--n_focus", type=int, default=3); p.add_argument("--horizon", type=float, default=None)
        p.add_argument("--seed", type=int, default=0); p.add_argument("--no_plot", action="store_true")
        p.add_argument("--t_decision", type=float, default=15.0, help="review mode: time of the tactic-decision panel (s after freeze end)")
        if name == "realtime":
            p.add_argument("--t", type=float, required=True)
    for p in sp.choices.values():
        p.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "find":
        cmd_find(a)
    else:
        cmd_review(a, realtime=a.cmd == "realtime")


if __name__ == "__main__":
    main()
