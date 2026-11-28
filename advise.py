"""Real-time advice / post-match review entry point (uses ONLY own-team-visible information).

  # post-match review of one round from our team's perspective
  python advise.py --demo <demoId> --round 12 --side CT --run student_kd_hgt_s0 --out review.json
  # real-time advice at t = 35 s of that round (information up to 35 s only)
  python advise.py --demo <demoId> --round 12 --side CT --t 35 --run student_kd_hgt_s0 --sim
Output JSON: win-probability curve (2 Hz), turning points (kill / non-kill, with cue tags), enemy belief top-3 regions
and region heat (sum of beliefs), region attribution I(r->p) and POS suggestions at turning points / at t, and
(--sim) candidate-tactic evaluation (mean WP, CVaR10%) from the multi-agent Monte-Carlo simulator.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, write_json  # noqa: E402
from features import Store  # noqa: E402
from eval_tools import load_run, integrated_gradients, forward_with, candidate_moves  # noqa: E402
from train_wp import make_frames  # noqa: E402
from build_dataset import FCI, RC, MAPS  # noqa: E402
from parse_esta import ROUND_COLS, PC  # noqa: E402
from geometry import R_MAX, load_map  # noqa: E402


def find_round(cfg, demo, round_num, round_idx):
    rounds = np.load(os.path.join(cfg["paths"]["processed"], "rounds.npy"))
    if round_idx is not None:
        return int(round_idx), rounds
    demos = pd.read_csv(os.path.join(cfg["paths"]["processed"], "demos.csv"))
    di = int(demos.index[demos["demoId"] == demo][0])
    ri = np.where((rounds[:, RC["demo_idx"]] == di) & (rounds[:, 0] == round_num))[0]
    return int(ri[0]), rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--demo", default=None); ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--round_idx", type=int, default=None, help="global round index (alternative to --demo/--round)")
    ap.add_argument("--side", default="T", choices=["T", "CT"])
    ap.add_argument("--t", type=float, default=None, help="real-time mode: seconds since freeze end")
    ap.add_argument("--run", default="student_kd_hgt_s0")
    ap.add_argument("--teacher_run", default="teacher_hgt_s0")
    ap.add_argument("--sim", action="store_true"); ap.add_argument("--n_roll", type=int, default=256)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config); dev = a.device
    ri, rounds = find_round(cfg, a.demo, a.round, a.round_idx)
    view = 0 if a.side == "T" else 1
    t_start = time.time()
    store = Store(cfg["paths"]["processed"], device=dev, belief_variant=cfg["belief"]["kernel"])
    model, mcfg, _ = load_run(cfg, a.run, dev)
    s, n = int(rounds[ri, ROUND_COLS.index("frame_start")]), int(rounds[ri, ROUND_COLS.index("n_frames")])
    mi = int(rounds[ri, RC["map_idx"]]); mname = MAPS[mi]
    geom = load_map(mname, cfg["paths"]["maps"])
    names = list(geom["region_name"])
    frames = torch.arange(s, s + n, device=dev)
    sec = store.frames[frames, FCI["seconds"]].cpu().numpy()
    if a.t is not None:
        frames = frames[torch.as_tensor(sec <= a.t, device=dev)]
    idx = torch.stack([frames, torch.full_like(frames, view)], 1)
    with torch.no_grad():
        logit = torch.cat([forward_with(model, store, idx[c:c + 256], "student", mcfg, cfg["data"])["logit"] for c in range(0, len(idx), 256)])
    T_ = float(json.load(open(os.path.join(cfg["paths"]["results"], "wp", a.run, "metrics.json")))["temperature"])
    wp = torch.sigmoid(logit / T_).cpu().numpy()
    fr_np = frames.cpu().numpy(); sec = store.frames[frames, FCI["seconds"]].cpu().numpy()
    kills = np.load(os.path.join(cfg["paths"]["processed"], "kills.npy")); kk = kills[kills[:, 0] == ri]
    kf = set(kk[:, 1].astype(np.int64).tolist())
    # belief (per enemy) from the cached filter summary + region heat
    be = store.benemy[frames, view].cpu().numpy(); mass = store.bmass[frames, view].float().cpu().numpy() / 51.0
    # turning points
    tps = []
    for k in range(2, len(fr_np)):
        d = wp[k] - wp[k - 2]
        if abs(d) < 0.03:
            continue
        near = any((fr_np[k] + o) in kf for o in range(-3, 2))
        g0 = store.frame_graph(frames[k - 2:k - 1], idx[k - 2:k - 1, 1]); g1 = store.frame_graph(frames[k:k + 1], idx[k:k + 1, 1])
        cues = []
        if int(g1["e_vis"].sum()) > int(g0["e_vis"].sum()): cues.append("enemy_revealed")
        if int(g1["e_vis"].sum()) < int(g0["e_vis"].sum()): cues.append("enemy_lost")
        if float(g1["xr"][0, :, 15].sum()) > float(g0["xr"][0, :, 15].sum()): cues.append("smoke_landed")
        if float(g1["xr"][0, :, 16].sum()) > float(g0["xr"][0, :, 16].sum()): cues.append("fire_landed")
        if bool(g1["xg"][0, 2] > g0["xg"][0, 2]): cues.append("bomb_planted")
        if not torch.equal(g1["o_reg"], g0["o_reg"]): cues.append("own_rotation")
        tps.append({"frame": int(fr_np[k]), "sec": float(sec[k]), "dWP": float(d), "kill": bool(near), "cues": cues})
    # explain the largest non-kill turning points and the current frame (real time)
    focus = sorted([t for t in tps if not t["kill"]], key=lambda t: -abs(t["dWP"]))[:3]
    focus_frames = [t["frame"] for t in focus] + ([int(fr_np[-1])] if a.t is not None else [])
    explain = []
    for f in focus_frames:
        b = torch.tensor([[f, view]], device=dev)
        I = integrated_gradients(model, store, b, mcfg, cfg["data"])[0].cpu().numpy()   # [6,R]
        g = store.frame_graph(b[:, 0], b[:, 1])
        with torch.no_grad():
            v0 = float(torch.sigmoid(forward_with(model, store, b, "student", mcfg, cfg["data"])["logit"] / T_))
        players = []
        for p in range(5):
            if not bool(g["o_alive"][0, p]):
                continue
            cand = candidate_moves(store, g, store.map_idx[b[:, 0]], p)[0]
            best = (v0, int(g["o_reg"][0, p]))
            for r in torch.where(cand)[0].tolist():
                def edit(gg, MM, FF, p=p, r=r):
                    gg = dict(gg); xo = gg["xo"].clone(); oreg = gg["o_reg"].clone(); xr = gg["xr"].clone()
                    c = store.cen[gg["map_idx"], r]
                    xo[:, p, 0] = c[:, 0] / 2000; xo[:, p, 1] = c[:, 1] / 2000; xo[:, p, 2] = c[:, 2] / 300
                    xr[0, oreg[0, p].clamp(min=0), 12] -= 0.2; xr[0, r, 12] += 0.2; oreg[:, p] = r
                    gg["xo"], gg["o_reg"], gg["xr"] = xo, oreg, xr
                    M2, F2, _ = store.relations(gg, use_regions=mcfg["use_regions"]); return gg, M2, F2
                with torch.no_grad():
                    v1 = float(torch.sigmoid(forward_with(model, store, b, "student", mcfg, cfg["data"], edit)["logit"] / T_))
                if v1 > best[0]: best = (v1, r)
            order = np.argsort(-np.abs(I[p]))[:3]
            players.append({"slot": p, "region": names[int(g["o_reg"][0, p])], "POS": v0 - best[0],
                            "suggest_region": names[best[1]], "suggest_WP": best[0],
                            "top_regions": [{"region": names[int(r)], "I": float(I[p, r])} for r in order]})
        order = np.argsort(-np.abs(I[5]))[:5]
        k = int(np.where(fr_np == f)[0][0])
        explain.append({"frame": int(f), "sec": float(store.frames[f, FCI["seconds"]]), "WP": v0,
                        "win_attribution": [{"region": names[int(r)], "I": float(I[5, r])} for r in order],
                        "enemy_belief": [{"slot": j, "argmax": names[int(be[k, j, 2])], "last_seen": names[int(be[k, j, 0])],
                                          "dt_since_seen": float(be[k, j, 1]) / 4} for j in range(5)],
                        "region_heat_top5": [{"region": names[int(r)], "mass": float(mass[k, r])} for r in np.argsort(-mass[k])[:5]],
                        "players": players})
    out = {"round_idx": ri, "map": mname, "side": a.side, "run": a.run, "realtime_t": a.t,
           "round_num": int(rounds[ri, 0]), "our_win": int(rounds[ri, 1] if view == 0 else 1 - rounds[ri, 1]),
           "curve": {"sec": sec.tolist(), "wp": wp.tolist(), "frame": fr_np.tolist()},
           "turning_points": tps, "explanations": explain, "region_names": names}
    if a.sim:
        from simulate import Ctx
        from simulator import Simulator
        from sim_fit import K_T, K_CT
        ctx = Ctx(cfg, dev); sim = Simulator(os.path.join(cfg["paths"]["checkpoints"], "sim"), cfg["paths"]["maps"], device=dev)
        f0 = np.array([int(fr_np[-1]) if a.t is not None else s])
        bel, lr, ldt = ctx.beliefs_at(f0, view)
        K = K_T if view == 0 else K_CT
        hp_ = os.path.join(cfg["paths"]["results"], "tactic_horizon.txt")   # horizon selected by the C4 chain
        H = float(open(hp_).read().strip()) if os.path.exists(hp_) else 20.0
        tac = []
        for c in range(K):
            st = sim.init_states(ctx.P, ctx.F, ctx.rounds, f0, view, a.n_roll, enemy_belief=bel, buy_prob=ctx.buy)
            key = "tac_t" if view == 0 else "tac_ct"; st[key] = torch.full_like(st[key], c)
            pT, st_end = sim.rollout(st, horizon=H, seed=c)
            if os.environ.get("ADVISE_DEBUG"): print("tactic", c, float(pT.mean()), float(st_end["done"].float().mean()), st_end["alive"].float().mean(0).tolist())
            p = (pT if view == 0 else 1 - pT).reshape(16, -1).mean(1).cpu().numpy()
            tac.append({"tactic": c, "WP": float(p.mean()), "CVaR10": float(np.sort(p)[:2].mean())})
        out["tactics"] = tac; out["tactic_horizon_s"] = H
    out["query_seconds"] = time.time() - t_start
    path = a.out or os.path.join(cfg["paths"]["results"], "tool", f"advice_r{ri}_{a.side}{'_t%d' % a.t if a.t is not None else ''}.json")
    write_json(path, out)
    print(f"wrote {path}: {len(tps)} turning points ({sum(not t['kill'] for t in tps)} non-kill), {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
