"""MAMC experiments: calibration on test states (C4), simulator ablations, distribution fidelity, tactic evaluation.

  python simulate.py calibrate --variant main          (belief init, learned duel/move, H = 20 s)
  python simulate.py calibrate --variant duel_const | move_uncond | init_true | init_uniform | h10 | no_bootstrap
  python simulate.py fidelity                          (full rollouts from freeze-end states vs real test rounds)
  python simulate.py tactics --side T|CT               (candidate T executes / CT setups at freeze end: WP, CVaR10%)
Every chunk of states is appended to results/sim/<variant>/states.jsonl (resumable); summaries to rows.jsonl.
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
from common import load_config, append_row, read_rows, unit_done, write_json, wp_metrics, cluster_bootstrap_delta  # noqa: E402
from geometry import R_MAX  # noqa: E402
from build_dataset import MAPS, RC, FCI  # noqa: E402
from parse_esta import ROUND_COLS, PC  # noqa: E402
from belief import round_tensors, run_filter, hmm_kernel, map_stats_tensors  # noqa: E402
from simulator import Simulator  # noqa: E402
from sim_fit import assign_tactics, K_T, K_CT  # noqa: E402

VARIANTS = {"main": dict(init="belief", H=20.0, duel="learned", move="full"),
            "duel_const": dict(init="belief", H=20.0, duel="const", move="full"),
            "move_uncond": dict(init="belief", H=20.0, duel="learned", move="uncond"),
            "init_true": dict(init="true", H=20.0, duel="learned", move="full"),
            "init_uniform": dict(init="uniform", H=20.0, duel="learned", move="full"),
            "h10": dict(init="belief", H=10.0, duel="learned", move="full"),
            "h5": dict(init="belief", H=5.0, duel="learned", move="full"),
            "no_bootstrap": dict(init="belief", H=None, duel="learned", move="full"),
            "value_only": dict(init="belief", H=0.0, duel="learned", move="full"),
            "move_gnn": dict(init="belief", H=20.0, duel="learned", move="neural"),
            "move_gnn_h10": dict(init="belief", H=10.0, duel="learned", move="neural")}


class Ctx:
    def __init__(self, cfg, dev):
        D = cfg["paths"]["processed"]
        self.P = np.load(os.path.join(D, "players.npy"), mmap_mode="r"); self.F = np.load(os.path.join(D, "frames.npy"), mmap_mode="r")
        self.rounds = np.load(os.path.join(D, "rounds.npy")); self.smoke = np.load(os.path.join(D, "smoke_mask.npy"), mmap_mode="r")
        self.buy = np.load(os.path.join(D, "buy_prob.npy"))
        self.cfg, self.dev = cfg, dev
        self.ms, self.K = {}, {}

    def mstats(self, mi):
        if mi not in self.ms:
            p = os.path.join(self.cfg["paths"]["maps"], f"{MAPS[mi]}_stats.npz")
            self.ms[mi] = map_stats_tensors(p, self.dev); self.K[mi] = torch.as_tensor(hmm_kernel(np.load(p)), device=self.dev)
        return self.ms[mi], self.K[mi]

    def beliefs_at(self, fidx, view):
        """Per-enemy belief [n,5,R], last-seen region and dt at the given frames (one view, same map)."""
        r = np.asarray(self.F[fidx, FCI["round_idx"]]).astype(np.int64)
        mi = int(self.rounds[r[0], RC["map_idx"]]); ms, K = self.mstats(mi)
        rt = round_tensors(self.P, self.F, self.smoke, self.rounds, r, view, self.dev)
        cap = torch.as_tensor(fidx - self.rounds[r, ROUND_COLS.index("frame_start")], device=self.dev)
        with torch.no_grad():
            rec = run_filter(rt, view, ms, K_hmm=K, capture=cap)
        ar = torch.arange(len(fidx), device=self.dev)
        return rec["b_cap"], rec["last_reg"][ar, cap].cpu().numpy(), rec["dt"][ar, cap].cpu().numpy()


def select_states(ctx, n, seed=0, split=2):
    rng = np.random.default_rng(seed)
    fr = np.where(ctx.rounds[np.asarray(ctx.F[:, FCI["round_idx"]]).astype(np.int64), RC["split"]] == split)[0]
    pick = np.sort(rng.choice(fr, size=min(n, len(fr)), replace=False))
    view = rng.integers(0, 2, len(pick))
    return pick, view


def run_calibrate(a, cfg, ctx, sim, rows):
    v = VARIANTS[a.variant]
    out_dir = os.path.join(cfg["paths"]["results"], "sim", a.variant); os.makedirs(out_dir, exist_ok=True)
    mpath = os.path.join(out_dir, "metrics.json")
    if os.path.exists(mpath) and json.load(open(mpath)).get("n_states", 0) >= a.n_states:
        print(f"{a.variant}: already done"); return
    spath = os.path.join(out_dir, "states.jsonl")
    done = {r["frame"] for r in read_rows(spath)}
    frames, views = select_states(ctx, a.n_states, seed=0)
    mi_of = ctx.rounds[np.asarray(ctx.F[frames, FCI["round_idx"]]).astype(np.int64), RC["map_idx"]]
    t0 = time.time(); n_done = 0
    for mi in np.unique(mi_of):
        for view in (0, 1):
            sel = np.where((mi_of == mi) & (views == view))[0]
            sel = np.array([k for k in sel if int(frames[k]) not in done])
            for c0 in range(0, len(sel), a.chunk):
                ks = sel[c0:c0 + a.chunk]; fi = frames[ks]
                b, lr, ldt = ctx.beliefs_at(fi, view)
                st = sim.init_states(ctx.P, ctx.F, ctx.rounds, fi, view, a.n_roll, enemy_belief=b, mode=v["init"],
                                     buy_prob=ctx.buy, last_reg=lr, last_dt=ldt)
                tq = time.time()
                if v["H"] == 0.0:
                    pT = sim.value(st)
                else:
                    pT, st = sim.rollout(st, horizon=v["H"], seed=int(fi[0]))
                dt_q = (time.time() - tq) / len(fi)
                pT = pT.reshape(len(fi), a.n_roll).mean(1).cpu().numpy()
                kills = st.get("kills", torch.zeros(1)).reshape(len(fi), -1).float().mean(1).cpu().numpy() if "kills" in st else np.zeros(len(fi))
                tw = ctx.rounds[np.asarray(ctx.F[fi, FCI["round_idx"]]).astype(np.int64), 1]
                with open(spath, "a") as fh:
                    for k in range(len(fi)):
                        p_our = pT[k] if view == 0 else 1 - pT[k]
                        y = tw[k] if view == 0 else 1 - tw[k]
                        fh.write(json.dumps({"frame": int(fi[k]), "view": view, "map": MAPS[mi], "p_sim": float(p_our), "y": int(y),
                                             "sec": float(ctx.F[fi[k], FCI["seconds"]]), "sim_kills": float(kills[k]),
                                             "query_seconds": dt_q, "n_roll": a.n_roll}) + "\n")
                    fh.flush(); os.fsync(fh.fileno())
                n_done += len(fi)
                print(f"[{a.variant}] {MAPS[mi]} view{view} {n_done} states {time.time()-t0:.0f}s ({dt_q:.2f}s/state)", flush=True)
    st_rows = read_rows(spath)
    p = np.array([r["p_sim"] for r in st_rows]); y = np.array([r["y"] for r in st_rows])
    m = wp_metrics(p, y)
    m["query_seconds_median"] = float(np.median([r["query_seconds"] for r in st_rows]))
    # C4: compare with the simple logistic model on the same frames (if its predictions exist)
    lr_p = os.path.join(cfg["paths"]["results"], "wp", "tab_logreg_student_s0", "preds_test.npz")
    if os.path.exists(lr_p):
        z = np.load(lr_p); key = {(int(f), int(v_)): float(l) for f, v_, l in zip(z["frame"], z["view"], z["logit"])}
        ok = np.array([(r["frame"], r["view"]) in key for r in st_rows])
        if ok.sum() >= 100:
            pl = np.array([1 / (1 + np.exp(-key[(r["frame"], r["view"])])) for r, o in zip(st_rows, ok) if o])
            ps, ys = p[ok], y[ok]
            fr_ok = np.array([r["frame"] for r in st_rows])[ok]
            groups = ctx.rounds[np.asarray(ctx.F[np.sort(fr_ok), FCI["round_idx"]]).astype(np.int64)[np.argsort(np.argsort(fr_ok))], RC["demo_idx"]]
            d, lo, hi = cluster_bootstrap_delta((ps - ys) ** 2, (pl - ys) ** 2, groups)
            m["C4"] = {"brier_sim": float(np.mean((ps - ys) ** 2)), "brier_logreg": float(np.mean((pl - ys) ** 2)), "delta": d,
                       "ci95": [lo, hi], "pass": hi < 0, "n_matched": int(ok.sum())}
    write_json(os.path.join(out_dir, "metrics.json"), {"variant": a.variant, "config": v, "metrics": m, "n_states": len(st_rows)})
    append_row(rows, {"experiment": "sim_calibrate", "variant": a.variant, "config": v, "metrics": m, "n_states": len(st_rows), "n_roll": a.n_roll})
    print(a.variant, m)


def run_fidelity(a, cfg, ctx, sim, rows):
    """Full rollouts from the first frame of test rounds; compare round-level distributions with reality."""
    if os.path.exists(os.path.join(cfg["paths"]["results"], "sim", "fidelity", "metrics.json")):
        print("fidelity already done"); return
    rng = np.random.default_rng(1)
    te = np.where(ctx.rounds[:, RC["split"]] == 2)[0]
    pick = np.sort(rng.choice(te, size=min(a.n_rounds, len(te)), replace=False))
    out = os.path.join(cfg["paths"]["results"], "sim", "fidelity"); os.makedirs(out, exist_ok=True)
    sim_dur, sim_k, sim_pl, sim_site, real = [], [], [], [], []
    kills = np.load(os.path.join(cfg["paths"]["processed"], "kills.npy"))
    for mi in np.unique(ctx.rounds[pick, RC["map_idx"]]):
        rr = pick[ctx.rounds[pick, RC["map_idx"]] == mi]
        for c0 in range(0, len(rr), a.chunk):
            r = rr[c0:c0 + a.chunk]; fi = ctx.rounds[r, ROUND_COLS.index("frame_start")]
            b, lr, ldt = ctx.beliefs_at(fi, 0)
            st = sim.init_states(ctx.P, ctx.F, ctx.rounds, fi, 0, a.n_roll, enemy_belief=b, mode="true", buy_prob=ctx.buy)
            t0v = st["t"].clone()
            pT, st = sim.rollout(st, horizon=None, seed=int(r[0]))
            n = len(r)
            sim_dur.append((st["t"] - t0v).reshape(n, -1).cpu().numpy()); sim_k.append(st["kills"].reshape(n, -1).cpu().numpy())
            sim_pl.append(st["planted"].reshape(n, -1).float().cpu().numpy()); sim_site.append(st["site"].reshape(n, -1).cpu().numpy())
            for k, ri in enumerate(r):
                s, nn_ = ctx.rounds[ri, ROUND_COLS.index("frame_start")], ctx.rounds[ri, ROUND_COLS.index("n_frames")]
                ff = np.asarray(ctx.F[s:s + nn_])
                kk = kills[kills[:, 0] == ri]
                real.append({"dur": float(ff[-1, FCI["seconds"]] - ff[0, FCI["seconds"]]), "kills": int(len(kk)),
                             "planted": int(ctx.rounds[ri, ROUND_COLS.index("plant_frame")] >= 0), "site": int(ff[:, FCI["bombsite"]].max()),
                             "t_win": int(ctx.rounds[ri, 1]), "p_sim_T": float(pT.reshape(n, -1)[k].mean())})
            print(f"fidelity {MAPS[mi]} {c0 + len(r)}/{len(rr)}", flush=True)
    from scipy.stats import ks_2samp, wasserstein_distance
    sd = np.concatenate(sim_dur).ravel(); sk = np.concatenate(sim_k).ravel(); sp = np.concatenate(sim_pl).ravel(); ss = np.concatenate(sim_site).ravel()
    rd = np.array([x["dur"] for x in real]); rk = np.array([x["kills"] for x in real]); rp = np.array([x["planted"] for x in real]); rs = np.array([x["site"] for x in real])
    res = {"duration": {"sim_mean": float(sd.mean()), "real_mean": float(rd.mean()), "ks": float(ks_2samp(sd, rd).statistic), "w1": float(wasserstein_distance(sd, rd))},
           "kills": {"sim_mean": float(sk.mean()), "real_mean": float(rk.mean()), "w1": float(wasserstein_distance(sk, rk))},
           "plant_rate": {"sim": float(sp.mean()), "real": float(rp.mean())},
           "siteA_share_of_plants": {"sim": float((ss[sp > 0] == 1).mean()) if (sp > 0).any() else None, "real": float((rs[rp > 0] == 1).mean()) if (rp > 0).any() else None},
           "round_start_wp": wp_metrics(np.array([x["p_sim_T"] for x in real]), np.array([x["t_win"] for x in real])),
           "n_rounds": len(real), "n_roll": a.n_roll}
    np.savez(os.path.join(out, "fidelity_samples.npz"), sim_dur=sd, sim_kills=sk, sim_planted=sp, real_dur=rd, real_kills=rk, real_planted=rp)
    write_json(os.path.join(out, "metrics.json"), res)
    append_row(rows, {"experiment": "sim_fidelity", "metrics": res})
    print(res)


def run_tactics(a, cfg, ctx, sim, rows):
    """At freeze end of test rounds: evaluate every candidate tactic (T executes or CT setups)."""
    side = 0 if a.side == "T" else 1
    out = os.path.join(cfg["paths"]["results"], "sim", f"tactics_{a.side}"); os.makedirs(out, exist_ok=True)
    spath = os.path.join(out, "rounds.jsonl"); done = {r["round"] for r in read_rows(spath)}
    rng = np.random.default_rng(2)
    te = np.where(ctx.rounds[:, RC["split"]] == 2)[0]
    pick = np.sort(rng.choice(te, size=min(a.n_rounds, len(te)), replace=False))
    sim_dir = os.path.join(cfg["paths"]["checkpoints"], "sim")
    K = K_T if side == 0 else K_CT
    t0 = time.time(); n = 0
    for mi in np.unique(ctx.rounds[pick, RC["map_idx"]]):
        rr = np.array([r for r in pick[ctx.rounds[pick, RC["map_idx"]] == mi] if int(r) not in done])
        if not len(rr):
            continue
        labels = assign_tactics(MAPS[mi], ctx.P, ctx.F, ctx.rounds, rr, sim_dir)
        for ri, lab in zip(rr, labels):
            f0 = np.array([ctx.rounds[ri, ROUND_COLS.index("frame_start")]])
            b, lr, ldt = ctx.beliefs_at(f0, side)
            n_cfg, n_per = a.m_configs, a.n_roll // a.m_configs
            # all K tactics in one batched rollout: index = cfg * (K * n_per) + tactic * n_per + j
            st = sim.init_states(ctx.P, ctx.F, ctx.rounds, f0, side, n_cfg, enemy_belief=b, mode="belief", buy_prob=ctx.buy,
                                 rng=torch.Generator().manual_seed(int(ri)))
            st = {k: (v.repeat_interleave(K * n_per, 0) if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n_cfg else v) for k, v in st.items()}
            key = "tac_t" if side == 0 else "tac_ct"
            st[key] = (torch.arange(n_cfg * K * n_per, device=sim.dev) // n_per) % K
            pT, _ = sim.rollout(st, horizon=a.horizon, seed=int(ri))
            p_our = pT if side == 0 else 1 - pT
            per_cfg = p_our.reshape(n_cfg, K, n_per).mean(2).cpu().numpy()            # [n_cfg, K]
            wp = per_cfg.mean(0); q = max(1, int(np.ceil(0.1 * n_cfg)))
            cvar = np.sort(per_cfg, 0)[:q].mean(0)
            tw = int(ctx.rounds[ri, 1]); y = tw if side == 0 else 1 - tw
            row = {"round": int(ri), "map": MAPS[mi], "side": a.side, "actual": int(lab[side]), "y": y, "wp": wp.tolist(), "cvar10": cvar.tolist(),
                   "t_buy": int(ctx.rounds[ri, ROUND_COLS.index("t_buy")]), "ct_buy": int(ctx.rounds[ri, ROUND_COLS.index("ct_buy")]),
                   "score_diff_t": int(ctx.rounds[ri, RC["score_diff_t"]]), "demo": int(ctx.rounds[ri, RC["demo_idx"]])}
            with open(spath, "a") as fh:
                fh.write(json.dumps(row) + "\n"); fh.flush(); os.fsync(fh.fileno())
            n += 1
            if n % 10 == 0:
                print(f"tactics {a.side} {MAPS[mi]} {n} rounds {time.time()-t0:.0f}s", flush=True)
    write_json(os.path.join(out, "progress.json"), {"rounds_done": len(read_rows(spath)), "target": int(len(pick))})
    # summary: agreement between actual tactic and the recommendation (risk-sensitive rule)
    R = read_rows(spath)
    agree = []; y = []; dwp = []; grp = []
    for r in R:
        wp, cv = np.array(r["wp"]), np.array(r["cvar10"])
        ahead = r["score_diff_t"] * (1 if r["side"] == "T" else -1) > 0
        rec = int(np.argmax(cv if ahead else wp))
        agree.append(int(rec == r["actual"])); y.append(r["y"]); dwp.append(wp[rec] - wp[r["actual"]]); grp.append(r["demo"])
    agree, y, grp = np.array(agree), np.array(y), np.array(grp)
    res = {"n_rounds": len(R), "agree_rate": float(agree.mean()) if len(R) else None,
           "winrate_agree": float(y[agree == 1].mean()) if (agree == 1).any() else None,
           "winrate_disagree": float(y[agree == 0].mean()) if (agree == 0).any() else None,
           "mean_dWP_rec_vs_actual": float(np.mean(dwp)) if len(R) else None}
    write_json(os.path.join(out, "metrics.json"), res)
    append_row(rows, {"experiment": "sim_tactics", "side": a.side, "metrics": res})
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "fidelity", "tactics"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default="main")
    ap.add_argument("--n_states", type=int, default=3000)
    ap.add_argument("--n_roll", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--n_rounds", type=int, default=600)
    ap.add_argument("--m_configs", type=int, default=16)
    ap.add_argument("--horizon", type=float, default=60.0)
    ap.add_argument("--side", default="T")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = os.path.join(cfg["paths"]["results"], "rows.jsonl")
    v = VARIANTS.get(a.variant, VARIANTS["main"])
    ctx = Ctx(cfg, a.device)
    sim = Simulator(os.path.join(cfg["paths"]["checkpoints"], "sim"), cfg["paths"]["maps"], device=a.device, move=v["move"], duel=v["duel"])
    {"calibrate": run_calibrate, "fidelity": run_fidelity, "tactics": run_tactics}[a.cmd](a, cfg, ctx, sim, rows)


if __name__ == "__main__":
    main()
