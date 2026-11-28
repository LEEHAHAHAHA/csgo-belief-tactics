"""Evaluation tools on top of a trained Student (and Teacher):
  latency      C5: CPU single-query latency (belief step + Student forward + region attribution), 2 threads
  turning      A8: non-kill turning points on the Student's 2-Hz test win-probability curves
  attribution  A6: region -> player influence I(r->p) by Integrated Gradients; Fidelity+ vs random regions;
               smoke check: real smoke landings (actual dV) vs model counterfactual 'smoke in r' (dV_cf)
  pos_cvar     A7: position optimality POS(p,t) and belief-sampled Teacher CVaR10% on test frames
Results: results/eval/<cmd>/metrics.json + rows.jsonl; per-item data in npz for the analysis step.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, append_row, write_json, read_rows, set_seed, auc  # noqa: E402
from features import Store, teacher_inputs_from_knowledge  # noqa: E402
from models import build_model  # noqa: E402
from train_wp import make_frames  # noqa: E402
from geometry import R_MAX  # noqa: E402
from build_dataset import FCI, RC, MAPS  # noqa: E402
from parse_esta import PC, ROUND_COLS  # noqa: E402

DYN = slice(12, 18)          # region dynamic features in xr: own, en_vis, mass, smoke, fire, bomb
CLEAR_DIMS = [13, 14, 15, 16]  # baseline 'cleared region': no visible enemy, no belief mass, no smoke/fire


def load_run(cfg, run, dev):
    m = json.load(open(os.path.join(cfg["paths"]["results"], "wp", run, "metrics.json")))
    mcfg = m["model_cfg"]
    model = build_model(mcfg).to(dev)
    model.load_state_dict(torch.load(os.path.join(cfg["paths"]["checkpoints"], run, "best.pt"), map_location=dev))
    model.eval()
    return model, mcfg, m


def forward_with(model, store, idx, mode, mcfg, dcfg, edit=None):
    """Forward; `edit(g, M, Fe)` may modify the newest frame's inputs in place (counterfactuals)."""
    fr = make_frames(store, idx, mode, mcfg, dcfg)
    if edit is not None:
        g, M, Fe = fr[-1]
        g, M, Fe = edit(g, M, Fe)
        fr[-1] = (g, M, Fe)
    return model(fr)


def integrated_gradients(model, store, idx, mcfg, dcfg, steps=16):
    """I(r->p) for the 5 own players (survival logit) and the win logit: [B, 6, R]."""
    fr = make_frames(store, idx, "student", mcfg, dcfg)
    g, M, Fe = fr[-1]
    xr = g["xr"].detach()
    base = xr.clone(); base[..., CLEAR_DIMS] = 0
    tot = torch.zeros((xr.shape[0], 6, R_MAX), device=xr.device)
    for a in torch.linspace(1.0 / steps, 1.0, steps):
        x = (base + a * (xr - base)).requires_grad_(True)
        g2 = dict(g); g2["xr"] = x
        # GPU-step fix: cuDNN's GRU has no backward in eval mode -> run the GRU with the native kernel here
        with torch.backends.cudnn.flags(enabled=False):
            out = model(fr[:-1] + [(g2, M, Fe)])
        targets = [out["surv"][:, p] for p in range(5)] + [out["logit"]]
        for k, tgt in enumerate(targets):
            gr, = torch.autograd.grad(tgt.sum(), x, retain_graph=k < 5)
            tot[:, k] += (gr * (xr - base))[..., DYN].sum(-1) / steps
    return tot * g["reg_valid"][:, None].float()


def cmd_latency(a, cfg, dev):
    from belief import round_tensors, run_filter, hmm_kernel, map_stats_tensors
    torch.set_num_threads(2)
    store = Store(cfg["paths"]["processed"], device="cpu", belief_variant=cfg["belief"]["kernel"])
    model, mcfg, _ = load_run(cfg, a.run, "cpu")
    te = store.sample_index(2, stride=1, max_n=a.n, seed=5)
    D = cfg["paths"]["processed"]
    P = np.load(os.path.join(D, "players.npy"), mmap_mode="r"); F = np.load(os.path.join(D, "frames.npy"), mmap_mode="r")
    rounds = np.load(os.path.join(D, "rounds.npy")); smoke = np.load(os.path.join(D, "smoke_mask.npy"), mmap_mode="r")
    ms_cache = {}
    times = {"belief_step": [], "student_forward": [], "attribution": [], "total": []}
    for k in range(len(te)):
        f, v = int(te[k, 0]), int(te[k, 1])
        r = int(F[f, FCI["round_idx"]]); mi = int(rounds[r, RC["map_idx"]])
        if mi not in ms_cache:
            pth = os.path.join(cfg["paths"]["maps"], f"{MAPS[mi]}_stats.npz")
            ms_cache[mi] = (map_stats_tensors(pth), torch.as_tensor(hmm_kernel(np.load(pth))))
        ms, K = ms_cache[mi]
        # one filter step at frame f (prediction + updates) on a 2-frame window
        s = max(f - 1, int(rounds[r, ROUND_COLS.index("frame_start")]))
        rt = round_tensors(P, F, smoke, rounds, np.array([r]), v)
        rt = {kk: (vv[:, s - int(rounds[r, ROUND_COLS.index("frame_start")]):f - int(rounds[r, ROUND_COLS.index("frame_start")]) + 1] if vv.dim() >= 2 and kk != "smoke_dummy" else vv) for kk, vv in rt.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            run_filter(rt, v, ms, K_hmm=K, record=False)
        t1 = time.perf_counter()
        b = te[k:k + 1]
        t1b = t1
        if a.streaming and getattr(model, "temporal", False):
            # streaming deployment: embeddings of the previous K-1 frames were computed at earlier ticks (cached)
            fr_all = make_frames(store, b, "student", mcfg, cfg["data"])
            with torch.no_grad():
                hist = [model.encode_frame(*f_)[0] for f_ in fr_all[:-1]]
            t1b = time.perf_counter()
            g, M, Fe = store_frame = (lambda fl: fl[-1])(make_frames(store, b, "student", dict(mcfg, temporal=False), cfg["data"]))
            x = g["xr"].clone().requires_grad_(True); g2 = dict(g); g2["xr"] = x
            e, nodes, _ = model.encode_frame(g2, M, Fe)
            h, _ = model.gru(torch.stack(hist + [e], 1).float()); h = h[:, -1]
            logit = model.win(h).squeeze(-1)
            t2 = time.perf_counter()
            gr, = torch.autograd.grad(logit.sum(), x)
            top = (gr * x)[..., DYN].sum(-1).abs().topk(3).indices
            t3 = time.perf_counter()
        else:
            with torch.no_grad():
                out = forward_with(model, store, b, "student", mcfg, cfg["data"])
            t2 = time.perf_counter()
            # gradient x input region attribution for the win logit (single backward)
            fr = make_frames(store, b, "student", mcfg, cfg["data"]); g, M, Fe = fr[-1]
            x = g["xr"].clone().requires_grad_(True); g2 = dict(g); g2["xr"] = x
            o = model(fr[:-1] + [(g2, M, Fe)]); gr, = torch.autograd.grad(o["logit"].sum(), x)
            top = (gr * x)[..., DYN].sum(-1).abs().topk(3).indices
            t3 = time.perf_counter()
        if k >= 20:  # warm-up excluded
            times["belief_step"].append(t1 - t0); times["student_forward"].append(t2 - t1b)
            times["attribution"].append(t3 - t2); times["total"].append((t1 - t0) + (t3 - t1b))
    res = {k: {"median_ms": 1000 * float(np.median(v)), "p95_ms": 1000 * float(np.percentile(v, 95))} for k, v in times.items()}
    res["total_without_attribution"] = {"p95_ms": 1000 * float(np.percentile(np.array(times["total"]) - np.array(times["attribution"]), 95))}
    res["n"] = len(times["total"]); res["threads"] = 2; res["run"] = a.run; res["streaming"] = bool(a.streaming)
    res["C5_pass"] = res["total"]["p95_ms"] < cfg["criteria"]["C5_p95_ms_lt"]
    out = os.path.join(cfg["paths"]["results"], "eval", "latency" + ("_streaming" if a.streaming else "")); write_json(os.path.join(out, "metrics.json"), res)
    append_row(os.path.join(cfg["paths"]["results"], "rows.jsonl"), {"experiment": "latency", "run": a.run, "streaming": bool(a.streaming), "metrics": res})
    print(res)


def cmd_turning(a, cfg, dev):
    z = np.load(os.path.join(cfg["paths"]["results"], "wp", a.run, "preds_test.npz"))
    D = cfg["paths"]["processed"]
    F = np.load(os.path.join(D, "frames.npy"), mmap_mode="r"); kills = np.load(os.path.join(D, "kills.npy"))
    rounds = np.load(os.path.join(D, "rounds.npy"))
    T = float(z["T"]); p = 1 / (1 + np.exp(-z["logit"] / T)); fr, vw, y = z["frame"], z["view"], z["y"]
    kill_frames = set(kills[:, 1].astype(np.int64).tolist())
    order = np.lexsort((fr, vw)); fr, vw, y, p = fr[order], vw[order], y[order], p[order]
    rid = np.asarray(F[fr, FCI["round_idx"]]).astype(np.int64)
    ev = []
    for k in range(2, len(fr)):
        if rid[k] != rid[k - 2] or vw[k] != vw[k - 2] or fr[k] - fr[k - 2] != 2:
            continue
        d = p[k] - p[k - 2]
        if abs(d) >= 0.03:
            near = any((fr[k] + o) in kill_frames for o in range(-3, 2))   # kill within +-1 s of the 1-s window
            ev.append((fr[k], vw[k], d, near, y[k], rid[k]))
    ev = np.array(ev, dtype=float).reshape(-1, 6)
    if len(ev) == 0:
        print("no turning events (predictions not on consecutive frames?)"); return
    nonkill = ev[:, 3] == 0
    agree = np.sign(ev[:, 2]) == np.where(ev[:, 4] == 1, 1, -1)
    # dedupe: one event per 1-s window run (consecutive frames) for the per-round count
    res = {"n_events": int(len(ev)), "nonkill_share": float(nonkill.mean()),
           "nonkill_direction_agreement": float(agree[nonkill].mean()), "kill_direction_agreement": float(agree[~nonkill].mean()),
           "nonkill_events_per_round": float(nonkill.sum() / max(len(np.unique(ev[:, 5])), 1)),
           "H5_pass": bool(nonkill.mean() >= 0.30 and agree[nonkill].mean() > 0.5), "run": a.run}
    # binomial test of agreement > 0.5 on non-kill events (round-clustered bootstrap)
    rng = np.random.default_rng(0); ur, inv = np.unique(ev[nonkill, 5], return_inverse=True)
    s = np.bincount(inv, weights=agree[nonkill]); n = np.bincount(inv)
    boots = [s[k].sum() / n[k].sum() for k in (rng.integers(0, len(ur), len(ur)) for _ in range(1000))]
    res["nonkill_agreement_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out = os.path.join(cfg["paths"]["results"], "eval", "turning"); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "events.npz"), events=ev)
    write_json(os.path.join(out, "metrics.json"), res)
    append_row(os.path.join(cfg["paths"]["results"], "rows.jsonl"), {"experiment": "turning", "run": a.run, "metrics": res})
    print(res)


def cmd_attribution(a, cfg, dev):
    set_seed(0)
    store = Store(cfg["paths"]["processed"], device=dev, belief_variant=cfg["belief"]["kernel"])
    model, mcfg, _ = load_run(cfg, a.run, dev)
    te = store.sample_index(2, stride=4, max_n=a.n, seed=7)
    fid_top, fid_rand, attrs = [], [], []
    for c0 in range(0, len(te), a.bs):
        b = te[c0:c0 + a.bs]
        I = integrated_gradients(model, store, b, mcfg, cfg["data"])
        attrs.append(I.cpu().numpy().astype(np.float16))
        with torch.no_grad():
            p0 = torch.sigmoid(forward_with(model, store, b, "student", mcfg, cfg["data"])["logit"])
            win_attr = I[:, 5].abs()
            valid = store.static[store.map_idx[b[:, 0]]][..., 10] > 0
            top = win_attr.masked_fill(~valid, -1).topk(3, -1).indices
            rnd = torch.multinomial(valid.float(), 3)
            for sel, acc in ((top, fid_top), (rnd, fid_rand)):
                def edit(g, M, Fe, sel=sel):
                    xr = g["xr"].clone()
                    for d in CLEAR_DIMS:
                        xr[..., d] = xr[..., d].scatter(1, sel, 0.0)
                    g = dict(g); g["xr"] = xr; return g, M, Fe
                p1 = torch.sigmoid(forward_with(model, store, b, "student", mcfg, cfg["data"], edit)["logit"])
                acc.append((p1 - p0).abs().cpu().numpy())
        print(f"attribution {c0 + len(b)}/{len(te)}", flush=True)
    ft, fr_ = np.concatenate(fid_top), np.concatenate(fid_rand)
    # smoke check: real smoke landings
    sm = store.smoke
    f_all = torch.arange(1, store.N, device=dev)
    test_f = f_all[(store.split[f_all] == 2) & (store.frame_round[f_all] == store.frame_round[f_all - 1]) & (f_all + 1 <= store.round_end[f_all])]
    new = (sm[test_f] & ~sm[test_f - 1]) != 0
    cand = test_f[new][: a.n_smoke * 3]
    g_ = torch.Generator(device="cpu").manual_seed(3)
    cand = cand[torch.randperm(len(cand), generator=g_)[: a.n_smoke].to(dev)]
    act, cf = [], []
    for c0 in range(0, len(cand), a.bs):
        f = cand[c0:c0 + a.bs]
        newbits = sm[f] & ~sm[f - 1]
        r = torch.stack([(newbits >> k) & 1 for k in range(R_MAX)], -1).float().argmax(-1)  # first new smoke region
        for view in (0, 1):
            vv = torch.full_like(f, view)
            with torch.no_grad():
                pa = torch.sigmoid(forward_with(model, store, torch.stack([f - 1, vv], 1), "student", mcfg, cfg["data"])["logit"])
                pb = torch.sigmoid(forward_with(model, store, torch.stack([torch.minimum(f + 1, store.round_end[f]), vv], 1), "student", mcfg, cfg["data"])["logit"])
                def edit(g, M, Fe, r=r):
                    xr = g["xr"].clone(); xr[torch.arange(len(r)), r, 15] = 1.0; g = dict(g); g["xr"] = xr; return g, M, Fe
                pc = torch.sigmoid(forward_with(model, store, torch.stack([f - 1, vv], 1), "student", mcfg, cfg["data"], edit)["logit"])
            act.append((pb - pa).cpu().numpy()); cf.append((pc - pa).cpu().numpy())
    act, cf = np.concatenate(act), np.concatenate(cf)
    from scipy.stats import spearmanr, pearsonr
    res = {"fidelity_top3_mean_abs_dp": float(ft.mean()), "fidelity_random3_mean_abs_dp": float(fr_.mean()),
           "fidelity_plus": float(ft.mean() - fr_.mean()), "frac_top_gt_random": float((ft > fr_).mean()), "n": int(len(ft)),
           "smoke_check": {"n_events": int(len(act)), "pearson": float(pearsonr(act, cf)[0]) if len(act) > 2 else None,
                           "spearman": float(spearmanr(act, cf)[0]) if len(act) > 2 else None,
                           "sign_agreement": float((np.sign(act) == np.sign(cf)).mean()) if len(act) else None}, "run": a.run}
    out = os.path.join(cfg["paths"]["results"], "eval", "attribution"); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "attr.npz"), frames=te.cpu().numpy(), I=np.concatenate(attrs), fid_top=ft, fid_rand=fr_, smoke_act=act, smoke_cf=cf)
    write_json(os.path.join(out, "metrics.json"), res)
    append_row(os.path.join(cfg["paths"]["results"], "rows.jsonl"), {"experiment": "attribution", "run": a.run, "metrics": res})
    print(res)


def candidate_moves(store, g, mi, p, max_geo=625.0, min_occ=1e-3, side=None):
    """Regions reachable within 2.5 s from player p's region with historical own-side support."""
    from belief import map_stats_tensors
    reg = g["o_reg"][:, p]
    geo = store.geo[mi, reg]                                                        # [B,R]
    return (geo <= max_geo) & (store.static[mi][..., 10] > 0)


def cmd_pos_cvar(a, cfg, dev):
    from simulate import Ctx
    set_seed(0)
    store = Store(cfg["paths"]["processed"], device=dev, belief_variant=cfg["belief"]["kernel"])
    model, mcfg, _ = load_run(cfg, a.run, dev)
    teacher, tcfg, _ = load_run(cfg, a.teacher_run, dev)
    ctx = Ctx(cfg, dev)
    occ = {}
    te = store.sample_index(2, stride=4, max_n=a.n, seed=11)
    te = te[torch.argsort(te[:, 0])]
    rows_out = []
    for c0 in range(0, len(te), a.bs):
        b = te[c0:c0 + a.bs]
        mi = store.map_idx[b[:, 0]]
        fr = make_frames(store, b, "student", mcfg, cfg["data"])
        with torch.no_grad():
            v0 = torch.sigmoid(model(fr)["logit"])
        g, M, Fe = fr[-1]
        own_d, en_d, surv, alive0 = store.future(b[:, 0], b[:, 1])
        pos = torch.zeros((len(b), 5), device=dev)
        for p in range(5):
            cand = candidate_moves(store, g, mi, p)                                    # [B,R]
            best = v0.clone()
            for r_try in range(R_MAX):
                ok = cand[:, r_try] & g["o_alive"][:, p]
                if not bool(ok.any()):
                    continue
                def edit(gg, MM, FF, p=p, r_try=r_try):
                    gg = dict(gg); xo = gg["xo"].clone(); oreg = gg["o_reg"].clone(); xr = gg["xr"].clone()
                    c = store.cen[gg["map_idx"], r_try]
                    xo[:, p, 0] = c[:, 0] / 2000; xo[:, p, 1] = c[:, 1] / 2000; xo[:, p, 2] = c[:, 2] / 300
                    old = oreg[:, p].clamp(min=0)
                    xr[torch.arange(len(old)), old, 12] -= 0.2; xr[:, r_try, 12] += 0.2
                    oreg[:, p] = r_try
                    gg["xo"], gg["o_reg"], gg["xr"] = xo, oreg, xr
                    M2, F2, _ = store.relations(gg, use_regions=mcfg["use_regions"])
                    return gg, M2, F2
                with torch.no_grad():
                    v1 = torch.sigmoid(forward_with(model, store, b, "student", mcfg, cfg["data"], edit)["logit"])
                best = torch.where(ok, torch.maximum(best, v1), best)
            pos[:, p] = torch.where(g["o_alive"][:, p], v0 - best, torch.zeros_like(v0))
        # CVaR10% from belief-sampled enemy configurations evaluated by the Teacher
        cvar = torch.zeros(len(b), device=dev); mean_t = torch.zeros(len(b), device=dev)
        for k in range(len(b)):
            f, v = int(b[k, 0]), int(b[k, 1])
            bel, _, _ = ctx.beliefs_at(np.array([f]), v)                               # [1,5,R]
            Msamp = a.m_samples
            samp = torch.multinomial(bel[0].clamp(min=1e-9), Msamp, replacement=True).T  # [M,5]
            bb = b[k:k + 1].expand(Msamp, -1)
            with torch.no_grad():
                # Teacher-layout inputs built from own-team knowledge only; hidden enemies <- belief samples (last frame)
                # and belief argmax (history frames)
                fr_s = make_frames(store, bb, "student", tcfg, cfg["data"]); fr_t = make_frames(store, bb, "teacher", tcfg, cfg["data"])
                frames_k = []
                for j, ((gs, _, _), (gt, _, _)) in enumerate(zip(fr_s, fr_t)):
                    gk = teacher_inputs_from_knowledge(store, gt, gs, samp if j == len(fr_s) - 1 else None)
                    M2, F2, _ = store.relations(gk, use_regions=tcfg["use_regions"])
                    frames_k.append((gk, M2, F2))
                vt = torch.sigmoid(teacher(frames_k)["logit"])
            q = max(1, int(0.1 * Msamp)); cvar[k] = vt.sort().values[:q].mean(); mean_t[k] = vt.mean()
        for k in range(len(b)):
            rows_out.append({"frame": int(b[k, 0]), "view": int(b[k, 1]), "v_student": float(v0[k]), "teacher_mean": float(mean_t[k]),
                             "cvar10": float(cvar[k]), "pos": pos[k].tolist(), "alive": g["o_alive"][k].tolist(),
                             "died5s": (alive0[k] & (surv[k] < 0.5)).tolist(), "y": float(store.labels(b[k:k + 1, 0], b[k:k + 1, 1])[0])})
        print(f"pos_cvar {c0 + len(b)}/{len(te)}", flush=True)
    out = os.path.join(cfg["paths"]["results"], "eval", "pos_cvar"); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "frames.jsonl"), "w") as fh:
        for r in rows_out: fh.write(json.dumps(r) + "\n")
    P_ = np.array([x for r in rows_out for x, al in zip(r["pos"], r["alive"]) if al])
    D_ = np.array([d for r in rows_out for d, al in zip(r["died5s"], r["alive"]) if al]).astype(float)
    res = {"n_frames": len(rows_out), "n_player_frames": int(len(P_)), "pos_mean": float(P_.mean()),
           "auc_neg_pos_predicts_death5s": auc(-P_, D_) if len(np.unique(D_)) > 1 else None,
           "death_rate_pos_q1": float(D_[P_ <= np.percentile(P_, 25)].mean()), "death_rate_pos_q4": float(D_[P_ >= np.percentile(P_, 75)].mean()),
           "teacher_student_consistency_mae": float(np.mean([abs(r["teacher_mean"] - r["v_student"]) for r in rows_out])),
           "cvar10_mean": float(np.mean([r["cvar10"] for r in rows_out])), "run": a.run, "teacher_run": a.teacher_run}
    write_json(os.path.join(out, "metrics.json"), res)
    append_row(os.path.join(cfg["paths"]["results"], "rows.jsonl"), {"experiment": "pos_cvar", "run": a.run, "metrics": res})
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["latency", "turning", "attribution", "pos_cvar"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", required=True, help="Student run id, e.g. student_kd_hgt_s0")
    ap.add_argument("--teacher_run", default="teacher_hgt_s0")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_smoke", type=int, default=3000)
    ap.add_argument("--m_samples", type=int, default=64)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--streaming", action="store_true", help="latency: reuse cached history-frame embeddings")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    sub = a.cmd + ("_streaming" if (a.cmd == "latency" and a.streaming) else "")
    mp = os.path.join(cfg["paths"]["results"], "eval", sub, "metrics.json")
    if os.path.exists(mp) and json.load(open(mp)).get("run") == a.run:
        print("already done:", mp); return
    {"latency": cmd_latency, "turning": cmd_turning, "attribution": cmd_attribution, "pos_cvar": cmd_pos_cvar}[a.cmd](a, cfg, a.device)


if __name__ == "__main__":
    main()
