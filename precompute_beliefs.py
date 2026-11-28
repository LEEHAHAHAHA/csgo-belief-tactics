"""Run the belief filter over all rounds / both views; cache Student belief inputs and evaluate C3.

Cache (data/processed/beliefs/<variant>/):
  mass.npy   uint8 [N, 2, R_MAX]     sum of enemy beliefs per region (x 255/5)
  enemy.npy  uint8 [N, 2, 5, 4]      last-seen region, dt since seen (x4, cap 63 s), argmax region, entropy (x40)
Metrics (val/test, hidden alive enemies) are appended to results/rows.jsonl (experiment = "belief").
Variants: hmm (count kernel), hmm_nosound, hmm_noneg, neural (needs --neural_ckpt).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, append_row, unit_done, write_json  # noqa: E402
from geometry import R_MAX  # noqa: E402
from build_dataset import MAPS, RC  # noqa: E402
from belief import (round_tensors, run_filter, hmm_kernel, map_stats_tensors, baseline_beliefs,  # noqa: E402
                    NeuralKernel, DEFAULT_SOUND)

DT_BUCKETS = [0, 2, 5, 10, 20, 1e9]


def summarize(acc):
    out = {}
    for name, d in acc.items():
        n = max(d["n"], 1)
        out[name] = {"top1": d["h1"] / n, "top3": d["h3"] / n, "top5": d["h5"] / n, "loglik": d["ll"] / n, "n": int(d["n"])}
        out[name]["by_dt"] = {f"{DT_BUCKETS[i]}-{DT_BUCKETS[i+1]}": {"top3": d["dt_h3"][i] / max(d["dt_n"][i], 1), "n": int(d["dt_n"][i])}
                              for i in range(len(DT_BUCKETS) - 1)}
    return out


def new_acc():
    k = len(DT_BUCKETS) - 1
    return {"n": 0, "h1": 0.0, "h3": 0.0, "h5": 0.0, "ll": 0.0, "dt_n": np.zeros(k), "dt_h3": np.zeros(k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default="hmm", choices=["hmm", "hmm_nosound", "hmm_noneg", "neural"])
    ap.add_argument("--neural_ckpt", default=None)
    ap.add_argument("--splits", default="0,1,2")
    ap.add_argument("--eval_splits", default="1,2")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--max_rounds", type=int, default=0, help="smoke test: rounds per map/split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = load_config(a.config)
    D = cfg["paths"]["processed"]; dev = a.device
    rows = os.path.join(cfg["paths"]["results"], "rows.jsonl")
    tag = a.tag or a.variant
    if unit_done(rows, experiment="belief", variant=tag, scope="all"):
        print("already done", tag); return
    P = np.load(os.path.join(D, "players.npy"), mmap_mode="r")
    F = np.load(os.path.join(D, "frames.npy"), mmap_mode="r")
    rounds = np.load(os.path.join(D, "rounds.npy"))
    smoke = np.load(os.path.join(D, "smoke_mask.npy"), mmap_mode="r")
    N = len(F)
    cache_dir = os.path.join(D, "beliefs", tag)
    if not a.no_cache:
        os.makedirs(cache_dir, exist_ok=True)
        mode = "r+" if os.path.exists(os.path.join(cache_dir, "mass.npy")) else "w+"
        mass = np.lib.format.open_memmap(os.path.join(cache_dir, "mass.npy"), mode, np.uint8, (N, 2, R_MAX))
        enemy = np.lib.format.open_memmap(os.path.join(cache_dir, "enemy.npy"), mode, np.uint8, (N, 2, 5, 4))
    sound = dict(DEFAULT_SOUND); sound.update({k: cfg["belief"][k] for k in ("fire_radius", "step_radius", "sigma")})
    neural = None
    if a.variant == "neural":
        neural = NeuralKernel().to(dev)
        neural.load_state_dict(torch.load(a.neural_ckpt, map_location=dev)); neural.eval()
    splits = [int(s) for s in a.splits.split(",")]; eval_splits = [int(s) for s in a.eval_splits.split(",")]
    accs = {}
    t0 = time.time()
    B = cfg["belief"]["batch_rounds"]
    for mi, m in enumerate(MAPS):
        sp_path = os.path.join(cfg["paths"]["maps"], f"{m}_stats.npz")
        if not os.path.exists(sp_path):
            continue
        ms = map_stats_tensors(sp_path, dev)
        K = torch.as_tensor(hmm_kernel(np.load(sp_path)), device=dev)
        for sp in splits:
            ridx = np.where((rounds[:, RC["map_idx"]] == mi) & (rounds[:, RC["split"]] == sp))[0]
            if a.max_rounds:
                ridx = ridx[:a.max_rounds]
            for c0 in range(0, len(ridx), B):
                rb = ridx[c0:c0 + B]
                for view in (0, 1):
                    rt = round_tensors(P, F, smoke, rounds, rb, view, dev)
                    with torch.no_grad():
                        rec = run_filter(rt, view, ms, kernel="neural" if neural is not None else "hmm", K_hmm=K,
                                         neural=neural, sound=sound, use_neg=a.variant != "hmm_noneg",
                                         use_sound=a.variant != "hmm_nosound")
                    valid = rt["valid"].cpu().numpy(); fr = rt["frame"].cpu().numpy()[valid]
                    if not a.no_cache:
                        mass[fr, view] = np.clip(rec["mass"].float().cpu().numpy()[valid] * 51.0, 0, 255).astype(np.uint8)
                        e = np.stack([rec["last_reg"].cpu().numpy(), np.clip(rec["dt"].cpu().numpy() * 4, 0, 252),
                                      rec["argmax"].cpu().numpy(), np.clip(rec["entropy"].cpu().numpy() * 40, 0, 255)], -1)
                        enemy[fr, view] = e[valid].astype(np.uint8)
                    if sp in eval_splits:
                        hidden = (rt["en_alive"] & ~rt["en_vis"] & rt["valid"][..., None]).cpu().numpy()
                        dt = rec["dt"].cpu().numpy()[hidden]
                        dtb = np.clip(np.searchsorted(DT_BUCKETS, dt, side="right") - 1, 0, len(DT_BUCKETS) - 2)
                        cand = {"filter": (rec["p_true"], rec["rank"], rec["ties"])}
                        cand.update(baseline_beliefs(rt, view, ms, rec))
                        for name, (pt, gt, eq) in cand.items():
                            key = (name, sp)
                            acc = accs.setdefault(key, new_acc())
                            gt = gt.cpu().numpy()[hidden].astype(np.float64); eq = np.maximum(eq.cpu().numpy()[hidden], 1).astype(np.float64)
                            pt = pt.cpu().numpy()[hidden]
                            hit = {k: np.clip((k - gt) / eq, 0, 1) for k in (1, 3, 5)}   # expected top-k hit under random tie-breaking
                            acc["n"] += len(gt); acc["h1"] += hit[1].sum(); acc["h3"] += hit[3].sum(); acc["h5"] += hit[5].sum()
                            acc["ll"] += np.log(np.clip(pt, 1e-6, 1)).sum()
                            np.add.at(acc["dt_n"], dtb, 1); np.add.at(acc["dt_h3"], dtb, hit[3])
                            # per-round paired statistics for the C3 bootstrap
                            rid = np.broadcast_to(rb[:, None, None], hidden.shape)[hidden]
                            acc.setdefault("round_ids", []).append(rid); acc.setdefault("hit3", []).append(hit[3].astype(np.float32))
                print(f"{m} split{sp} {min(c0 + B, len(ridx))}/{len(ridx)} rounds  {time.time() - t0:.0f}s", flush=True)
    # C3: paired round-level bootstrap of Top-3 (filter vs reach-uniform) on test (split 2) and val (split 1)
    res = {}
    for sp in eval_splits:
        summ = summarize({k[0]: v for k, v in accs.items() if k[1] == sp})
        if ("filter", sp) in accs and ("reach_uniform", sp) in accs:
            rid = np.concatenate(accs[("filter", sp)]["round_ids"])
            hf = np.concatenate(accs[("filter", sp)]["hit3"]); hu = np.concatenate(accs[("reach_uniform", sp)]["hit3"])
            ur, inv = np.unique(rid, return_inverse=True)
            df = np.bincount(inv, weights=hf - hu); n = np.bincount(inv)
            rng = np.random.default_rng(0); boots = []
            for _ in range(2000):
                k = rng.integers(0, len(ur), len(ur)); boots.append(df[k].sum() / n[k].sum())
            boots = np.array(boots)
            summ["C3"] = {"delta_top3": float(df.sum() / n.sum()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                          "p_one_sided": float((boots <= 0).mean() + 1.0 / len(boots)), "n_rounds": int(len(ur)),
                          "ratio_top3": summ["filter"]["top3"] / max(summ["reach_uniform"]["top3"], 1e-9)}
        res[f"split{sp}"] = summ
        append_row(rows, {"experiment": "belief", "variant": tag, "scope": f"split{sp}", "metrics": summ,
                          "sound": sound, "max_rounds": a.max_rounds})
    append_row(rows, {"experiment": "belief", "variant": tag, "scope": "all", "seconds": time.time() - t0,
                      "max_rounds": a.max_rounds})
    write_json(os.path.join(cfg["paths"]["results"], f"belief_{tag}", "metrics.json"), res)
    print({k: {n: (v["top3"], v["loglik"]) for n, v in s.items() if isinstance(v, dict) and "top3" in v} for k, s in res.items()})


if __name__ == "__main__":
    main()
