"""Train the neural graph-diffusion belief kernel end-to-end through the differentiable filter (attachment A3).

Loss = mean negative log-belief of the true region of every hidden (alive, not revealed) enemy after the measurement
update, over whole training rounds (both views). Validation compares with the count-based HMM kernel on the same
rounds (Top-3, log-likelihood). Rows: results/rows.jsonl (experiment = belief_train).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, append_row, unit_done, write_json, set_seed  # noqa: E402
from build_dataset import MAPS, RC  # noqa: E402
from belief import NeuralKernel, round_tensors, run_filter, hmm_kernel, map_stats_tensors, DEFAULT_SOUND  # noqa: E402


@torch.no_grad()
def evaluate(model, cfg, P, F, rounds, smoke, split, dev, max_rounds, ms_all, K_all):
    out = {"neural": [0.0, 0.0, 0], "hmm": [0.0, 0.0, 0]}
    for mi, m in enumerate(MAPS):
        if mi not in ms_all: continue
        rid = np.where((rounds[:, RC["map_idx"]] == mi) & (rounds[:, RC["split"]] == split))[0][:max_rounds]
        for c0 in range(0, len(rid), 64):
            for view in (0, 1):
                rt = round_tensors(P, F, smoke, rounds, rid[c0:c0 + 64], view, dev)
                hidden = rt["en_alive"] & ~rt["en_vis"] & rt["valid"][..., None]
                for name in ("neural", "hmm"):
                    rec = run_filter(rt, view, ms_all[mi], kernel=name, K_hmm=K_all[mi], neural=model)
                    gt = rec["rank"][hidden].float(); eq = rec["ties"][hidden].clamp(min=1).float()
                    out[name][0] += ((3 - gt) / eq).clamp(0, 1).sum().item()
                    out[name][1] += rec["p_true"][hidden].clamp(min=1e-6).log().sum().item()
                    out[name][2] += int(hidden.sum())
    return {k: {"top3": v[0] / max(v[2], 1), "loglik": v[1] / max(v[2], 1), "n": v[2]} for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch_rounds", type=int, default=32)
    ap.add_argument("--val_rounds", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config); set_seed(a.seed)
    rows = os.path.join(cfg["paths"]["results"], "rows.jsonl")
    run = f"neural_belief_s{a.seed}"
    if unit_done(rows, experiment="belief_train", run=run, stage="final"):
        print("done"); return
    D = cfg["paths"]["processed"]; dev = a.device
    P = np.load(os.path.join(D, "players.npy"), mmap_mode="r"); F = np.load(os.path.join(D, "frames.npy"), mmap_mode="r")
    rounds = np.load(os.path.join(D, "rounds.npy")); smoke = np.load(os.path.join(D, "smoke_mask.npy"), mmap_mode="r")
    ms_all, K_all, tr_by_map = {}, {}, {}
    for mi, m in enumerate(MAPS):
        p = os.path.join(cfg["paths"]["maps"], f"{m}_stats.npz")
        if os.path.exists(p):
            ms_all[mi] = map_stats_tensors(p, dev); K_all[mi] = torch.as_tensor(hmm_kernel(np.load(p)), device=dev)
            tr_by_map[mi] = np.where((rounds[:, RC["map_idx"]] == mi) & (rounds[:, RC["split"]] == 0))[0]
    model = NeuralKernel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    iters = 4 if a.smoke else a.iters
    rng = np.random.default_rng(a.seed); t0 = time.time()
    ck = os.path.join(cfg["paths"]["checkpoints"], run); os.makedirs(ck, exist_ok=True)
    maps = list(tr_by_map.keys()); wts = np.array([len(tr_by_map[m]) for m in maps], float); wts /= wts.sum()
    hist = []
    for it in range(iters):
        mi = int(rng.choice(maps, p=wts)); view = int(rng.integers(0, 2))
        rid = rng.choice(tr_by_map[mi], size=a.batch_rounds if not a.smoke else 4, replace=False)
        rt = round_tensors(P, F, smoke, rounds, np.sort(rid), view, dev)
        rec = run_filter(rt, view, ms_all[mi], kernel="neural", neural=model, record=False, train_loss=True)
        opt.zero_grad(); rec["nll"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        hist.append(float(rec["nll"]))
        if it % 100 == 0:
            print(f"it {it} nll {np.mean(hist[-100:]):.4f} {time.time()-t0:.0f}s", flush=True)
            append_row(rows, {"experiment": "belief_train", "run": run, "stage": "iter", "iter": it, "nll": float(np.mean(hist[-100:]))})
            torch.save(model.state_dict(), os.path.join(ck, "kernel.pt"))
    torch.save(model.state_dict(), os.path.join(ck, "kernel.pt"))
    model.eval()
    val = evaluate(model, cfg, P, F, rounds, smoke, 1, dev, 8 if a.smoke else a.val_rounds, ms_all, K_all)
    res = {"experiment": "belief_train", "run": run, "stage": "final", "val": val, "iters": iters,
           "seconds": time.time() - t0, "smoke": a.smoke,
           "neural_better": bool(val["neural"]["top3"] > val["hmm"]["top3"] and val["neural"]["loglik"] > val["hmm"]["loglik"])}
    write_json(os.path.join(cfg["paths"]["results"], "belief_neural_train", "metrics.json"), res)
    append_row(rows, res)
    print(res)


if __name__ == "__main__":
    main()
