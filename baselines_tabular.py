"""Tabular baselines (CPU): logistic regression lower bound, ESTA-style GBDT (LightGBM / XGBoost) on aggregated
state features, and the fallback 'GBDT + graph-derived features' (region control + belief mass + support counts).
Each (model, info-mode, seed) is one unit -> one row in results/rows.jsonl and results/wp/<run>/preds_test.npz.

  python baselines_tabular.py --models logreg lgbm xgb lgbm_graph --modes student teacher
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, append_row, unit_done, write_json, wp_metrics  # noqa: E402
from features import Store  # noqa: E402
from geometry import R_MAX  # noqa: E402


def flat_features(store, idx, mode, kind, chunk=65536):
    """kind: simple (logreg), agg (ESTA-style aggregates), graph (agg + region-level graph features).
    Memory-lean: writes chunk results into one preallocated float32 array; graph features are computed directly
    (no dense relation tensors)."""
    out = None
    for c0 in range(0, len(idx), chunk):
        b = idx[c0:c0 + chunk]
        with torch.no_grad():
            g = store.frame_graph(b[:, 0], b[:, 1], mode=mode)
            xg = g["xg"]
            if kind == "simple":
                x = torch.cat([xg[:, 0:7], xg[:, 7:9], xg[:, 9:10], xg[:, 10:14],
                               (xg[:, 7:8] - xg[:, 8:9]), xg[:, 3:4] * xg[:, 0:1]], -1)
            else:
                oa = g["o_alive"].float()[..., None]; ea = g["e_alive"].float()[..., None]
                xo, xe = g["xo"], g["xe"]
                parts = [xg, (xo * oa).sum(1), (xo * oa).sum(1) / oa.sum(1).clamp(min=1), (xe * ea).sum(1),
                         (xe * ea).sum(1) / ea.sum(1).clamp(min=1)]
                if kind == "graph":
                    xr = g["xr"]
                    own_cnt, en_cnt, mass = xr[..., 12], xr[..., 13], xr[..., 14]
                    st = xr[..., :12]
                    near_a = (st[..., 2] < 0.4).float(); near_b = (st[..., 3] < 0.4).float()
                    # support: alive own pairs within 1000 units; threat: empirical LoS between own and (believed) enemy regions
                    d = torch.cdist(xo[..., :2], xo[..., :2]) * 2000.0
                    support = ((d < 1000) & (oa > 0) & (oa.transpose(1, 2) > 0)).float().sum((1, 2)) - oa.sum((1, 2))
                    mi = g["map_idx"]
                    vv = store.vis[mi[:, None, None], g["o_reg"].clamp(min=0)[:, :, None], g["e_reg"].clamp(min=0)[:, None, :]]
                    threat = (vv * oa * ea.transpose(1, 2)).sum((1, 2))
                    parts += [own_cnt, mass + en_cnt,
                              torch.stack([(own_cnt * near_a).sum(1), (own_cnt * near_b).sum(1), ((mass + en_cnt) * near_a).sum(1),
                                           ((mass + en_cnt) * near_b).sum(1), xr[..., 15].sum(1), xr[..., 16].sum(1),
                                           support, threat], -1)]
                x = torch.cat(parts, -1)
        x = x.float().cpu().numpy()
        if out is None:
            out = np.empty((len(idx), x.shape[1]), dtype=np.float32)
        out[c0:c0 + len(x)] = x
        del g, x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=["logreg", "lgbm", "xgb", "lgbm_graph"])
    ap.add_argument("--modes", nargs="+", default=["student", "teacher"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--max_train", type=int, default=3_000_000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.set_num_threads(a.threads)
    rows = os.path.join(cfg["paths"]["results"], "rows.jsonl")
    store = Store(cfg["paths"]["processed"], device="cpu", belief_variant=cfg["belief"]["kernel"])
    n_tr = 20000 if a.smoke else a.max_train
    tr = store.sample_index(0, stride=cfg["data"]["train_stride"], max_n=n_tr, seed=0)
    va = store.sample_index(1, stride=2, max_n=10000 if a.smoke else 0, seed=1)
    te = store.sample_index(2, stride=1, max_n=10000 if a.smoke else 0, seed=2)
    ytr, yva, yte = (store.labels(i[:, 0], i[:, 1]).numpy() for i in (tr, va, te))
    nk = (~store.near_kill[te[:, 0]]).numpy()
    cache = {}
    for mode in a.modes:
        for name in a.models:
            kind = {"logreg": "simple", "lgbm": "agg", "xgb": "agg", "lgbm_graph": "graph"}[name]
            for seed in a.seeds if name != "logreg" else [0]:
                run = f"tab_{name}_{mode}_s{seed}" + ("_smoke" if a.smoke else "")
                if unit_done(rows, experiment="wp", run=run, stage="final"):
                    print(run, "done"); continue
                t0 = time.time()
                key = (mode, kind)
                if key not in cache:
                    cache = {}   # keep one feature set in memory at a time (up to ~10 GB for 'graph')
                    cache[key] = tuple(flat_features(store, i, mode, kind) for i in (tr, va, te))
                    print(f"features {key}: {cache[key][0].shape} in {time.time()-t0:.0f}s", flush=True)
                Xtr, Xva, Xte = cache[key]
                if name == "logreg":
                    from sklearn.linear_model import LogisticRegression
                    from sklearn.preprocessing import StandardScaler
                    sc = StandardScaler().fit(Xtr)
                    clf = LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(Xtr), ytr)
                    pva = clf.predict_proba(sc.transform(Xva))[:, 1]; pte = clf.predict_proba(sc.transform(Xte))[:, 1]
                elif name in ("lgbm", "lgbm_graph"):
                    import lightgbm as lgb
                    clf = lgb.LGBMClassifier(n_estimators=1500 if not a.smoke else 50, learning_rate=0.08, num_leaves=127,
                                             min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                             reg_lambda=1.0, random_state=seed, n_jobs=a.threads, verbose=-1)
                    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
                    pva = clf.predict_proba(Xva)[:, 1]; pte = clf.predict_proba(Xte)[:, 1]
                else:
                    import xgboost as xgb
                    clf = xgb.XGBClassifier(n_estimators=1500 if not a.smoke else 50, learning_rate=0.08, max_depth=8,
                                            subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=seed,
                                            n_jobs=a.threads, early_stopping_rounds=50, eval_metric="logloss")
                    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
                    pva = clf.predict_proba(Xva)[:, 1]; pte = clf.predict_proba(Xte)[:, 1]
                lte = np.log(np.clip(pte, 1e-6, 1 - 1e-6) / np.clip(1 - pte, 1e-6, 1))
                out_dir = os.path.join(cfg["paths"]["results"], "wp", run); os.makedirs(out_dir, exist_ok=True)
                np.savez(os.path.join(out_dir, "preds_test.npz"), frame=te[:, 0].numpy(), view=te[:, 1].numpy(),
                         logit=lte.astype(np.float32), y=yte.astype(np.int8), T=1.0)
                lva = np.log(np.clip(pva, 1e-6, 1 - 1e-6) / np.clip(1 - pva, 1e-6, 1))
                np.savez(os.path.join(out_dir, "preds_val.npz"), frame=va[:, 0].numpy(), view=va[:, 1].numpy(),
                         logit=lva.astype(np.float32), y=yva.astype(np.int8), T=1.0)
                final = {"experiment": "wp", "run": run, "stage": "final", "name": f"tab_{name}_{mode}", "seed": seed,
                         "mode": mode, "kd": False, "model_cfg": {"encoder": name, "features": kind},
                         "temperature": 1.0, "test_raw": wp_metrics(pte, yte, nk), "test_cal": wp_metrics(pte, yte, nk),
                         "val_cal": wp_metrics(pva, yva), "train_samples": int(len(tr)), "wall_seconds": time.time() - t0,
                         "n_features": int(Xtr.shape[1]), "smoke": a.smoke}
                write_json(os.path.join(out_dir, "metrics.json"), final)
                append_row(rows, final)
                print(run, final["test_raw"], flush=True)


if __name__ == "__main__":
    main()
