"""Analysis of the csgo-belief-tactics experiment (CPU only; no model is trained or re-scored here).

One run produces, from the per-run outputs of the GPU / CPU steps (results/...):
  analysis/results.json        all statistics (point values, seeds, match-clustered bootstrap CIs, p-values)
  tables/*.tex + manifest.json IEEE-style LaTeX tables (generated, hashed)
  figures/fig_*.{pdf,png} + manifest.json   data figures (map case figures come from code/review_tool.py)

  cd .work/csgo-belief-tactics/experiment && python3 analysis/analyze.py [--boot 2000] [--only fig_03]

Statistics: every confidence interval resamples whole test matches (demos) with replacement (B = --boot), i.e. the
unit of independence is the match, as in criteria.py. Standard deviations over seeds use ddof = 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "code"))
from build_dataset import FCI, RC, MAPS  # noqa: E402
from parse_esta import ROUND_COLS, PC  # noqa: E402

RES = os.path.join(EXP, "results")
PROC = os.path.join(EXP, "data", "processed")
TAB = os.path.join(EXP, "tables")
FIG = os.path.join(EXP, "figures")
STD_DDOF = 0

# ----------------------------------------------------------------------------------------------- run registry
# key -> (short label used in tables/figures, family, information mode)
RUNS = {
    "student_gatv2": ("GATv2 Student (final)", "graph", "student"),
    "student_kd_gatv2": ("GATv2 Student + KD", "graph", "student"),
    "student_kdmu0_gatv2": ("GATv2 Student + KD ($\\mu{=}0$)", "graph", "student"),
    "student_hgt": ("HGT Student [A1]", "graph", "student"),
    "student_kd_hgt": ("HGT Student + KD [A1+A5]", "graph", "student"),
    "gcn_student": ("GCN Student", "graph", "student"),
    "player_gat_student": ("Player-only GAT Student", "graph", "student"),
    "settransformer_student": ("Set Transformer", "set", "student"),
    "deepsets_student": ("Deep Sets", "set", "student"),
    "mlp_student": ("MLP", "set", "student"),
    "tab_xgb_student": ("XGBoost", "tabular", "student"),
    "tab_lgbm_student": ("LightGBM", "tabular", "student"),
    "tab_lgbm_graph_student": ("LightGBM + graph features", "tabular", "student"),
    "tab_logreg_student": ("Logistic regression", "tabular", "student"),
    "teacher_hgt": ("HGT Teacher [A1]", "graph", "teacher"),
    "tab_lgbm_teacher": ("LightGBM Teacher", "tabular", "teacher"),
    "tab_lgbm_graph_teacher": ("LightGBM + graph Teacher", "tabular", "teacher"),
    "tab_xgb_teacher": ("XGBoost Teacher", "tabular", "teacher"),
    "tab_logreg_teacher": ("Logistic regression Teacher", "tabular", "teacher"),
}
MAIN = "student_gatv2"
ABL = {  # ablation run -> label (all: GATv2 Student, seed 0, 0.5-Hz training, 3 x 1,000 steps)
    "abl_full": "Full (reduced budget)",
    "abl_noBelief": "$-$ belief inputs",
    "abl_noRegion": "$-$ region nodes",
    "abl_noTemporal": "$-$ temporal GRU ($K{=}1$)",
    "abl_noSound": "$-$ sound evidence in filter",
    "abl_noNeg": "$-$ negative information in filter",
    "abl_noEquip": "$-$ equipment features",
    "abl_noUtil": "$-$ utility (smoke/fire) features",
}
SIM_VARIANTS = ["value_only", "h5", "h10", "main", "move_gnn", "move_uncond", "duel_const", "init_true", "init_uniform", "no_bootstrap"]
SIM_LABEL = {"value_only": "Value net only ($H{=}0$)", "h5": "Rollout $H{=}5$ s", "h10": "Rollout $H{=}10$ s (selected)",
             "main": "Rollout $H{=}20$ s [design default]", "move_gnn": "$H{=}20$ s, GNN movement [A3]",
             "move_uncond": "$H{=}20$ s, unconditioned movement", "duel_const": "$H{=}20$ s, constant duel model",
             "init_true": "$H{=}20$ s, true enemy positions (oracle)", "init_uniform": "$H{=}20$ s, reach-uniform enemy init",
             "no_bootstrap": "Full rollout to round end"}

PAL = {"ally": "#2F5BC4", "enemy": "#D2404D", "third": "#2A9D8F", "fourth": "#C9A227", "neutral": "#7B8794", "ally_light": "#9DB4E0"}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ece(p, y, n_bins=15):
    order = np.argsort(p, kind="stable"); bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))


def reliability(p, y, n_bins=15):
    order = np.argsort(p, kind="stable"); bins = np.array_split(order, n_bins)
    return {"p_mean": [float(p[b].mean()) for b in bins], "y_mean": [float(y[b].mean()) for b in bins], "n": [int(len(b)) for b in bins]}


def logloss_vec(p, y, eps=1e-6):
    p = np.clip(p, eps, 1 - eps); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


class Boot:
    """Match-clustered bootstrap with shared resampling weights (W[b, g] = multiplicity of group g in replicate b)."""

    def __init__(self, groups, B, seed=0):
        self.ug, self.inv = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(seed)
        G = len(self.ug)
        self.W = np.zeros((B, G), np.float32)
        for b in range(B):
            np.add.at(self.W[b], rng.integers(0, G, G), 1.0)
        self.n = np.bincount(self.inv, minlength=G).astype(np.float64)

    def sums(self, v):
        return np.bincount(self.inv, weights=v, minlength=len(self.ug))

    def mean_ci(self, v):
        s = self.sums(v); reps = (self.W @ s) / (self.W @ self.n)
        return float(v.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), reps

    def delta(self, a, b):
        """mean(a) - mean(b) with CI and one-sided bootstrap p-values."""
        d = a - b
        m, lo, hi, reps = self.mean_ci(d)
        return {"delta": m, "ci95": [lo, hi], "p_lt0": float((np.sum(reps >= 0) + 1) / (len(reps) + 1)),
                "p_gt0": float((np.sum(reps <= 0) + 1) / (len(reps) + 1))}

    def ratio_ci(self, num, den):
        sn, sd = self.sums(num), self.sums(den)
        reps = (self.W @ sn) / np.maximum(self.W @ sd, 1e-12)
        return float(num.sum() / den.sum()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), reps


# ----------------------------------------------------------------------------------------------- data access
class Data:
    def __init__(self):
        self.rounds = np.load(os.path.join(PROC, "rounds.npy"))
        F = np.load(os.path.join(PROC, "frames.npy"), mmap_mode="r")
        self.F = F
        self.kills = np.load(os.path.join(PROC, "kills.npy"))
        z = np.load(os.path.join(RES, "wp", f"{MAIN}_s0", "preds_test.npz"))
        self.fr, self.vw, self.y = z["frame"], z["view"], z["y"].astype(np.float64)
        f_sub = np.asarray(F[self.fr])
        self.rid = f_sub[:, FCI["round_idx"]].astype(np.int64)
        self.sec = f_sub[:, FCI["seconds"]]
        self.planted = f_sub[:, FCI["bomb_planted"]] > 0
        self.demo = self.rounds[self.rid, RC["demo_idx"]]
        self.map = self.rounds[self.rid, RC["map_idx"]]
        self.nonkill = ~self._near_kill(self.fr)
        zv = np.load(os.path.join(RES, "wp", f"{MAIN}_s0", "preds_val.npz"))
        self.fr_v, self.vw_v, self.y_v = zv["frame"], zv["view"], zv["y"].astype(np.float64)
        self.demo_v = self.rounds[np.asarray(F[self.fr_v, FCI["round_idx"]]).astype(np.int64), RC["demo_idx"]]

    def _near_kill(self, fr):
        """Same definition as features.Store.near_kill: within +-4 frames (2 s) of a kill frame of the same round."""
        kf = self.kills[:, 1].astype(np.int64)
        N = len(self.F); mark = np.zeros(N, bool)
        rk = np.asarray(self.F[kf, FCI["round_idx"]]).astype(np.int64)
        for o in range(-4, 5):
            kk = np.clip(kf + o, 0, N - 1)
            same = np.asarray(self.F[kk, FCI["round_idx"]]).astype(np.int64) == rk
            mark[kk[same]] = True
        return mark[fr]

    def demo_of_frames(self, fr):
        return self.rounds[np.asarray(self.F[fr, FCI["round_idx"]]).astype(np.int64), RC["demo_idx"]]


def load_preds(run, split="test"):
    p = os.path.join(RES, "wp", run, f"preds_{split}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"frame": z["frame"], "view": z["view"], "p": sigmoid(z["logit"].astype(np.float64) / float(z["T"])),
            "y": z["y"].astype(np.float64), "T": float(z["T"])}


def metrics_full(p, y, nk):
    return {"brier": float(np.mean((p - y) ** 2)), "logloss": float(logloss_vec(p, y).mean()), "ece": ece(p, y),
            "auc": float(roc_auc_score(y, p)), "auc_nonkill": float(roc_auc_score(y[nk], p[nk])),
            "brier_nonkill": float(np.mean((p[nk] - y[nk]) ** 2)), "n": int(len(p))}


# ----------------------------------------------------------------------------------------------- analyses
def analyse_wp(D, boot, R):
    print("[wp] per-run metrics + paired bootstrap", flush=True)
    se_main = None
    per_run = {}
    for key in RUNS:
        for s in (0, 1, 2):
            run = f"{key}_s{s}"
            pr = load_preds(run)
            if pr is None:
                continue
            assert np.array_equal(pr["frame"], D.fr) and np.array_equal(pr["view"], D.vw), run
            m = metrics_full(pr["p"], D.y, D.nonkill)
            mj = json.load(open(os.path.join(RES, "wp", run, "metrics.json")))
            assert abs(mj["test_cal"]["brier"] - m["brier"]) < 2e-5, (run, mj["test_cal"]["brier"], m["brier"])
            se = (pr["p"] - D.y) ** 2
            m["brier_ci95"] = list(boot.mean_ci(se)[1:3])
            per_run[run] = {"m": m, "se": se.astype(np.float32), "ll": logloss_vec(pr["p"], D.y).astype(np.float32), "p": pr["p"].astype(np.float32)}
            if key == MAIN and s == 0:
                se_main = se
    # aggregate seeds
    summary = {}
    for key, (lab, fam, mode) in RUNS.items():
        runs = [r for r in per_run if r.rsplit("_s", 1)[0] == key]
        if not runs:
            continue
        cell = {}
        for met in ("brier", "logloss", "ece", "auc", "auc_nonkill", "brier_nonkill"):
            v = np.array([per_run[r]["m"][met] for r in runs])
            cell[met] = {"mean": float(v.mean()), "std": float(v.std(ddof=STD_DDOF)) if len(v) > 1 else None, "n_seeds": len(v),
                         "per_seed": {r: float(per_run[r]["m"][met]) for r in runs}}
        cell["label"], cell["family"], cell["mode"] = lab, fam, mode
        # paired comparison of seed 0 against the final Student seed 0 (Students) / HGT Teacher (Teachers)
        ref = f"{MAIN}_s0" if mode == "student" else "teacher_hgt_s0"
        r0 = f"{key}_s0"
        if r0 != ref and r0 in per_run:
            cell["dBrier_vs_ref_s0"] = boot.delta(per_run[r0]["se"].astype(np.float64), per_run[ref]["se"].astype(np.float64))
            cell["dBrier_vs_ref_s0"]["ref"] = ref
            cell["dLogloss_vs_ref_s0"] = boot.delta(per_run[r0]["ll"].astype(np.float64), per_run[ref]["ll"].astype(np.float64))
        summary[key] = cell
    R["wp_summary"] = summary
    R["wp_test_n"] = {"samples": int(len(D.y)), "matches": int(len(np.unique(D.demo))), "rounds": int(len(np.unique(D.rid))),
                      "nonkill_share": float(D.nonkill.mean())}
    # information gap: Teacher vs final Student, by seed 0
    R["information_gap"] = boot.delta(per_run[f"{MAIN}_s0"]["se"].astype(np.float64), per_run["teacher_hgt_s0"]["se"].astype(np.float64))
    R["information_gap"]["note"] = "Brier(final Student s0) - Brier(HGT Teacher s0) on identical test samples"
    # by time bucket / by map for selected runs
    sel = [f"{MAIN}_s0", "settransformer_student_s0", "tab_xgb_student_s0", "tab_logreg_student_s0", "teacher_hgt_s0"]
    tb = np.where(D.planted, 4, np.digitize(D.sec, [20.0, 40.0, 60.0]))
    tb_names = ["0-20 s", "20-40 s", "40-60 s", ">60 s (no plant)", "post-plant"]
    R["wp_by_time"] = {"buckets": tb_names, "n": [int((tb == k).sum()) for k in range(5)], "runs": {}}
    R["wp_by_map"] = {"maps": [], "n": [], "runs": {}}
    test_maps = [int(m) for m in np.unique(D.map)]
    R["wp_by_map"]["maps"] = [MAPS[m] for m in test_maps]; R["wp_by_map"]["n"] = [int((D.map == m).sum()) for m in test_maps]
    for r in sel:
        p = per_run[r]["p"].astype(np.float64)
        R["wp_by_time"]["runs"][r] = {"brier": [float(per_run[r]["se"][tb == k].mean()) for k in range(5)],
                                      "auc": [float(roc_auc_score(D.y[tb == k], p[tb == k])) for k in range(5)]}
        R["wp_by_map"]["runs"][r] = {"brier": [float(per_run[r]["se"][D.map == m].mean()) for m in test_maps]}
    # per-map paired delta final Student vs Set Transformer
    R["wp_by_map"]["delta_main_vs_settransformer"] = []
    for m in test_maps:
        msk = D.map == m
        bm = Boot(D.demo[msk], 1000, seed=m)
        R["wp_by_map"]["delta_main_vs_settransformer"].append(
            bm.delta(per_run[f"{MAIN}_s0"]["se"][msk].astype(np.float64), per_run["settransformer_student_s0"]["se"][msk].astype(np.float64)))
    # reliability curves
    R["reliability_wp"] = {r: reliability(per_run[r]["p"].astype(np.float64), D.y) for r in sel}
    R["_per_run"] = per_run   # internal (dropped before writing)
    return per_run


def analyse_val_decisions(D, R, B):
    """Re-derive the pre-registered validation decisions (C1-val, KD-val) from the saved validation predictions."""
    bv = Boot(D.demo_v, B, seed=11)
    out = {}
    pairs = [("C1_val_hgt_kd", "student_kd_hgt_s0", "settransformer_student_s0"),
             ("C1_val_gatv2_kd", "student_kd_gatv2_s0", "settransformer_student_s0"),
             ("KD_val_mu0.1", "student_kd_gatv2_s0", "student_gatv2_s0"),
             ("KD_val_mu0", "student_kdmu0_gatv2_s0", "student_gatv2_s0"),
             ("C1_val_hgt_direct", "student_hgt_s0", "settransformer_student_s0")]
    for name, a, b in pairs:
        pa, pb = load_preds(a, "val"), load_preds(b, "val")
        assert np.array_equal(pa["frame"], D.fr_v) and np.array_equal(pb["frame"], D.fr_v)
        d = bv.delta((pa["p"] - D.y_v) ** 2, (pb["p"] - D.y_v) ** 2)
        d.update({"a": a, "b": b, "brier_a": float(np.mean((pa["p"] - D.y_v) ** 2)), "brier_b": float(np.mean((pb["p"] - D.y_v) ** 2))})
        out[name] = d
    R["val_decisions"] = out


def analyse_ablation(D, boot, per_run, R):
    print("[ablation]", flush=True)
    out = {}
    full = load_preds("abl_full_s0")
    se_full = (full["p"] - D.y) ** 2
    for key, lab in ABL.items():
        run = f"{key}_s0"
        pr = load_preds(run)
        if pr is not None:
            assert np.array_equal(pr["frame"], D.fr)
            se = (pr["p"] - D.y) ** 2
            cell = {"label": lab, "brier": float(se.mean()), "auc": float(roc_auc_score(D.y, pr["p"])), "ece": ece(pr["p"], D.y),
                    "auc_nonkill": float(roc_auc_score(D.y[D.nonkill], pr["p"][D.nonkill])), "n_seeds": 1, "eval": "full test"}
            if key != "abl_full":
                cell["dBrier_vs_full"] = boot.delta(se, se_full)
            out[key] = cell
            continue
        sub = os.path.join(RES, "wp", f"{run}_cpusub", "preds_test.npz")
        if os.path.exists(sub):   # trained on the GPU, test pass finished on CPU on every k-th test sample
            z = np.load(sub); mj = json.load(open(os.path.join(RES, "wp", f"{run}_cpusub", "metrics.json")))
            k = int(mj["k_test"]); sl = slice(None, None, k)
            assert np.array_equal(z["frame"], D.fr[sl]) and np.array_equal(z["view"], D.vw[sl])
            p = sigmoid(z["logit"].astype(np.float64) / float(z["T"])); y = D.y[sl]
            se = (p - y) ** 2
            bsub = Boot(D.demo[sl], boot.W.shape[0], seed=7)
            cell = {"label": lab, "brier": float(se.mean()), "auc": float(roc_auc_score(y, p)), "ece": ece(p, y), "n_seeds": 1,
                    "eval": f"every {k}-th test sample (n = {len(y)}); full model on the same samples: Brier {float(se_full[sl].mean()):.4f}",
                    "brier_full_same_subset": float(se_full[sl].mean()), "dBrier_vs_full": bsub.delta(se, se_full[sl])}
            out[key] = cell
        else:
            out[key] = {"label": lab, "missing": True, "note": "trained on GPU but not evaluated (step ended); see findings.md"}
    out["abl_GCN"] = {"label": "GCN encoder (reduced budget)", "missing": True, "note": "not trained (GPU step ended)"}
    R["ablation"] = out


def analyse_belief(R):
    print("[belief]", flush=True)
    out = {}
    for v in ("hmm", "hmm_nosound", "hmm_noneg", "neural"):
        j = json.load(open(os.path.join(RES, f"belief_{v}", "metrics.json")))["split2"]
        out[v] = {k: j[k] for k in ("filter", "reach_uniform", "time_prior", "last_seen", "C3")}
    jt = json.load(open(os.path.join(RES, "belief_neural_train", "metrics.json")))
    out["neural_vs_hmm_val"] = jt["val"]
    R["belief"] = out


def analyse_sim(D, R, B):
    print("[simulator]", flush=True)
    lr = load_preds("tab_logreg_student_s0")
    key = {(int(f), int(v)): i for i, (f, v) in enumerate(zip(lr["frame"], lr["view"]))}
    out = {}
    base = None
    for v in SIM_VARIANTS:
        rows = [json.loads(l) for l in open(os.path.join(RES, "sim", v, "states.jsonl"))]
        fr = np.array([r["frame"] for r in rows]); vw = np.array([r["view"] for r in rows])
        p = np.clip(np.array([r["p_sim"] for r in rows], float), 0, 1); y = np.array([r["y"] for r in rows], float)
        if base is None:
            base = (fr, vw); idx = np.array([key[(int(a), int(b))] for a, b in zip(fr, vw)])
            p_lr = lr["p"][idx]; demo = D.demo_of_frames(fr); bs = Boot(demo, B, seed=3)
            sec = np.array([r["sec"] for r in rows])
        assert np.array_equal(fr, base[0]) and np.array_equal(vw, base[1])
        se = (p - y) ** 2
        cell = {"label": SIM_LABEL[v], "brier": float(se.mean()), "brier_ci95": list(bs.mean_ci(se)[1:3]),
                "auc": float(roc_auc_score(y, p)), "ece": ece(p, y), "logloss": float(logloss_vec(p, y).mean()),
                "dBrier_vs_logreg": bs.delta(se, (p_lr - y) ** 2), "reliability": reliability(p, y, 10),
                "query_seconds_median": float(np.median([r.get("query_seconds", np.nan) for r in rows]))}
        out[v] = cell
    out["_logreg"] = {"brier": float(np.mean((p_lr - y) ** 2)), "auc": float(roc_auc_score(y, p_lr)), "ece": ece(p_lr, y), "reliability": reliability(p_lr, y, 10)}
    out["_n_states"] = int(len(y)); out["_n_matches"] = int(len(np.unique(demo)))
    fid = json.load(open(os.path.join(RES, "sim", "fidelity", "metrics.json")))
    out["_fidelity"] = fid
    R["simulator"] = out


def analyse_tactics(D, R, B):
    print("[tactics]", flush=True)
    from build_dataset import MAPS as _M  # noqa
    out = {}
    for side in ("T", "CT"):
        rows = [json.loads(l) for l in open(os.path.join(RES, "sim", f"tactics_{side}", "rounds.jsonl"))]
        seen = set(); rr = []
        for r in rows:   # tactic rows are append-only and unique per round
            if r["round"] in seen:
                continue
            seen.add(r["round"]); rr.append(r)
        wp = [np.array(r["wp"]) for r in rr]; cv = [np.array(r["cvar10"]) for r in rr]
        y = np.array([r["y"] for r in rr], float); demo = np.array([r["demo"] for r in rr]); act = np.array([r["actual"] for r in rr])
        sgn = 1 if side == "T" else -1
        ahead = np.array([r["score_diff_t"] * sgn > 0 for r in rr])
        rec = np.array([int(np.argmax(c if a else w)) for w, c, a in zip(wp, cv, ahead)])
        agree = (rec == act).astype(float)
        wp_act = np.array([w[a] for w, a in zip(wp, act)]); wp_rec = np.array([w[k] for w, k in zip(wp, rec)])
        cv_act = np.array([c[a] for c, a in zip(cv, act)]); cv_rec = np.array([c[k] for c, k in zip(cv, rec)])
        spread = np.array([w.max() - w.min() for w in wp])
        bs = Boot(demo, B, seed=5)
        # win-rate difference agree - disagree (ratio estimators, match-clustered)
        wa = bs.ratio_ci(y * agree, agree); wd = bs.ratio_ci(y * (1 - agree), 1 - agree)
        diff_reps = wa[3] - wd[3]
        diff = {"delta": wa[0] - wd[0], "ci95": [float(np.percentile(diff_reps, 2.5)), float(np.percentile(diff_reps, 97.5))],
                "p_gt0": float((np.sum(diff_reps <= 0) + 1) / (len(diff_reps) + 1))}
        # stratified by (own buy, enemy buy) -> Mantel-Haenszel-style weighted difference
        own_buy = np.array([r["t_buy"] if side == "T" else r["ct_buy"] for r in rr]); en_buy = np.array([r["ct_buy"] if side == "T" else r["t_buy"] for r in rr])
        strata = own_buy * 4 + en_buy
        num = 0.0; den = 0.0
        for s_ in np.unique(strata):
            m = strata == s_
            a1, a0 = agree[m] == 1, agree[m] == 0
            if a1.sum() == 0 or a0.sum() == 0:
                continue
            w_ = a1.sum() * a0.sum() / m.sum()
            num += w_ * (y[m][a1].mean() - y[m][a0].mean()); den += w_
        strat = num / den if den > 0 else None
        # dose-response: predicted advantage of the recommended over the executed tactic
        gap = wp_rec - wp_act
        q = np.quantile(gap[agree == 0], [0, 1 / 3, 2 / 3, 1]) if (agree == 0).sum() > 3 else None
        dose = []; reps_d = []
        if q is not None:
            for k in range(3):
                m = ((agree == 0) & (np.digitize(gap, q[1:3]) == k)).astype(float)   # each disagreeing round in exactly one tercile
                rr_ = bs.ratio_ci(y * m, m); reps_d.append(rr_[3])
                dose.append({"gap_lo": float(q[k]), "gap_hi": float(q[k + 1]), "n": int(m.sum()), "winrate": rr_[0], "ci95": [rr_[1], rr_[2]]})
            dd = reps_d[0] - reps_d[2]
            dose_diff = {"delta": dose[0]["winrate"] - dose[2]["winrate"], "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                         "p_gt0": float((np.sum(dd <= 0) + 1) / (len(dd) + 1)),
                         "note": "win rate in the lowest minus the highest tercile of predicted advantage (recommended - executed), disagreeing rounds"}
        # how informative are the simulated WPs of the executed tactic about the outcome?
        auc_act = float(roc_auc_score(y, wp_act)); brier_act = float(np.mean((wp_act - y) ** 2))
        out[side] = {"n_rounds": len(rr), "n_matches": int(len(np.unique(demo))), "n_tactics": int(len(wp[0])),
                     "agree_rate": float(agree.mean()), "winrate_agree": wa[0], "winrate_agree_ci95": [wa[1], wa[2]],
                     "winrate_disagree": wd[0], "winrate_disagree_ci95": [wd[1], wd[2]], "winrate_diff": diff,
                     "winrate_diff_buy_stratified": strat,
                     "dWP_rec_minus_actual": {"mean": float(gap.mean()), "ci95": list(bs.mean_ci(gap)[1:3])},
                     "dCVaR_rec_minus_actual": {"mean": float((cv_rec - cv_act).mean()), "ci95": list(bs.mean_ci(cv_rec - cv_act)[1:3])},
                     "cvar10_actual_mean": float(cv_act.mean()), "wp_actual_mean": float(wp_act.mean()),
                     "tactic_wp_spread_mean": float(spread.mean()), "dose_response_disagree": dose, "dose_low_minus_high": dose_diff if q is not None else None,
                     "wp_actual_auc": auc_act, "wp_actual_brier": brier_act,
                     "risk_rule": "argmax CVaR10% when ahead on score, argmax mean WP otherwise",
                     "actual_tactic_share": np.bincount(act, minlength=len(wp[0])).tolist(),
                     "recommended_share": np.bincount(rec, minlength=len(wp[0])).tolist()}
        out[side]["_wp"] = np.array(wp); out[side]["_y"] = y; out[side]["_act"] = act; out[side]["_rec"] = rec; out[side]["_map"] = [r["map"] for r in rr]
    out["horizon_s"] = float(open(os.path.join(RES, "tactic_horizon.txt")).read().strip())
    R["tactics"] = out


def analyse_tools(D, R, B):
    print("[tools]", flush=True)
    out = {}
    lat = json.load(open(os.path.join(RES, "eval", "latency", "metrics.json"))); out["latency"] = lat
    ev = np.load(os.path.join(RES, "eval", "turning", "events.npz"))["events"]     # frame, view, dWP, near_kill, y, round
    nk = ev[:, 3] == 0; agree = (np.sign(ev[:, 2]) == np.where(ev[:, 4] == 1, 1, -1)).astype(float)
    demo = D.rounds[ev[:, 5].astype(np.int64), RC["demo_idx"]]
    bs = Boot(demo, B, seed=9)
    out["turning"] = {"n_events": int(len(ev)), "n_rounds": int(len(np.unique(ev[:, 5]))),
                      "nonkill_share": list(bs.mean_ci(nk.astype(float))[:3]),
                      "nonkill_agreement": list(bs.ratio_ci(agree * nk, nk.astype(float))[:3]),
                      "kill_agreement": list(bs.ratio_ci(agree * (~nk), (~nk).astype(float))[:3]),
                      "abs_dWP_nonkill_mean": float(np.abs(ev[nk, 2]).mean()), "abs_dWP_kill_mean": float(np.abs(ev[~nk, 2]).mean()),
                      "nonkill_events_per_round": float(nk.sum() / len(np.unique(ev[:, 5])))}
    # agreement as a function of |dWP| for non-kill events
    edges = [0.03, 0.05, 0.08, 1.0]; ab = np.abs(ev[:, 2]); rows = []
    for k in range(3):
        for kind, msk in (("nonkill", nk), ("kill", ~nk)):
            m = msk & (ab >= edges[k]) & (ab < edges[k + 1])
            rows.append({"kind": kind, "lo": edges[k], "hi": edges[k + 1], "n": int(m.sum()), "agreement": float(agree[m].mean()) if m.any() else None})
    out["turning"]["by_magnitude"] = rows
    at = np.load(os.path.join(RES, "eval", "attribution", "attr.npz"))
    aj = json.load(open(os.path.join(RES, "eval", "attribution", "metrics.json")))
    d_at = D.demo_of_frames(at["frames"][:, 0]); ba = Boot(d_at, B, seed=10)
    fd = at["fid_top"].astype(float) - at["fid_rand"].astype(float)
    out["attribution"] = {"fidelity_plus": list(ba.mean_ci(fd)[:3]), "top3_mean_abs_dp": float(at["fid_top"].mean()),
                          "random3_mean_abs_dp": float(at["fid_rand"].mean()), "frac_top_gt_random": float((at["fid_top"] > at["fid_rand"]).mean()),
                          "n_frames": int(len(fd)), "smoke_check": aj["smoke_check"]}
    out["attribution"]["_fid"] = (at["fid_top"].astype(float), at["fid_rand"].astype(float))
    out["attribution"]["_smoke"] = (at["smoke_act"].astype(float), at["smoke_cf"].astype(float))
    rows = [json.loads(l) for l in open(os.path.join(RES, "eval", "pos_cvar", "frames.jsonl"))]
    pos, died, dem = [], [], []
    for r in rows:
        dm = int(D.demo_of_frames(np.array([r["frame"]]))[0])
        for k in range(5):
            if r["alive"][k]:
                pos.append(r["pos"][k]); died.append(float(r["died5s"][k])); dem.append(dm)
    pos, died, dem = np.array(pos), np.array(died), np.array(dem)
    qs = np.quantile(pos, [0.25, 0.5, 0.75]); qi = np.digitize(pos, qs)
    bp = Boot(dem, B, seed=12)
    quart = []
    for k in range(4):
        m = (qi == k).astype(float); r_ = bp.ratio_ci(died * m, m)
        quart.append({"quartile": k + 1, "n": int(m.sum()), "death_rate_5s": r_[0], "ci95": [r_[1], r_[2]]})
    d14 = bp.ratio_ci(died * (qi == 0), (qi == 0).astype(float))[3] - bp.ratio_ci(died * (qi == 3), (qi == 3).astype(float))[3]
    pj = json.load(open(os.path.join(RES, "eval", "pos_cvar", "metrics.json")))
    out["pos"] = {"quartiles": quart, "q1_minus_q4": {"delta": quart[0]["death_rate_5s"] - quart[3]["death_rate_5s"],
                                                       "ci95": [float(np.percentile(d14, 2.5)), float(np.percentile(d14, 97.5))]},
                  "auc_neg_pos_death5s": pj["auc_neg_pos_predicts_death5s"], "teacher_student_mae": pj["teacher_student_consistency_mae"],
                  "cvar10_mean": pj["cvar10_mean"], "n_player_frames": int(len(pos)), "pos_quartile_edges": qs.tolist(),
                  "share_pos_zero": float(np.mean(pos == 0))}
    R["tools"] = out


# ----------------------------------------------------------------------------------------------- tables
def fmt(x, d=4):
    return "--" if x is None else f"{x:.{d}f}"


def fmt_ms(cell, d=4):
    if cell["n_seeds"] > 1:
        return f"{cell['mean']:.{d}f} $\\pm$ {cell['std']:.{d}f}"
    return f"{cell['mean']:.{d}f}"


def fmt_ci(dct, d=4, scale=1.0):
    return f"{dct['delta'] * scale:+.{d}f} [{dct['ci95'][0] * scale:+.{d}f}, {dct['ci95'][1] * scale:+.{d}f}]"


def write_table(manifest, tid, fname, body, caption, display, n_seeds, sources, extra_comment=""):
    os.makedirs(TAB, exist_ok=True)
    tex = (f"% generated by analysis/analyze.py -- do not edit by hand\n{extra_comment}"
           f"\\begin{{table*}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{tid}}}\n\\footnotesize\n{body}\n\\end{{table*}}\n")
    path = os.path.join(TAB, fname)
    with open(path, "w") as fh:
        fh.write(tex)
    e = {"id": tid, "path": fname, "sha256": hashlib.sha256(tex.encode()).hexdigest(), "generator": "analysis/analyze.py",
         "data_sources": sources, "display": display, "n_seeds": n_seeds}
    if display == "mean_std":
        e["std_ddof"] = STD_DDOF
    manifest["tables"].append(e)


def make_tables(R):
    print("[tables]", flush=True)
    man = {"schema_version": 1, "tables": []}
    S = R["wp_summary"]
    # Table: win-probability comparison
    order_s = ["student_gatv2", "student_kd_gatv2", "student_kdmu0_gatv2", "gcn_student", "player_gat_student", "student_kd_hgt", "student_hgt",
               "settransformer_student", "deepsets_student", "mlp_student", "tab_lgbm_graph_student", "tab_xgb_student", "tab_lgbm_student", "tab_logreg_student"]
    order_t = ["teacher_hgt", "tab_lgbm_teacher", "tab_lgbm_graph_teacher", "tab_xgb_teacher", "tab_logreg_teacher"]
    best = {met: min(S[k][met]["mean"] for k in order_s if k in S) for met in ("brier", "logloss")}
    best.update({met: max(S[k][met]["mean"] for k in order_s if k in S) for met in ("auc", "auc_nonkill")})
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             "Model & Seeds & Brier $\\downarrow$ & Log-loss $\\downarrow$ & ECE $\\downarrow$ & AUC $\\uparrow$ & Non-kill AUC $\\uparrow$ & $\\Delta$Brier vs.\\ reference [95\\% CI] \\\\", "\\midrule",
             "\\multicolumn{8}{l}{\\emph{Student (own-team-visible inputs; reference = GATv2 Student, seed 0)}} \\\\"]

    def row(k, best_on):
        c = S[k]
        tol = {"brier": 5e-5, "logloss": 5e-5, "auc": 5e-4, "auc_nonkill": 5e-4}   # ties at the displayed precision are bolded too

        def b(met, s):
            return f"\\textbf{{{s}}}" if (best_on and abs(c[met]["mean"] - best[met]) < tol[met]) else s
        d = fmt_ci(c["dBrier_vs_ref_s0"]) if "dBrier_vs_ref_s0" in c else "reference"
        return (f"{c['label']} & {c['brier']['n_seeds']} & {b('brier', fmt_ms(c['brier']))} & {b('logloss', fmt_ms(c['logloss']))} & {fmt_ms(c['ece'])} & "
                f"{b('auc', fmt_ms(c['auc'], 3))} & {b('auc_nonkill', fmt_ms(c['auc_nonkill'], 3))} & {d} \\\\")
    for k in order_s:
        if k in S:
            lines.append(row(k, True))
    lines += ["\\midrule", "\\multicolumn{8}{l}{\\emph{Teacher (full information; reference = HGT Teacher, seed 0)}} \\\\"]
    for k in order_t:
        if k in S:
            lines.append(row(k, False))
    lines += ["\\bottomrule", "\\end{tabular}"]
    n = R["wp_test_n"]
    cap = (f"Round win-probability prediction on the test split ({n['matches']} matches, {n['rounds']:,} rounds, {n['samples']:,} 2-Hz samples, both team views), "
           "after temperature scaling on validation. Rows with three seeds show mean $\\pm$ std over seeds (ddof = 0); other rows are single runs. "
           "$\\Delta$Brier compares seed 0 with the reference on identical samples; brackets give 95\\% match-clustered bootstrap intervals. "
           "Bold marks the best Student value per column. [A$k$] marks components of the original pipeline.")
    write_table(man, "tab:wp", "table_wp_main.tex", "\n".join(lines), cap, "mean_ci", 3, ["results/wp/*/preds_test.npz", "analysis/results.json"],
                "% qa-allow-mixed-statistics: three-seed rows show mean +/- std, single-run rows show the single value\n")
    # Table: ablations
    A = R["ablation"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Variant (GATv2 Student, seed 0, reduced budget) & Brier & AUC & ECE & $\\Delta$Brier vs.\\ full [95\\% CI] \\\\", "\\midrule"]
    for k in list(ABL) + ["abl_GCN"]:
        c = A.get(k)
        if c is None or c.get("missing"):
            lines.append(f"{(c or {}).get('label', k)} & \\multicolumn{{4}}{{c}}{{not run (GPU time)}} \\\\")
            continue
        d = "reference" if k == "abl_full" else fmt_ci(c["dBrier_vs_full"]) + ("$^\\dagger$" if c["eval"] != "full test" else "")
        lines.append(f"{c['label']} & {c['brier']:.4f} & {c['auc']:.3f} & {c['ece']:.4f} & {d} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    cap = ("Single-factor ablations of the final Student (seed 0; 0.5-Hz training samples, 3 $\\times$ 1,000 steps, i.e.\\ a smaller budget than the final models). "
           "Single runs; brackets give 95\\% match-clustered bootstrap intervals of the paired Brier difference on identical test samples. "
           "$^\\dagger$Evaluated on every 10th test sample on CPU (the GPU step ended before its test pass); the difference uses the full model on the same samples.")
    write_table(man, "tab:ablation", "table_ablation.tex", "\n".join(lines), cap, "raw", 1, ["results/wp/abl_*/preds_test.npz", "analysis/results.json"])
    # Table: belief
    Bf = R["belief"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Enemy-position estimate & Top-1 & Top-3 & Top-5 & Log-likelihood \\\\", "\\midrule"]
    rows_b = [("HMM belief filter (final)", Bf["hmm"]["filter"]), ("Neural graph-diffusion filter [A3]", Bf["neural"]["filter"]),
              ("HMM filter without sound evidence", Bf["hmm_nosound"]["filter"]), ("HMM filter without negative information", Bf["hmm_noneg"]["filter"]),
              ("Time-conditioned occupancy prior", Bf["hmm"]["time_prior"]), ("Last-seen region", Bf["hmm"]["last_seen"]),
              ("Reachability-uniform", Bf["hmm"]["reach_uniform"])]
    bt3 = max(r[1]["top3"] for r in rows_b); bll = max(r[1]["loglik"] for r in rows_b); bt1 = max(r[1]["top1"] for r in rows_b); bt5 = max(r[1]["top5"] for r in rows_b)
    bb = lambda v, b_, d: f"\\textbf{{{v:.{d}f}}}" if abs(v - b_) < 1e-9 else f"{v:.{d}f}"
    for lab, m in rows_b:
        lines.append(f"{lab} & {bb(m['top1'], bt1, 3)} & {bb(m['top3'], bt3, 3)} & {bb(m['top5'], bt5, 3)} & {bb(m['loglik'], bll, 2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    c3 = Bf["hmm"]["C3"]
    cap = (f"Hidden-enemy localisation on the test split ({Bf['hmm']['filter']['n']:,} hidden enemy-frames, 53--57 regions per map). Top-$k$ = share of hidden enemies whose true region is among the "
           f"$k$ most probable regions. HMM vs.\\ reachability-uniform Top-3: $\\Delta$ = {c3['delta_top3']:.3f}, 95\\% round-clustered CI [{c3['ci95'][0]:.3f}, {c3['ci95'][1]:.3f}], one-sided $p$ = {c3['p_one_sided']:.4f}. "
           "Single filter runs (deterministic). [A3] marks the original pipeline's kernel.")
    write_table(man, "tab:belief", "table_belief.tex", "\n".join(lines), cap, "raw", 1, ["results/belief_*/metrics.json"])
    # Table: simulator
    Sm = R["simulator"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Simulator variant & Brier [95\\% CI] & AUC & ECE & $\\Delta$Brier vs.\\ logistic [95\\% CI] \\\\", "\\midrule"]
    for v in SIM_VARIANTS:
        c = Sm[v]
        lines.append(f"{c['label']} & {c['brier']:.4f} [{c['brier_ci95'][0]:.4f}, {c['brier_ci95'][1]:.4f}] & {c['auc']:.3f} & {c['ece']:.4f} & {fmt_ci(c['dBrier_vs_logreg'])} \\\\")
    lines.append(f"Logistic regression (survival, economy, time, bomb) & {Sm['_logreg']['brier']:.4f} & {Sm['_logreg']['auc']:.3f} & {Sm['_logreg']['ece']:.4f} & reference \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    cap = (f"Calibration of the multi-agent Monte-Carlo simulator on {Sm['_n_states']:,} test states ({Sm['_n_matches']} matches; 256 rollouts per state; "
           "enemy positions sampled from the own-team belief unless stated). Brackets give 95\\% match-clustered bootstrap intervals. "
           "Single simulator runs per variant.")
    write_table(man, "tab:sim", "table_simulator.tex", "\n".join(lines), cap, "raw", 1, ["results/sim/*/states.jsonl", "results/wp/tab_logreg_student_s0/preds_test.npz"])
    # Table: tactic value + tools
    Tc = R["tactics"]; To = R["tools"]
    pct = lambda v: f"{100 * v:.1f}"
    lines = ["\\begin{tabular}{lcc}", "\\toprule", "Quantity & T side & CT side \\\\", "\\midrule",
             f"Test rounds (matches) & {Tc['T']['n_rounds']} ({Tc['T']['n_matches']}) & {Tc['CT']['n_rounds']} ({Tc['CT']['n_matches']}) \\\\",
             f"Candidate tactics per round & {Tc['T']['n_tactics']} executes & {Tc['CT']['n_tactics']} setups \\\\",
             f"Executed tactic = recommendation (\\%) & {pct(Tc['T']['agree_rate'])} & {pct(Tc['CT']['agree_rate'])} \\\\"]
    for lab, k in (("Win rate when executed = recommended (\\%)", "winrate_agree"), ("Win rate otherwise (\\%)", "winrate_disagree")):
        lines.append(f"{lab} & {pct(Tc['T'][k])} [{pct(Tc['T'][k + '_ci95'][0])}, {pct(Tc['T'][k + '_ci95'][1])}] & {pct(Tc['CT'][k])} [{pct(Tc['CT'][k + '_ci95'][0])}, {pct(Tc['CT'][k + '_ci95'][1])}] \\\\")
    lines.append(f"Difference (pp) & {fmt_ci(Tc['T']['winrate_diff'], 1, 100)} & {fmt_ci(Tc['CT']['winrate_diff'], 1, 100)} \\\\")
    lines.append(f"Buy-stratified difference (pp) & {100 * Tc['T']['winrate_diff_buy_stratified']:+.1f} & {100 * Tc['CT']['winrate_diff_buy_stratified']:+.1f} \\\\")
    lines.append(f"Counterfactual $\\Delta$WP, recommended $-$ executed & {Tc['T']['dWP_rec_minus_actual']['mean']:+.4f} & {Tc['CT']['dWP_rec_minus_actual']['mean']:+.4f} \\\\")
    lines.append(f"Counterfactual $\\Delta$CVaR$_{{10\\%}}$, recommended $-$ executed & {Tc['T']['dCVaR_rec_minus_actual']['mean']:+.4f} & {Tc['CT']['dCVaR_rec_minus_actual']['mean']:+.4f} \\\\")
    lines.append(f"Mean spread of tactic WPs (max $-$ min) & {Tc['T']['tactic_wp_spread_mean']:.4f} & {Tc['CT']['tactic_wp_spread_mean']:.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    cap = (f"Value of simulator-based tactic recommendations at freeze end of randomly drawn test rounds (horizon {Tc['horizon_s']:.0f} s, 16 belief configurations $\\times$ 16 rollouts per tactic). "
           "Executed tactics are the nearest occupancy cluster of the real round. Recommendation rule: highest CVaR$_{10\\%}$ when ahead on score, highest mean win probability otherwise. "
           "Brackets give 95\\% match-clustered bootstrap intervals; single simulator run.")
    write_table(man, "tab:tactics", "table_tactics.tex", "\n".join(lines), cap, "raw", 1, ["results/sim/tactics_*/rounds.jsonl"])
    L = To["latency"]; tu = To["turning"]; at = To["attribution"]; po = To["pos"]
    lines = ["\\begin{tabular}{ll}", "\\toprule", "Tool quantity (test split) & Value [95\\% CI] \\\\", "\\midrule",
             f"Real-time query latency, CPU 2 threads: median / p95 (ms) & {L['total']['median_ms']:.1f} / {L['total']['p95_ms']:.1f} \\\\",
             f"\\quad belief step / Student forward / attribution, p95 (ms) & {L['belief_step']['p95_ms']:.1f} / {L['student_forward']['p95_ms']:.1f} / {L['attribution']['p95_ms']:.1f} \\\\",
             f"Turning points ($|\\Delta$WP$|\\geq 0.03$ in 1 s) per round, non-kill & {tu['nonkill_events_per_round']:.1f} \\\\",
             f"Share of turning points without a kill (\\%) & {pct(tu['nonkill_share'][0])} [{pct(tu['nonkill_share'][1])}, {pct(tu['nonkill_share'][2])}] \\\\",
             f"Direction agrees with round outcome, non-kill (\\%) & {pct(tu['nonkill_agreement'][0])} [{pct(tu['nonkill_agreement'][1])}, {pct(tu['nonkill_agreement'][2])}] \\\\",
             f"Direction agrees with round outcome, kill (\\%) & {pct(tu['kill_agreement'][0])} [{pct(tu['kill_agreement'][1])}, {pct(tu['kill_agreement'][2])}] \\\\",
             f"Attribution Fidelity$^+$ (top-3 minus random-3 $|\\Delta$WP$|$) & {at['fidelity_plus'][0]:.4f} [{at['fidelity_plus'][1]:.4f}, {at['fidelity_plus'][2]:.4f}] \\\\",
             f"Top-3 regions move WP more than random-3 (\\% of frames) & {pct(at['frac_top_gt_random'])} \\\\",
             f"Smoke check: Spearman(model $\\Delta$V, observed $\\Delta$V), {at['smoke_check']['n_events']:,} smokes & {at['smoke_check']['spearman']:.2f} \\\\",
             f"5-s death rate, lowest vs.\\ highest POS quartile (\\%) & {pct(po['quartiles'][0]['death_rate_5s'])} vs.\\ {pct(po['quartiles'][3]['death_rate_5s'])} \\\\",
             f"\\quad difference (pp) & {fmt_ci(po['q1_minus_q4'], 1, 100)} \\\\",
             f"AUC of $-$POS for death within 5 s & {po['auc_neg_pos_death5s']:.3f} \\\\",
             "\\bottomrule", "\\end{tabular}"]
    cap = ("Coaching-tool diagnostics of the final Student (seed 0). Brackets give 95\\% match-clustered bootstrap intervals; single run. "
           "POS = position-optimality score (win-probability loss of the current region versus the best reachable region within 2.5 s).")
    write_table(man, "tab:tools", "table_tools.tex", "\n".join(lines), cap, "raw", 1, ["results/eval/*", "analysis/results.json"])
    # Table: pre-registered pipeline decisions (attachment component -> criterion -> outcome)
    V = R["val_decisions"]; Cj = json.load(open(os.path.join(RES, "criteria.json")))
    lines = ["\\begin{tabular}{p{4.2cm}p{4.6cm}p{5.2cm}l}", "\\toprule", "Original component & Pre-registered check (split) & Measured & Outcome \\\\", "\\midrule",
             f"A3 neural graph-diffusion belief kernel & Top-3 and log-lik.\\ both better than HMM (val) & Top-3 {Bf['neural_vs_hmm_val']['neural']['top3']:.3f} vs.\\ {Bf['neural_vs_hmm_val']['hmm']['top3']:.3f}; log-lik.\\ {Bf['neural_vs_hmm_val']['neural']['loglik']:.3f} vs.\\ {Bf['neural_vs_hmm_val']['hmm']['loglik']:.3f} & HMM kept \\\\",
             f"A1 HGT region--player Student (+KD) & C1: Brier below best non-graph Student, CI upper $<0$ (val) & $\\Delta$ {fmt_ci(V['C1_val_hgt_kd'])} & replaced by GATv2 \\\\",
             f"GATv2 Student (+KD), alternative 1 & C1 (val) & $\\Delta$ {fmt_ci(V['C1_val_gatv2_kd'])} & accepted \\\\",
             f"A5 Teacher$\\to$Student distillation ($\\mu{{=}}0.1$) & Significant gain over direct Student (val) & $\\Delta$ {fmt_ci(V['KD_val_mu0.1'])} & not adopted \\\\",
             f"Distillation without hidden-state term ($\\mu{{=}}0$) & Same (val) & $\\Delta$ {fmt_ci(V['KD_val_mu0'])} & direct Student \\\\",
             f"Calibration & C2: ECE $<0.03$ (test) & {Cj['C2']['mean']:.4f} (temperature scaling) & met \\\\",
             f"Belief localisation & C3: Top-3 above reachability-uniform, $p<0.01$ (test) & $\\Delta$ {Bf['hmm']['C3']['delta_top3']:.3f}, $p$ = {Bf['hmm']['C3']['p_one_sided']:.4f} & met \\\\",
             f"MAMC simulator, $H{{=}}20$ s & C4: Brier below logistic, CI upper $<0$ (test) & $\\Delta$ {fmt_ci(Sm['main']['dBrier_vs_logreg'])} & not met \\\\",
             f"\\quad GNN movement policy [A3] & C4 & $\\Delta$ {fmt_ci(Sm['move_gnn']['dBrier_vs_logreg'])} & not met \\\\",
             f"\\quad horizon $H{{=}}10$ s & C4 & $\\Delta$ {fmt_ci(Sm['h10']['dBrier_vs_logreg'])} & met (used) \\\\",
             f"Real-time query & C5: CPU p95 $<100$ ms & {L['total']['p95_ms']:.1f} ms & met \\\\",
             "\\bottomrule", "\\end{tabular}"]
    cap = ("Pre-registered checks applied to the original pipeline and the alternatives they triggered. Validation decisions are re-derived from the saved predictions; "
           "brackets give 95\\% match-clustered bootstrap intervals of Brier differences (single seed-0 runs).")
    write_table(man, "tab:decisions", "table_decisions.tex", "\n".join(lines), cap, "raw", 1, ["results/wp/*/preds_val.npz", "results/criteria.json", "results/sim/*/states.jsonl"])
    with open(os.path.join(TAB, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)


# ----------------------------------------------------------------------------------------------- results.json
def write_results(R, B, t0):
    S = R["wp_summary"]
    summary = {}
    for k, c in S.items():
        summary[c["label"]] = {met: {"mean": c[met]["mean"], "std": c[met]["std"], "n_seeds": c[met]["n_seeds"]}
                               for met in ("brier", "logloss", "ece", "auc", "auc_nonkill")}
    abl = {}
    for k, c in R["ablation"].items():
        if c.get("missing"):
            abl[c["label"]] = {"missing": True, "note": c["note"]}
        else:
            abl[c["label"]] = {"brier": {"mean": c["brier"], "std": None, "n_seeds": 1,
                                         "delta_vs_full": c.get("dBrier_vs_full", {}).get("delta", 0.0)}, "eval": c["eval"]}
    curves = {}
    for l in open(os.path.join(RES, "rows.jsonl")):
        r = json.loads(l)
        if r.get("experiment") == "wp" and r.get("stage") == "epoch" and r["run"] in ("teacher_hgt_s0", f"{MAIN}_s0", "student_kd_hgt_s0"):
            curves.setdefault(r["run"], {"train_bce": [], "val_logloss": []})
            curves[r["run"]]["train_bce"].append(r["train_bce"]); curves[r["run"]]["val_logloss"].append(r["val"]["logloss"])
    clean = lambda o: {k: v for k, v in o.items() if not k.startswith("_")} if isinstance(o, dict) else o
    out = {
        "task": "round win-probability prediction, enemy-position belief, multi-agent Monte-Carlo tactic evaluation (CS:GO)",
        "dataset": "ESTA (Xenopoulos & Silva 2022), 1,558 professional CS:GO demos, 2 Hz; awpy 1.3.1 NavMesh regions; test = 236 LAN matches 2022-02-20..2022-05-22",
        "metrics": ["brier", "logloss", "ece", "auc", "auc_nonkill", "top_k", "loglik", "winrate_difference", "latency_ms"],
        "seeds": [0, 1, 2],
        "statistics": {"std_ddof": STD_DDOF, "bootstrap": f"match-clustered, B = {B}, percentile 95% intervals; one-sided p = (#replicates on the wrong side + 1)/(B + 1)",
                       "calibration": "temperature scaling fitted on validation; ECE with 15 equal-frequency bins"},
        "provenance": {"mode": "measured", "source": "measured runs of experiment/code (GPU step: 1x RTX 5090; CPU steps: 8 cores) on the dataset bound in data/data_contract.md; aggregated by analysis/analyze.py",
                       "dataset_contract": "data/data_contract.md", "timestamp": now(), "analysis_seconds": round(time.time() - t0, 1)},
        "summary": summary,
        "ablation": abl,
        "training_curves": curves,
        "details": {k: (clean(v) if not isinstance(v, dict) else {kk: clean(vv) for kk, vv in v.items() if not kk.startswith("_")})
                    for k, v in R.items() if not k.startswith("_")},
        "notes": ("Student = own-team-visible inputs only; Teacher = full information. Seeds: 3 for the final Student, HGT Teacher and set models; "
                  "1 for the remaining baselines and all ablations (GPU time). abl_noUtil evaluated on every 10th test sample on CPU; abl_GCN, "
                  "Teacher-mode graph/set baselines and extra seeds were not run."),
    }

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(conv(out), fh, indent=1)


def validate_results():
    r = json.load(open(os.path.join(HERE, "results.json")))
    required = {"task", "dataset", "metrics", "seeds", "statistics", "provenance", "summary"}
    assert not (required - set(r)), required - set(r)
    assert r["provenance"]["mode"] in {"simulated", "measured", "mixed"} and r["statistics"]["std_ddof"] in {0, 1}
    for m, bym in r["summary"].items():
        for met, cell in bym.items():
            assert "mean" in cell and "std" in cell and "n_seeds" in cell, (m, met)
    print("results.json schema OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no_figs", action="store_true")
    ap.add_argument("--only", default=None, help="only regenerate one figure id (uses the cached analysis/_cache.pkl)")
    a = ap.parse_args()
    t0 = time.time()
    import pickle
    cache = os.path.join(HERE, "_cache.pkl")
    if a.only and os.path.exists(cache):
        R = pickle.load(open(cache, "rb"))
    else:
        D = Data(); boot = Boot(D.demo, a.boot, seed=0)
        R = {}
        per_run = analyse_wp(D, boot, R)
        analyse_val_decisions(D, R, a.boot)
        analyse_ablation(D, boot, per_run, R)
        analyse_belief(R)
        analyse_sim(D, R, a.boot)
        analyse_tactics(D, R, a.boot)
        analyse_tools(D, R, a.boot)
        pr = R.pop("_per_run")
        R["_y"] = D.y.astype(np.float32); R["_p_main"] = pr[f"{MAIN}_s0"]["p"]
        R["_sec"] = D.sec; R["_planted"] = D.planted
        make_tables(R)
        write_results(R, a.boot, t0)
        validate_results()
        pickle.dump(R, open(cache, "wb"))
    if not a.no_figs:
        from plots import make_figures
        make_figures(R, FIG, only=a.only)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
