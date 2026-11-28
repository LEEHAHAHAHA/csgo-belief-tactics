"""Pre-registered acceptance criteria (design.md §c.1) and the automatic 'attachment pipeline -> alternative' switch.

Decisions use the VALIDATION split only; the test split is evaluated once in `final`.
  python criteria.py belief                      -> prints 'neural' or 'hmm'           (belief kernel choice)
  python criteria.py c1 --cand student_kd_hgt    -> exit 0 if C1(val) passes for the candidate Student
  python criteria.py kd --kd student_kd_hgt --direct student_hgt   -> exit 0 if distillation helps (val)
  python criteria.py c4 --variant main           -> exit 0 if simulator beats logistic regression (test states; C4)
  python criteria.py c5                          -> exit 0 if latency p95 < 100 ms
  python criteria.py final --student <name> --teacher <name>   -> results/criteria.json (all criteria on test)
Every decision is appended to iteration_log.md (with the numbers that triggered it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, read_rows, write_json, cluster_bootstrap_delta, ece, wp_metrics, EXP  # noqa: E402
from build_dataset import FCI, RC  # noqa: E402

NONGRAPH_STUDENT = ["tab_lgbm_student", "tab_xgb_student", "mlp_student", "deepsets_student", "settransformer_student"]


LOG_DIR = EXP
INCLUDE_SMOKE = os.environ.get("SMOKE") == "1"


def log_decision(text):
    p = os.path.join(LOG_DIR, "iteration_log.md")
    new = not os.path.exists(p)
    with open(p, "a") as f:
        if new:
            f.write("# Iteration log: attachment pipeline -> pre-registered criteria -> alternatives\n\n")
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC  {text}\n")
    print(text)


def preds(cfg, run, split="val"):
    p = os.path.join(cfg["paths"]["results"], "wp", run, f"preds_{split}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    T = float(z["T"]); pr = 1 / (1 + np.exp(-z["logit"] / T))
    return {(int(f), int(v)): (float(q), int(y)) for f, v, q, y in zip(z["frame"], z["view"], pr, z["y"])}


def groups_of(cfg, frames):
    F = np.load(os.path.join(cfg["paths"]["processed"], "frames.npy"), mmap_mode="r")
    R = np.load(os.path.join(cfg["paths"]["processed"], "rounds.npy"))
    return R[np.asarray(F[np.sort(frames), FCI["round_idx"]]).astype(np.int64)[np.argsort(np.argsort(frames))], RC["demo_idx"]]


def paired(cfg, a, b):
    keys = sorted(set(a) & set(b))
    pa = np.array([a[k][0] for k in keys]); pb = np.array([b[k][0] for k in keys]); y = np.array([a[k][1] for k in keys])
    g = groups_of(cfg, np.array([k[0] for k in keys]))
    return pa, pb, y, g


def runs_of(cfg, name):
    return sorted({r["run"] for r in read_rows(os.path.join(cfg["paths"]["results"], "rows.jsonl"))
                   if r.get("experiment") == "wp" and r.get("stage") == "final" and r.get("name") == name and (INCLUDE_SMOKE or not r.get("smoke"))})


def best_baseline(cfg, split="val"):
    best = None
    for name in NONGRAPH_STUDENT:
        for run in runs_of(cfg, name)[:1]:
            p = preds(cfg, run, split)
            if p is None: continue
            pr = np.array([v[0] for v in p.values()]); y = np.array([v[1] for v in p.values()])
            b = float(np.mean((pr - y) ** 2))
            if best is None or b < best[1]: best = (run, b)
    return best


def c1(cfg, cand, split="val"):
    runs = runs_of(cfg, cand)
    base = best_baseline(cfg, "val")   # the comparator is always selected on validation
    if not runs or base is None:
        return None
    a = preds(cfg, runs[0], split); b = preds(cfg, base[0], split)
    pa, pb, y, g = paired(cfg, a, b)
    d, lo, hi = cluster_bootstrap_delta((pa - y) ** 2, (pb - y) ** 2, g)
    return {"candidate": runs[0], "baseline": base[0], "brier_cand": float(np.mean((pa - y) ** 2)), "brier_base": float(np.mean((pb - y) ** 2)),
            "delta": d, "ci95": [lo, hi], "rel_improvement": -d / float(np.mean((pb - y) ** 2)), "pass": hi < cfg["criteria"]["C1_ci_upper_lt"], "split": split}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["belief", "c1", "kd", "c4", "c5", "final"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--cand", default="student_kd_hgt"); ap.add_argument("--kd", default="student_kd_hgt"); ap.add_argument("--direct", default="student_hgt")
    ap.add_argument("--variant", default="main"); ap.add_argument("--student", default="student_kd_hgt"); ap.add_argument("--teacher", default="teacher_hgt")
    a = ap.parse_args()
    cfg = load_config(a.config)
    global LOG_DIR
    LOG_DIR = os.path.dirname(cfg["paths"]["results"])
    rows = read_rows(os.path.join(cfg["paths"]["results"], "rows.jsonl"))
    if a.cmd == "belief":
        tr = [r for r in rows if r.get("experiment") == "belief_train" and r.get("stage") == "final" and (INCLUDE_SMOKE or not r.get("smoke"))]
        choice = "neural" if tr and tr[-1]["neural_better"] else "hmm"
        if tr:
            v = tr[-1]["val"]
            log_decision(f"[belief] val Top-3 neural {v['neural']['top3']:.4f} vs HMM {v['hmm']['top3']:.4f}; loglik {v['neural']['loglik']:.4f} vs {v['hmm']['loglik']:.4f} -> use '{choice}' kernel for Student inputs")
        else:
            log_decision("[belief] neural kernel not trained -> 'hmm'")
        print(choice); return
    if a.cmd == "c1":
        r = c1(cfg, a.cand)
        if r is None:
            log_decision(f"[C1-val] {a.cand}: missing predictions -> FAIL"); sys.exit(1)
        log_decision(f"[C1-val] {r['candidate']} Brier {r['brier_cand']:.5f} vs best non-graph Student {r['baseline']} {r['brier_base']:.5f}; "
                     f"delta {r['delta']:.5f} CI95 [{r['ci95'][0]:.5f}, {r['ci95'][1]:.5f}] -> {'PASS' if r['pass'] else 'FAIL'}")
        sys.exit(0 if r["pass"] else 1)
    if a.cmd == "kd":
        rk, rd = runs_of(cfg, a.kd), runs_of(cfg, a.direct)
        if not rk or not rd:
            log_decision("[KD-val] missing runs -> FAIL"); sys.exit(1)
        pa, pb, y, g = paired(cfg, preds(cfg, rk[0]), preds(cfg, rd[0]))
        d, lo, hi = cluster_bootstrap_delta((pa - y) ** 2, (pb - y) ** 2, g)
        ok = hi < 0
        log_decision(f"[KD-val] {rk[0]} vs {rd[0]}: dBrier {d:.5f} CI95 [{lo:.5f}, {hi:.5f}] -> {'distillation helps' if ok else 'no significant gain'}")
        sys.exit(0 if ok else 1)
    if a.cmd == "c4":
        r = [x for x in rows if x.get("experiment") == "sim_calibrate" and x.get("variant") == a.variant]
        if not r or "C4" not in r[-1]["metrics"]:
            log_decision(f"[C4] {a.variant}: missing -> FAIL"); sys.exit(1)
        c = r[-1]["metrics"]["C4"]
        log_decision(f"[C4] simulator '{a.variant}' Brier {c['brier_sim']:.5f} vs logistic {c['brier_logreg']:.5f}; delta CI95 [{c['ci95'][0]:.5f}, {c['ci95'][1]:.5f}] -> {'PASS' if c['pass'] else 'FAIL'}")
        sys.exit(0 if c["pass"] else 1)
    if a.cmd == "c5":
        r = [x for x in rows if x.get("experiment") == "latency"]
        if not r:
            sys.exit(1)
        m = r[-1]["metrics"]
        log_decision(f"[C5] latency ({'streaming' if r[-1].get('streaming') else 'eager'}) p95 {m['total']['p95_ms']:.1f} ms -> {'PASS' if m['C5_pass'] else 'FAIL'}")
        sys.exit(0 if m["C5_pass"] else 1)
    # ---------------- final: all criteria on TEST (once)
    out = {"split": "test", "student": a.student, "teacher": a.teacher}
    r1 = c1(cfg, a.student, split="test"); out["C1"] = r1
    srun = runs_of(cfg, a.student)
    eces = []
    for run in srun:
        m = [x for x in rows if x.get("run") == run and x.get("stage") == "final"][-1]
        eces.append(m["test_cal"]["ece"])
    # isotonic alternative (fit on val, apply to test) for the first seed
    iso = None
    if srun:
        from sklearn.isotonic import IsotonicRegression
        pv, pt = preds(cfg, srun[0], "val"), preds(cfg, srun[0], "test")
        xv = np.array([v[0] for v in pv.values()]); yv = np.array([v[1] for v in pv.values()])
        xt = np.array([v[0] for v in pt.values()]); yt = np.array([v[1] for v in pt.values()])
        ir = IsotonicRegression(out_of_bounds="clip").fit(xv, yv)
        iso = {"ece_test_isotonic": ece(ir.predict(xt), yt), "ece_test_temperature": ece(xt, yt)}
    out["C2"] = {"ece_test_temperature_by_seed": eces, "mean": float(np.mean(eces)) if eces else None,
                 "pass": bool(eces and np.mean(eces) < cfg["criteria"]["C2_ece_lt"]), "isotonic": iso}
    bel = [x for x in rows if x.get("experiment") == "belief" and x.get("scope") == "split2"]
    out["C3"] = {x["variant"]: x["metrics"].get("C3") for x in bel}
    c4 = [x for x in rows if x.get("experiment") == "sim_calibrate"]
    out["C4"] = {x["variant"]: x["metrics"].get("C4") for x in c4}
    lat = [x for x in rows if x.get("experiment") == "latency"]
    out["C5"] = [{"streaming": x.get("streaming", False), **x["metrics"]["total"], "pass": x["metrics"]["C5_pass"]} for x in lat]
    write_json(os.path.join(cfg["paths"]["results"], "criteria.json"), out)
    log_decision(f"[final/test] C1 {r1 and r1['pass']}  C2 {out['C2']['pass']}  C3 {[(k, v and v['p_one_sided']) for k, v in out['C3'].items()]}  "
                 f"C4 {[(k, v and v['pass']) for k, v in out['C4'].items()]}  C5 {[x['pass'] for x in out['C5']]}")


if __name__ == "__main__":
    main()
