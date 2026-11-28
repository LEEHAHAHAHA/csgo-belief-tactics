"""Shared helpers: config, paths, crash-safe JSONL rows, data store, metrics."""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)


def load_config(path=None):
    path = path or os.environ.get("CSGO_CONFIG") or os.path.join(HERE, "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg["paths"].items():  # resolve relative to experiment dir
        if not os.path.isabs(v):
            cfg["paths"][k] = os.path.normpath(os.path.join(EXP, v))
    return cfg


def append_row(path, row):
    """Crash-safe: persist one complete row before the next unit starts."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = dict(row); row.setdefault("time_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=_js) + "\n")
        fh.flush(); os.fsync(fh.fileno())


def _js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def read_rows(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try: out.append(json.loads(line))
            except json.JSONDecodeError: pass
    return out


def unit_done(path, **key):
    for r in read_rows(path):
        if all(r.get(k) == v for k, v in key.items()) and r.get("status", "ok") == "ok":
            return True
    return False


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_js)
    os.replace(tmp, path)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------- metrics
def brier(p, y): return float(np.mean((p - y) ** 2))


def logloss(p, y, eps=1e-6):
    p = np.clip(p, eps, 1 - eps); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, n_bins=15):
    """Expected calibration error with equal-frequency bins."""
    order = np.argsort(p); bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))


def auc(p, y):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2: return float("nan")
    return float(roc_auc_score(y, p))


def wp_metrics(p, y, nonkill=None):
    m = {"brier": brier(p, y), "logloss": logloss(p, y), "ece": ece(p, y), "auc": auc(p, y), "n": int(len(p))}
    if nonkill is not None and nonkill.sum() > 100:
        m["auc_nonkill"] = auc(p[nonkill], y[nonkill]); m["brier_nonkill"] = brier(p[nonkill], y[nonkill])
    return m


def cluster_bootstrap_delta(a_err, b_err, groups, n_boot=1000, seed=0):
    """95% CI of mean(a_err) - mean(b_err) resampling whole groups (matches)."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, weights=a_err); sb = np.bincount(inv, weights=b_err); n = np.bincount(inv)
    ds = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ug), len(ug))
        ds.append((sa[k].sum() - sb[k].sum()) / n[k].sum())
    d = (sa.sum() - sb.sum()) / n.sum()
    return float(d), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


class Timer:
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): self.dt = time.time() - self.t
