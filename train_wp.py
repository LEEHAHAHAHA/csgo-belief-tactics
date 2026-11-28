"""Train / evaluate a round win-probability model (Teacher, Student, Student+KD, baselines, ablations).

  python train_wp.py --name teacher_hgt --mode teacher --encoder hgt --seed 0
  python train_wp.py --name student_kd_hgt --mode student --encoder hgt --kd checkpoints/teacher_hgt_s0/best.pt --seed 0
  python train_wp.py ... --set model.temporal=false --set model.use_regions=false   (ablations)

Persistence: one row per epoch + one final row in results/rows.jsonl (flush+fsync); best checkpoint and a
resumable last-epoch state in checkpoints/<run>/; test/val per-frame predictions in results/wp/<run>/.
Re-running a finished run is a no-op; an interrupted run resumes from its last finished epoch.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, append_row, unit_done, write_json, set_seed, wp_metrics  # noqa: E402
from features import Store  # noqa: E402
from models import build_model  # noqa: E402


def parse_overrides(cfg, sets):
    for s in sets or []:
        k, v = s.split("=", 1)
        node = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            node = node[kk]
        old = node.get(ks[-1])
        if isinstance(old, bool): v = v.lower() in ("1", "true", "yes")
        elif isinstance(old, int): v = int(v)
        elif isinstance(old, float): v = float(v)
        node[ks[-1]] = v
    return cfg


def make_frames(store, idx, mode, mcfg, dcfg):
    """idx [B,2] (frame, view) -> list of K (g, M, Fe) from oldest to newest."""
    f, v = idx[:, 0], idx[:, 1]
    K = dcfg["history"] if (mcfg.get("temporal", True) and mcfg["encoder"] not in ("mlp", "deepsets", "settransformer")) else 1
    st = dcfg["history_stride"]
    out = []
    for k in range(K):
        fk = torch.maximum(f - (K - 1 - k) * st, store.round_start[f])
        g = store.frame_graph(fk, v, mode=mode, use_belief=mcfg["use_belief"], use_util=mcfg["use_util"], use_equip=mcfg["use_equip"])
        if mcfg["encoder"] in ("mlp", "deepsets", "settransformer"):
            out.append((g, None, None))
        else:
            M, Fe, _ = store.relations(g, use_regions=mcfg["use_regions"])
            out.append((g, M, Fe))
    return out


@torch.no_grad()
def predict(model, store, idx, mode, mcfg, dcfg, bs, dev, amp):
    model.eval()
    ps = []
    for c0 in range(0, len(idx), bs):
        b = idx[c0:c0 + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(make_frames(store, b, mode, mcfg, dcfg))
        ps.append(out["logit"].float())
    return torch.cat(ps) if ps else torch.zeros(0, device=dev)


def fit_temperature(logit, y):
    best, bt = 1e9, 1.0
    for T in np.exp(np.linspace(np.log(0.5), np.log(3.0), 61)):
        p = 1 / (1 + np.exp(-logit / T)); p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best: best, bt = nll, T
    return float(bt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", default="student", choices=["teacher", "student"])
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--kd", default=None, help="teacher checkpoint for distillation")
    ap.add_argument("--kd_encoder", default="hgt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append")
    ap.add_argument("--smoke", action="store_true", help="tiny run on a few batches (CPU check)")
    ap.add_argument("--belief_variant", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = parse_overrides(load_config(a.config), a.set)
    if a.encoder: cfg["model"]["encoder"] = a.encoder
    mcfg, dcfg, tcfg = cfg["model"], cfg["data"], cfg["train"]
    run = f"{a.name}_s{a.seed}"
    res_dir = cfg["paths"]["results"]; rows = os.path.join(res_dir, "rows.jsonl")
    ck_dir = os.path.join(cfg["paths"]["checkpoints"], run); os.makedirs(ck_dir, exist_ok=True)
    out_dir = os.path.join(res_dir, "wp", run)
    if unit_done(rows, experiment="wp", run=run, stage="final"):
        print(f"{run}: already finished"); return
    set_seed(a.seed)
    dev = a.device; amp = dev.startswith("cuda") and tcfg["bf16"]
    t0 = time.time()
    store = Store(cfg["paths"]["processed"], device=dev, belief_variant=a.belief_variant or cfg["belief"]["kernel"])
    print(f"store loaded in {time.time()-t0:.0f}s  N={store.N}", flush=True)
    smoke_n = 4096 if a.smoke else 0
    tr = store.sample_index(0, stride=dcfg["train_stride"], max_n=smoke_n, seed=a.seed)
    va = store.sample_index(1, stride=2, max_n=smoke_n // 2 or 0, seed=1)
    te = store.sample_index(2, stride=dcfg["eval_stride"], max_n=smoke_n // 2 or 0, seed=2)
    model = build_model(mcfg).to(dev)
    teacher = None; tcfg_m = None
    if a.kd:
        tcfg_m = copy.deepcopy(mcfg); tcfg_m["encoder"] = a.kd_encoder
        tm = os.path.join(res_dir, "wp", os.path.basename(os.path.dirname(a.kd)), "metrics.json")
        if os.path.exists(tm):   # use the Teacher's own model configuration (ablation flags must not leak into it)
            import json as _json
            tcfg_m = _json.load(open(tm))["model_cfg"]
        teacher = build_model(tcfg_m).to(dev)
        teacher.load_state_dict(torch.load(a.kd, map_location=dev)); teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    bs = tcfg["batch_size"] if not a.smoke else 64
    epochs = tcfg["epochs"] if not a.smoke else 1
    steps_per_epoch = math.ceil(len(tr) / bs)
    if tcfg["max_steps_per_epoch"]: steps_per_epoch = min(steps_per_epoch, tcfg["max_steps_per_epoch"])
    if a.smoke: steps_per_epoch = min(steps_per_epoch, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tcfg["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(s, total) / max(total, 1))))
    start_epoch, best = 0, float("inf")
    state_p = os.path.join(ck_dir, "last_state.pt")
    if os.path.exists(state_p):
        st = torch.load(state_p, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_epoch, best = st["epoch"] + 1, st["best"]
        print(f"resumed {run} at epoch {start_epoch}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    kd = cfg["kd"]

    def train_step(b):
        f, v = b[:, 0], b[:, 1]
        y = store.labels(f, v)
        own_d, en_d, surv, alive0 = store.future(f, v)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(make_frames(store, b, a.mode, mcfg, dcfg))
            loss = Fn.binary_cross_entropy_with_logits(out["logit"].float(), y)
            aux = Fn.smooth_l1_loss(out["aux"].float(), torch.stack([own_d, en_d], -1))
            sv = Fn.binary_cross_entropy_with_logits(out["surv"].float(), surv, reduction="none")
            sv = (sv * alive0.float()).sum() / alive0.float().sum().clamp(min=1)
            total_loss = loss + tcfg["aux_weight"] * (aux + sv)
            if teacher is not None:
                with torch.no_grad():
                    to = teacher(make_frames(store, b, "teacher", tcfg_m, dcfg))
                tau = kd["tau"]
                pt = torch.sigmoid(to["logit"].float() / tau)
                ps_log = Fn.logsigmoid(out["logit"].float() / tau); ps_log1 = Fn.logsigmoid(-out["logit"].float() / tau)
                kl = (pt * (torch.log(pt.clamp(min=1e-6)) - ps_log) + (1 - pt) * (torch.log((1 - pt).clamp(min=1e-6)) - ps_log1)).mean() * tau ** 2
                hid = Fn.mse_loss(out["proj"].float(), to["h"].float())
                total_loss = total_loss + kd["lambda"] * kl + kd["mu"] * hid
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        return float(loss.detach())

    for ep in range(start_epoch, epochs):
        model.train()
        g = torch.Generator(device="cpu").manual_seed(a.seed * 1000 + ep)
        perm = torch.randperm(len(tr), generator=g).to(dev)
        te0 = time.time(); losses = []
        it = 0
        while it < steps_per_epoch:
            b = tr[perm[it * bs:(it + 1) * bs]]
            if len(b) == 0:
                break
            try:
                loss = train_step(b)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); bs = max(64, bs // 2)
                steps_per_epoch = math.ceil(len(tr) / bs) if not tcfg["max_steps_per_epoch"] else min(math.ceil(len(tr) / bs), tcfg["max_steps_per_epoch"])
                it = 0; print(f"OOM -> batch size {bs}", flush=True); continue
            losses.append(loss)
            if it % 200 == 0:
                print(f"{run} ep{ep} it{it}/{steps_per_epoch} bce={np.mean(losses[-200:]):.4f} {time.time()-te0:.0f}s", flush=True)
            it += 1

        # validation
        lv = predict(model, store, va, a.mode, mcfg, dcfg, bs * 2, dev, amp)
        yv = store.labels(va[:, 0], va[:, 1]).cpu().numpy()
        mv = wp_metrics(1 / (1 + np.exp(-lv.cpu().numpy())), yv)
        if mv["logloss"] < best:
            best = mv["logloss"]; torch.save(model.state_dict(), os.path.join(ck_dir, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best}, state_p)
        append_row(rows, {"experiment": "wp", "run": run, "stage": "epoch", "epoch": ep, "train_bce": float(np.mean(losses)),
                          "val": mv, "epoch_seconds": time.time() - te0, "steps": steps_per_epoch, "batch_size": bs})
        print(f"{run} epoch {ep} val {mv} ({time.time()-te0:.0f}s)", flush=True)
    # final evaluation with the best checkpoint
    model.load_state_dict(torch.load(os.path.join(ck_dir, "best.pt"), map_location=dev))
    lv = predict(model, store, va, a.mode, mcfg, dcfg, bs * 2, dev, amp).cpu().numpy()
    yv = store.labels(va[:, 0], va[:, 1]).cpu().numpy()
    T = fit_temperature(lv, yv)
    t1 = time.time()
    lt = predict(model, store, te, a.mode, mcfg, dcfg, bs * 2, dev, amp).cpu().numpy()
    infer_s = time.time() - t1
    yt = store.labels(te[:, 0], te[:, 1]).cpu().numpy()
    nk = (~store.near_kill[te[:, 0]]).cpu().numpy()
    pt_raw = 1 / (1 + np.exp(-lt)); pt_cal = 1 / (1 + np.exp(-lt / T))
    m_raw = wp_metrics(pt_raw, yt, nk); m_cal = wp_metrics(pt_cal, yt, nk)
    m_val = wp_metrics(1 / (1 + np.exp(-lv / T)), yv)
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "preds_test.npz"), frame=te[:, 0].cpu().numpy(), view=te[:, 1].cpu().numpy(),
             logit=lt.astype(np.float32), y=yt.astype(np.int8), T=T)
    np.savez(os.path.join(out_dir, "preds_val.npz"), frame=va[:, 0].cpu().numpy(), view=va[:, 1].cpu().numpy(),
             logit=lv.astype(np.float32), y=yv.astype(np.int8), T=T)
    final = {"experiment": "wp", "run": run, "stage": "final", "name": a.name, "seed": a.seed, "mode": a.mode,
             "kd": bool(a.kd), "model_cfg": mcfg, "temperature": T, "test_raw": m_raw, "test_cal": m_cal, "val_cal": m_val,
             "n_params": n_params, "train_samples": int(len(tr)), "epochs": epochs, "wall_seconds": time.time() - t0,
             "test_inference_seconds": infer_s, "smoke": a.smoke, "belief_variant": a.belief_variant or cfg["belief"]["kernel"]}
    write_json(os.path.join(out_dir, "metrics.json"), final)
    append_row(rows, final)
    print(f"{run} TEST raw {m_raw}\n cal {m_cal}", flush=True)


if __name__ == "__main__":
    main()
