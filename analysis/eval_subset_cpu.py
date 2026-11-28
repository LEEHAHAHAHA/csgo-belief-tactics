"""CPU completion of a trained-but-unevaluated run on a deterministic subset (GPU step ended before its test pass).

Evaluates checkpoints/<run>/best.pt on every k-th sample of the full test index (identical ordering to train_wp.py) and
fits the temperature on every k_val-th validation sample. Writes results/wp/<run>_cpusub/{metrics.json,preds_test.npz}.
Paired comparison with other runs uses the same (frame, view) pairs (see analysis/analyze.py).
"""
import sys, os, time, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import load_config, wp_metrics, write_json
from features import Store
from models import build_model
from train_wp import make_frames, fit_temperature, parse_overrides

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--set", action="append")
ap.add_argument("--k_test", type=int, default=10); ap.add_argument("--k_val", type=int, default=8)
ap.add_argument("--threads", type=int, default=5); ap.add_argument("--belief_variant", default="hmm")
a = ap.parse_args()
torch.set_num_threads(a.threads)
cfg = parse_overrides(load_config(None), a.set); mcfg, dcfg = cfg["model"], cfg["data"]
mcfg["encoder"] = "gatv2"
st = Store(cfg["paths"]["processed"], device="cpu", belief_variant=a.belief_variant)
model = build_model(mcfg); model.load_state_dict(torch.load(f"checkpoints/{a.run}/best.pt", map_location="cpu")); model.eval()
va = st.sample_index(1, stride=2, seed=1)[:: a.k_val]
te = st.sample_index(2, stride=dcfg["eval_stride"], seed=2)[:: a.k_test]
print("val", len(va), "test", len(te), flush=True)

@torch.no_grad()
def pred(idx, bs=1024):
    out = []; t0 = time.time()
    for c in range(0, len(idx), bs):
        out.append(model(make_frames(st, idx[c:c + bs], "student", mcfg, dcfg))["logit"].float())
        if (c // bs) % 20 == 0: print(f"{c}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
    return torch.cat(out).numpy()

lv = pred(va); yv = st.labels(va[:, 0], va[:, 1]).numpy(); T = fit_temperature(lv, yv)
lt = pred(te); yt = st.labels(te[:, 0], te[:, 1]).numpy(); nk = (~st.near_kill[te[:, 0]]).numpy()
od = f"results/wp/{a.run}_cpusub"; os.makedirs(od, exist_ok=True)
np.savez(f"{od}/preds_test.npz", frame=te[:, 0].numpy(), view=te[:, 1].numpy(), logit=lt.astype(np.float32), y=yt.astype(np.int8), T=T)
m = {"run": a.run, "stage": "final_cpu_subset", "k_test": a.k_test, "k_val": a.k_val, "temperature": T, "model_cfg": mcfg,
     "test_cal": wp_metrics(1 / (1 + np.exp(-lt / T)), yt, nk), "n_test": int(len(te)), "n_val": int(len(va)),
     "note": "GPU step ended after training; test pass done on CPU on every k-th test sample (deterministic subset)"}
write_json(f"{od}/metrics.json", m); print(m, flush=True)
