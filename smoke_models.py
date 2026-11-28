"""CPU smoke test: one forward/backward per encoder x mode, output shapes, and FLOPs per sample (for GPU budgeting)."""
import json, os, sys, time, copy
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from features import Store
from models import build_model
from train_wp import make_frames
from torch.utils.flop_counter import FlopCounterMode

cfg = load_config(); torch.set_num_threads(4)
store = Store(cfg["paths"]["processed"], device="cpu", belief_variant="hmm")
idx = store.sample_index(0, stride=2, max_n=32, seed=0)
res = {}
for enc in ["hgt", "gatv2", "gps", "gcn", "player_gat", "mlp", "deepsets", "settransformer"]:
    for mode in ["teacher", "student"]:
        m = copy.deepcopy(cfg["model"]); m["encoder"] = enc
        model = build_model(m)
        fr = make_frames(store, idx, mode, m, cfg["data"])
        t0 = time.time()
        with FlopCounterMode(display=False) as fc:
            out = model(fr)
            loss = out["logit"].sum() + out["surv"].sum() + out["aux"].sum()
            loss.backward()
        dt = time.time() - t0
        assert out["logit"].shape == (32,) and out["surv"].shape == (32, 5) and out["aux"].shape == (32, 2)
        assert torch.isfinite(out["logit"]).all()
        res[f"{enc}/{mode}"] = {"gflop_per_sample_fwd_bwd": fc.get_total_flops() / 32 / 1e9, "cpu_s_batch32": dt,
                                "params": sum(p.numel() for p in model.parameters())}
        print(enc, mode, res[f"{enc}/{mode}"], flush=True)
json.dump(res, open(os.path.join(cfg["paths"]["logs"], "smoke_models.json"), "w"), indent=1)
