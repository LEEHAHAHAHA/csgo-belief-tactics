import sys, os, time, json, torch
sys.path.insert(0, "code")
from common import load_config
from features import Store
from models import build_model
from train_wp import make_frames
torch.set_num_threads(8)
cfg = load_config(None); m = json.load(open("results/wp/abl_full_s0/metrics.json"))["model_cfg"]
t0=time.time(); st = Store(cfg["paths"]["processed"], device="cpu", belief_variant="hmm"); print("store", time.time()-t0, flush=True)
model = build_model(m); model.load_state_dict(torch.load("checkpoints/abl_full_s0/best.pt", map_location="cpu")); model.eval()
te = st.sample_index(2, stride=1, max_n=0, seed=2); print("n test", len(te))
with torch.no_grad():
    for bs in (256, 1024):
        b = te[:bs]; t=time.time(); model(make_frames(st, b, "student", m, cfg["data"])); dt=time.time()-t
        print(bs, dt, dt/bs*1000, "ms/sample", flush=True)
