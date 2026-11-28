# Run plan — GPU step `gpu-train-simulate` (1× RTX 5090, 12 h cap, 8 CPU, 48 GB RAM)

Everything below is already implemented and smoke-tested on CPU (data-and-code step). The GPU step only executes.

## 0. Setup (≈ 1 min)
```bash
cd /path/to/repo/.work/csgo-belief-tactics/experiment
bash code/install_deps.sh                 # offline wheels, --no-deps; keeps the preinstalled torch 2.8 / cu128
nvidia-smi; python3 -c "import torch; print(torch.cuda.get_device_name(0))"
```
No raw data are needed: `data/processed/` (≈ 4.7 GB incl. the HMM belief cache) rides the snapshot. Already done on CPU in the data-and-code step and skipped automatically by `run_all.sh`: HMM belief cache + C3 metrics (`results/belief_hmm/`), simulator fit (`checkpoints/sim/`), logistic-regression baselines (`results/wp/tab_logreg_*`), and — if finished before the step ended — the LightGBM / XGBoost / LightGBM+graph baselines (`logs/tabular_cpu.log`). If the raw ESTA tarball
is ever needed again: `vela-data get "https://codeload.github.com/pnxenopoulos/esta/tar.gz/0e81f74d480689a83f6e1e90835c1eb6f7aa0de2"`.

## 1. Execution order and priorities
Launch in the background and wait with `python3 .claude/skills/_shared/scripts/wait_for.py` (interval < 240 s):
```bash
nohup bash code/run_all.sh 2 > logs/run_all.stdout 2>&1 &     # tiers 1 + 2 (≈ 10 h estimated)
# when it finishes and time remains:
nohup bash code/run_all.sh all > logs/run_all_t3.stdout 2>&1 &   # tier 3 (resumes, skips finished units)
```
`run_all.sh` is resumable: each unit is skipped when its final row exists in `results/rows.jsonl`; interrupted
trainings resume from `checkpoints/<run>/last_state.pt`. Step logs: `logs/<step>.log`; timeline: `logs/run_all.log`.

| tier | units (in order) | est. GPU time | why this priority |
|---|---|---|---|
| 1 | tabular baselines on CPU in background (only units not finished in the CPU step) | 0 (CPU) | needed for C1 and C4 references |
| 1 | neural belief kernel (3,000 it) → neural belief cache + test metrics → choose kernel on val (`criteria.py belief`) | ≈ 25 min | attachment A3 first, HMM is the pre-registered alternative |
| 1 | HGT Teacher s0 → HGT Student+KD s0 → HGT Student direct s0 | ≈ 90 min | attachment A1 + A5 |
| 1 | MLP / Deep Sets / Set Transformer Students s0 | ≈ 15 min | non-graph baselines for C1 |
| 1 | C1 (val): HGT → GATv2 → GraphGPS → GBDT+graph features fallback (alternatives only run on failure) | 0–70 min | pre-registered switch |
| 1 | KD check (val): KD → KD with μ = 0 → direct | 0–35 min | pre-registered switch |
| 1 | simulator calibration of 3,000 test states × 256 rollouts (C4) + value-net-only reference → on failure GNN movement → H = 10 s → H = 5 s (fit already done on CPU) | ≈ 15–30 min | R2: multi-agent Monte-Carlo |
| 1 | tactic evaluation at freeze end: 600 test rounds × (6 T executes / 5 CT setups) × 256 rollouts (16 belief configs × 16), all tactics of a round in one batched rollout, horizon = H of the C4-selected variant | ≈ 30–40 min | H4 (advice value), CVaR10% |
| 1 | latency (CPU, 2 threads; eager → cached-history streaming on failure), turning points, IG attribution + fidelity + smoke check, POS + CVaR | ≈ 25 min | C5, A6–A8 |
| 1 | seeds 1–2 of Teacher, final Student, direct Student; `criteria.py final` | ≈ 180 min | ≥ 3 seeds for the main models |
| 2 | player-only GAT and GCN (Student + Teacher, s0); set-model Teachers s0; belief caches without sound / without negative information | ≈ 55 min | same-paradigm graph baselines |
| 2 | 10 single-factor ablations at 0.5 Hz, 3 epochs, seed 0 (full, noRegion, GCN, noBelief, noSound, noNeg, noEquip, noKD, noTemporal, noUtil) | ≈ 120 min | design §d.5 |
| 3 | simulator ablations (duel const, unconditional movement, true / uniform init, no bootstrap) + distribution fidelity | ≈ 35 min | design §d.5 S-* |
| 3 | seeds 1–2 of set models, player-GAT and GCN Students; ablation seed 1 | ≈ 3 h | variance of baselines / ablations |

Estimated total: tier 1 ≈ 6.9 h (+ ≈ 1.2 h if C1 alternatives are triggered), tier 2 ≈ 3 h, tier 3 ≈ 3.7 h → ≈ 13.6 h.
**Tiers 1–2 fit into the 12-h GPU step; tier 3 does not fit completely.** Following "split, not shrink", tier 3 is
not cut in scale: whatever part of tier 3 is unfinished at the end of the GPU step must be run in an additional GPU step
(`bash code/run_all.sh all`, ≈ 2–4 h, resumes automatically). The analysis step can start from tiers 1–2.

## 2. How the estimates were obtained (and how to re-check them in the first hour)
- FLOPs from `code/smoke_models.py` (`logs/smoke_models.json`): HGT 1.49 GFLOP per training sample (forward + backward, K = 4
  history frames, 75 nodes, 3 layers, d = 128), GATv2 0.91, GraphGPS 1.33, GCN 0.16, set models < 0.03.
- Training samples per epoch: 1 Hz frames × 2 views = 5.41 M (train split, after dropping post-round frames). Assumed effective bf16 throughput on the RTX 5090
  for these einsum-heavy dense layers: ≈ 25 TFLOP/s → ≈ 5.7 min per HGT epoch, 4 epochs (config `train.epochs`).
- **Check after the first epoch of `teacher_hgt_s0`** (`logs/teacher_hgt_s0.log`, `epoch_seconds` in rows.jsonl). If an epoch takes
  > 10 min, tiers 1–2 will not fit: keep running tier 1 (seed 0 and all decisions first, seeds 1–2 last) and record in
  `execution_log.md` that tier 2/3 need an extra GPU step. Do not reduce epochs, seeds or data to make it fit.
- Memory: batch 1024 × 4 history frames; on CUDA OOM `train_wp.py` halves the batch automatically and logs it.
- CPU smoke timings (8 threads, batch 64, 3 steps): HGT ≈ 0.9 s/step; the full pipeline (`SMOKE=1 run_all.sh 1`) completed
  on CPU (see `logs/smoke_run_all.log`).

## 3. What must be saved for the analysis step (all automatic)
- test / val predictions of every win-probability run at 2 Hz (`results/wp/<run>/preds_*.npz`), temperature, metrics;
- belief metrics per variant (`results/belief_<variant>/metrics.json`, rows with Top-k by time since last sighting, C3 bootstrap);
- simulator states (`results/sim/<variant>/states.jsonl`), fidelity samples, per-round tactic WP / CVaR (`results/sim/tactics_*`);
- latency, turning-point events (`results/eval/turning/events.npz`), IG attributions + fidelity + smoke check (`results/eval/attribution/attr.npz`),
  POS / CVaR per frame (`results/eval/pos_cvar/frames.jsonl`);
- `iteration_log.md` (every attachment→alternative decision with numbers), `results/criteria.json` (final test evaluation).
Case-study figures and the advice/review JSON are produced later with `code/advise.py` (CPU is enough).

## 4. Pre-registered criteria (unchanged from design.md §c.1)
C1 Student Brier better than the best non-graph Student baseline (match-clustered bootstrap, 95% CI upper bound < 0);
C2 Student ECE < 0.03 (15 equal-frequency bins, temperature scaling allowed; isotonic as alternative);
C3 belief Top-3 > reach-uniform baseline (round bootstrap p < 0.01) — the HMM kernel already passes on test
(Top-3 0.476 vs 0.135, Δ 0.342, 95% CI [0.340, 0.343], `results/belief_hmm/metrics.json`); the neural kernel is evaluated in the GPU step;
C4 simulator Brier better than the logistic model on the same test states; C5 CPU real-time query p95 < 100 ms.
Decisions are taken on validation only; test is evaluated once by `criteria.py final`.

## 5. CPU preview of the simulator (data-and-code step; 240 random test states × 64 rollouts — indicative only)
Brier (lower is better) on the same states: value net only (H = 0) 0.133 · true-position init, H = 20 s 0.144 · logistic regression 0.146 ·
belief init H = 10 s 0.151 · belief init H = 20 s (main) 0.155. The rollout dynamics, not the belief initialisation, add most of the error,
so C4 may fail for `main`; the pre-registered fallback chain (GNN movement → H = 10 s → H = 5 s) runs automatically and the
value-net-only reference is always reported. Fidelity (64 test rounds, full rollouts from freeze end): duration 104 s vs 88 s real
(KS 0.27), kills 5.7 vs 6.4, plant rate 0.65 vs 0.55, site-A share 0.54 vs 0.46. The analysis step (CPU) may tune simulator
components further on validation states (its prompt allows it).
