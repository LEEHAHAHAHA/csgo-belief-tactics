# csgo-belief-tactics — code

Belief-driven tactical simulation and evaluation for professional CS:GO, on the ESTA dataset (1,558 demos, 2 Hz) and
the real awpy 1.3.1 NavMesh geometry. The pipeline first runs the attachment's method (heterogeneous region + player
graph, neural belief filter, Teacher→Student distillation, region attribution, POS / CVaR, non-kill turning points),
checks the pre-registered criteria C1–C5 on the validation split, and switches failing components to the
pre-registered alternatives. A data-driven multi-agent Monte-Carlo simulator (MAMC) evaluates candidate tactics.
This is research code, not a SOTA reproduction; all numbers come from runs on the data described in
`../data/data_contract.md`.

## Layout
| file | role |
|---|---|
| `geometry.py` | NavMesh → tactical region graph (53–57 regions per map), point→area→region lookup, radar transform |
| `parse_esta.py` | streaming parser of the ESTA tarball → per-demo int16 arrays (7 processes, bounded memory) |
| `build_dataset.py` | consolidation, series/date split, TRAIN-only map statistics (visibility, transitions, adjacency augmentation), buy-type prior |
| `belief.py` | batched belief filter (count HMM kernel / neural graph-diffusion kernel; negative information; sound; reveal) |
| `precompute_beliefs.py` | runs the filter for every round and both views, caches Student belief inputs, evaluates C3 |
| `train_belief.py` | trains the neural kernel end-to-end through the differentiable filter |
| `features.py` | device-resident store; Teacher / Student graph features; dense relation masks |
| `models.py` | HGT, GATv2, GraphGPS, GCN, player-only GAT, MLP, Deep Sets, Set Transformer; GRU temporal head |
| `train_wp.py` | training / evaluation of all win-probability models (KD, ablations via `--set`) |
| `baselines_tabular.py` | logistic regression, LightGBM, XGBoost, LightGBM + graph-derived features (CPU) |
| `sim_fit.py`, `simulator.py`, `simulate.py` | MAMC: fitting (movement, kill hazard, smokes, plant, value net), vectorised simulator, experiments (calibration, ablations, fidelity, tactics) |
| `eval_tools.py` | latency (C5), turning points, Integrated-Gradients attribution + fidelity + smoke check, POS + CVaR10% |
| `advise.py` | first real-time advice / review entry point (JSON only; superseded by `review_tool.py`) |
| `review_tool.py` | **coach tool** (CPU): `find` test rounds, `review` (WP curve, non-kill turning points, belief / attribution maps, tactic decision) and `realtime` (information up to t) → `advice.json` + map figures; see `TOOL_USAGE.md` |
| `mapviz.py` | map drawing on the real radar / NavMesh geometry (region graph, view cones, belief contours, support / threat arcs) |
| `figstyle.py` | publication figure style (Liberation Serif, PDF + PNG, font / collision checks) |
| `criteria.py` | pre-registered criteria, attachment→alternative decisions (`../iteration_log.md`), final test report |
| `run_all.sh` | the GPU-step pipeline (tiers 1–3, resumable) |
| `smoke_models.py` | CPU shape / FLOP check of every encoder |
| `config.yaml` | all hyper-parameters and paths |

## Install (GPU step)
Use the preinstalled torch 2.8.0 + CUDA 12.8; do **not** reinstall torch. Everything else comes from the local wheel cache:
```bash
bash .work/csgo-belief-tactics/experiment/code/install_deps.sh     # offline, --no-deps, ~10 s
```
No PyTorch Geometric is needed: graphs have a fixed node layout (64 regions + 5 own + 5 enemy + 1 global), so all
encoders are implemented as dense masked attention / message passing in plain PyTorch (bf16 autocast on CUDA).

## Run
```bash
cd .work/csgo-belief-tactics/experiment
bash code/run_all.sh 1      # tier 1 (core): beliefs, Teacher/Student, baselines, C1/KD decisions, simulator, tools, seeds 1-2
bash code/run_all.sh 2      # + graph baselines and single-factor ablations (seed 0)
bash code/run_all.sh all    # + simulator ablations, fidelity, extra seeds
```
All scripts append one JSON row per finished unit to `../results/rows.jsonl` (flush + fsync) and skip finished units
on restart; models are checkpointed per epoch (`../checkpoints/<run>/last_state.pt`, `best.pt`).
Single runs, e.g.
```bash
python3 code/train_wp.py --name student_kd_hgt --mode student --encoder hgt --seed 0 --kd ../checkpoints/teacher_hgt_s0/best.pt
python3 code/simulate.py calibrate --variant main --n_states 3000 --n_roll 256
python3 code/advise.py --demo <demoId> --round 12 --side CT --t 35 --run student_kd_hgt_s0 --sim
```
CPU smoke test of the whole orchestration (tiny subsets, separate results dir):
```bash
SMOKE=1 CSGO_CONFIG=<config with results/checkpoints pointing to a scratch dir> bash code/run_all.sh 1
```

## Already executed in the CPU step (skipped automatically by `run_all.sh`)
- data: parse + consolidation + TRAIN map statistics (`data/processed/`, see `../data/data_contract.md`);
- HMM belief cache and belief metrics incl. C3 (`results/belief_hmm/`);
- tabular baselines: logistic regression, LightGBM, XGBoost, LightGBM + graph-derived features (Student and Teacher, seed 0);
- simulator fit (`checkpoints/sim/`).
Data-semantics fixes applied in `parse_esta.py` (important when re-parsing): awpy's `seconds` restarts at the bomb plant
→ monotonic time from ticks; frames/events after `endTick` (round already decided) are dropped.

## Analysis (CPU, after training)
`python3 ../analysis/analyze.py` (from `experiment/`: `python3 analysis/analyze.py`) builds `analysis/results.json`, `tables/*.tex`
(+ manifest) and the data figures `figures/fig_01…08` from the per-run outputs below (match-clustered bootstrap, B = 2,000; ≈ 2 min);
`bash analysis/make_cases.sh` regenerates the case-study figures `fig_09…12` with `review_tool.py`. Findings: `../findings.md`.

Layout note: in the published package the analysis scripts sit in `code/analysis/`; they are run from the experiment root of the working
layout (`experiment/analysis/analyze.py`, next to `code/`, `data/processed/` and `results/`). The processed ESTA tensors, per-sample
predictions and model weights are not part of the package (public data, rebuild with `parse_esta.py` → `build_dataset.py` →
`precompute_beliefs.py`; retrain with `run_all.sh`); `data/results_summary/` holds every per-run metric file and the per-state /
per-round simulator, tactic and tool outputs used by the analysis.

## Outputs
`results/rows.jsonl` (all units), `results/wp/<run>/{metrics.json,preds_test.npz,preds_val.npz}` (2-Hz test / val
predictions), `results/belief_*`, `results/sim/<variant>/{states.jsonl,metrics.json}`, `results/sim/tactics_{T,CT}/rounds.jsonl`,
`results/eval/{latency,turning,attribution,pos_cvar}/`, `results/criteria.json`, `iteration_log.md`, `logs/`.

## Measured wall-clock (1× RTX 5090, GPU step 2026-11-26/27; supersedes the earlier FLOP-based estimates)
- Training schedule actually used: validation + best-checkpoint selection every 1,000 steps, 6 blocks (`train.epochs: 6`,
  `train.max_steps_per_epoch: 1000` in `config.yaml`) — full 1-Hz epochs memorise rounds (see `../iteration_log.md`).
- HGT Teacher ≈ 45 min (0.31 s/step at batch 1,024 + validation); HGT Student + KD ≈ 51 min; HGT Student ≈ 40 min;
  GATv2 Students ≈ 34–40 min (batch 512 after the automatic OOM fallback at 1,024); set models ≈ 2 min.
- Neural belief kernel training (3,000 iterations): ≈ 85 min alone on the GPU, 3.3 h when sharing it.
- Simulator calibration (3,000 states × 256 rollouts): 5–10 min per variant (H = 20 s), ≈ 30 min for the full-round
  `no_bootstrap` variant; tactic evaluation ≈ 12–15 min per side (600 rounds, H = 10 s); fidelity ≈ 7 min.
- torch.compile is not usable in this container (Inductor/Triton cannot build its CUDA helper); everything runs eager.
- Known orchestration caveat in `run_all.sh`: for a non-HGT final encoder the first KD check runs before the direct
  Student exists ("missing runs → FAIL"); re-running `run_all.sh` after the direct Student is trained performs the
  intended comparison (this is what was done, see `../execution_log.md`).
