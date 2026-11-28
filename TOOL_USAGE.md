# Coach tool: real-time advice and post-match review (`code/review_tool.py`)

The tool turns one CS:GO round of the processed ESTA data into (i) a machine-readable advice / review JSON and (ii) map
figures in the visual form of the original proposal (grey region nodes, blue own players with view cones, red enemy-belief
contours, blue support / red threat edges, counterfactual moves, Monte-Carlo rollout occupancy, candidate-tactic win
probabilities). It runs on a CPU; no GPU is needed.

## Information boundary
Every computation uses only what the analysed team could know at the query time: own-team state, enemies that are exposed
(spotted by the own team or exchanging damage with it), public information (score, kill feed, alive counts, bomb state,
smokes / fires, buy-type posterior from public history) and sound cues approximated from weapon fire and running. In
`realtime` mode only frames up to `--t` are read. In `review` mode the true positions of hidden enemies are *drawn*
(hollow crosses, "revealed after round") for the coach's reference, but they never enter the model, the belief filter,
the attribution, the counterfactual search or the simulator initialisation.

## Prerequisites
- Processed data `data/processed/` (built by `code/parse_esta.py` + `code/build_dataset.py` + `code/precompute_beliefs.py`, see `code/README.md`),
  trained Student `checkpoints/student_gatv2_s0/best.pt` with `results/wp/student_gatv2_s0/metrics.json`, simulator tables `checkpoints/sim/`.
- Python packages from `code/requirements.txt`; `awpy==1.3.1` (radar images, map transform) — offline wheel in `wheels/`, install with
  `bash code/install_deps.sh`.

## Commands (run from `.work/csgo-belief-tactics/experiment/`)
```bash
# 1) find test rounds on a map, largest non-kill win-probability swings first (prints one JSON line per round)
python3 code/review_tool.py find --map de_inferno --side T --n 10

# 2) post-match review of a round from one team's perspective
python3 code/review_tool.py review --round_idx 40205 --side T --out_dir results/tool/case_inferno_r40205_T
#    options: --n_focus 3 (turning points explained), --t_decision 15 (time of the tactic-decision panel, s after freeze end),
#             --horizon 10 (simulator horizon; default = the horizon selected by criterion C4, results/tactic_horizon.txt),
#             --run student_gatv2_s0, --threads 8, --no_plot (JSON only)

# 3) real-time advice at t seconds after freeze end (information up to t only)
python3 code/review_tool.py realtime --round_idx 40205 --side T --t 20 --out_dir results/tool/case_inferno_r40205_T_rt20
```
`--round_idx` is the global round index (column order of `data/processed/rounds.npy`); `find` prints it together with
match name, map, round number, buy types and score.

## Outputs (`--out_dir`)
| file | content |
|---|---|
| `advice.json` | `info` (match, map, round, side, buy types, score, result); `curve` (2-Hz Student win probability); `turning_points` (time, ΔWP over 1 s, kill / non-kill, cue tags: enemy_revealed, enemy_lost, smoke_landed, fire_landed, bomb_planted, own_rotation); `explanations` per focus frame (win attribution top-8 regions, enemy-belief top-6 regions in expected players, exposed enemies, per-player POS and the suggested region with its predicted WP); `decision_point` (review mode); `tactics` (candidate names, mean WP, CVaR10%, recommended, executed plan in review mode); `advice` (plain-English lines); `timing_s` |
| `review_panel.pdf/png` | review mode: WP curve with kills and the largest non-kill turning points + zoomed map state at each turning point |
| `tactic_map.pdf/png` | review mode: tactic decision at `--t_decision` (map schematic, region attribution bars, rollout occupancy of the recommended plan, WP distribution of all candidate plans, executed plan marked) |
| `realtime_panel.pdf/png` | realtime mode: WP curve up to `t` + the same four panels at `t` (no hidden-enemy truth) |

## How the numbers are produced
- Win probability: final GATv2 Student (own-team-visible graph of 53–57 NavMesh regions + 5 own + 5 enemy nodes, 4 frames of history), temperature-scaled on validation.
- Enemy belief: causal HMM belief filter (movement kernel from training transitions, negative information from own view cones, sound likelihood, resets on exposure).
- Attribution: Integrated Gradients (16 steps) of each own player's survival logit and of the win logit with respect to the dynamic region features, baseline = "region cleared" (no visible enemy, no belief mass, no smoke / fire). I(r→p) > 0 is drawn as a support edge, < 0 as a threat edge.
- Counterfactual move / POS: the Student is re-evaluated with one player moved to each region reachable within 2.5 s that own-side players historically occupy; POS = current WP − best WP (negative = a better position exists).
- Tactics: the multi-agent Monte-Carlo simulator samples 16 enemy configurations from the belief (hidden-enemy equipment from the public buy posterior) and runs 16 rollouts per configuration and candidate plan for the selected horizon (10 s), then bootstraps the end state with the simulator value net. Plans are per-map occupancy clusters of the training split (T: 6 executes from the first 40 s, CT: 5 setups from 5–25 s); names list the two places with the largest centroid weight. Mean WP and CVaR10% (mean of the worst 10% configurations) are reported; the review-mode recommendation is the plan with the highest mean WP.

## Measured cost (CPU, this container, 4 threads)
- One real-time query of the core model (belief step + Student forward + region attribution): median 48 ms, p95 78 ms on 2 threads (`results/eval/latency/metrics.json`).
- Full tool call including model loading, IG + counterfactual search per focus frame (≈ 1.1 s per frame) and the tactic simulation (6 plans × 256 rollouts, ≈ 1.7–2.3 s) and figure rendering: 8–20 s (`timing_s` in each `advice.json`).

## Scope
- Plans are round-level clusters; evaluations later than 40 s after freeze end are flagged in `advice.json` (`tactics.note`) as indicative.
- Hidden enemies' health is not tracked (set to 100 in the simulator); positions are region-level (53–57 regions per map).
- The tool covers the seven maps of the test period (ancient, dust2, inferno, mirage, nuke, overpass, vertigo); de_train exists only in training data.
