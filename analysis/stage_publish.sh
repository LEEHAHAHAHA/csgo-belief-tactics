#!/usr/bin/env bash
# Build the curated experiment tree (small data only) and publish it with the shared publisher (experiment mode).
# Excluded on purpose: processed tensors (data/processed/*.npy, beliefs, 8 GB), per-sample predictions (results/wp/*/preds_*.npz),
# checkpoints / weights, wheels, smoke-test artefacts, figures/ and tables/ (paper-internal).
set -e
EXP="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$EXP/../../.." && pwd)"
ST="$EXP/../publish_stage/experiment"
rm -rf "$ST"; mkdir -p "$ST/code/analysis" "$ST/data/maps" "$ST/data/results_summary" "$ST/logs"
# code
rsync -a --exclude __pycache__ "$EXP/code/" "$ST/code/"
cp "$EXP"/analysis/{analyze.py,plots.py,make_cases.sh,register_cases.py,eval_subset_cpu.py,bench_cpu_infer.py,stage_publish.sh} "$ST/code/analysis/"
cp "$EXP/run_plan.md" "$ST/code/run_plan.md"
# data: contract, split / match metadata, region graphs, small result summaries
cp "$EXP/data/data_contract.md" "$ST/data/"
cp "$EXP"/data/processed/{demos.csv,split_summary.json,place_vocab.json} "$ST/data/"
cp "$EXP"/data/processed/maps/* "$ST/data/maps/"
R="$ST/data/results_summary"
cp "$EXP"/results/{rows.jsonl,criteria.json,summary_runs.md,summary_runs.json,final_belief.txt,final_encoder.txt,final_student.txt,tactic_horizon.txt} "$R/"
for d in "$EXP"/results/wp/*/; do n=$(basename "$d"); mkdir -p "$R/wp/$n"; cp "$d/metrics.json" "$R/wp/$n/"; done
for d in "$EXP"/results/belief_*/; do n=$(basename "$d"); mkdir -p "$R/$n"; cp "$d/metrics.json" "$R/$n/"; done
for d in "$EXP"/results/sim/*/; do n=$(basename "$d"); mkdir -p "$R/sim/$n"; cp "$d"/*.json "$R/sim/$n/" 2>/dev/null || true; cp "$d"/*.jsonl "$R/sim/$n/" 2>/dev/null || true; done
cp "$EXP/results/sim/fidelity/fidelity_samples.npz" "$R/sim/fidelity/"
for d in latency turning attribution pos_cvar; do mkdir -p "$R/eval/$d"; cp "$EXP/results/eval/$d/metrics.json" "$R/eval/$d/"; done
cp "$EXP/results/eval/turning/events.npz" "$EXP/results/eval/attribution/attr.npz" "$R/eval/"
cp "$EXP/results/eval/pos_cvar/frames.jsonl" "$R/eval/pos_cvar/"
for d in "$EXP"/results/tool/*/; do n=$(basename "$d"); mkdir -p "$R/tool/$n"; cp "$d/advice.json" "$R/tool/$n/"; done
# logs
cp "$EXP"/logs/*.log "$ST/logs/" 2>/dev/null || true
cp "$EXP"/logs/run_all.stdout* "$ST/logs/" 2>/dev/null || true
cp "$EXP/execution_log.md" "$EXP/iteration_log.md" "$ST/logs/"
# analysis (names accepted by the publisher at the run root)
cp "$EXP/analysis/results.json" "$ST/results.json"
cp "$EXP/../explore/design.md" "$ST/experiment_design.md"
cd "$ROOT"
python3 .claude/skills/_shared/scripts/publish_research_output.py experiment csgo-belief-tactics --run-dir "$ST" --output-dir output/csgo-belief-tactics/experiment
# analysis extras the publisher does not pick up by name
OUT=output/csgo-belief-tactics/experiment/analysis
cp "$EXP/findings.md" "$EXP/iteration_log.md" "$EXP/results/criteria.json" "$EXP/results/summary_runs.md" "$OUT/"
cp "$EXP/code/TOOL_USAGE.md" "$OUT/TOOL_USAGE.md"
rm -rf "$EXP/../publish_stage"
du -sh output/csgo-belief-tactics/experiment/*
