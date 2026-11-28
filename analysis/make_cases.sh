#!/usr/bin/env bash
# Case-study figures (test-split rounds, two maps) produced with the coach tool code/review_tool.py, copied into figures/.
# Rounds were chosen with `review_tool.py find` (largest non-kill win-probability swings among rounds that are also in the
# 600-round tactic evaluation), restricted to full-buy rounds of 2022 LAN matches.
set -e
cd "$(dirname "$0")/.."
T=${THREADS:-4}
python3 code/review_tool.py review   --round_idx 40205 --side T        --out_dir results/tool/case_inferno_r40205_T      --threads $T
python3 code/review_tool.py realtime --round_idx 40205 --side T --t 20 --out_dir results/tool/case_inferno_r40205_T_rt20 --threads $T
python3 code/review_tool.py review   --round_idx 37399 --side T        --out_dir results/tool/case_mirage_r37399_T       --threads $T
python3 code/review_tool.py review   --round_idx 35904 --side CT       --out_dir results/tool/case_dust2_r35904_CT       --threads $T
python3 analysis/register_cases.py
