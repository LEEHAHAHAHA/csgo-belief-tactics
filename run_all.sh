#!/usr/bin/env bash
# Full GPU-step pipeline: attachment pipeline first -> pre-registered criteria -> alternatives on failure.
# Every unit is resumable (scripts skip units already present in results/rows.jsonl); re-running continues.
# Usage (from the repository root or anywhere):
#   bash .work/csgo-belief-tactics/experiment/code/run_all.sh [tier]      tier = 1 | 2 | 3 | all (default all)
# Tiers follow run_plan.md: 1 = core (must finish), 2 = baselines/ablations seed 0, 3 = extra seeds & simulator ablations.
set -u
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(dirname "$CODE")"
cd "$EXP"
TIER="${1:-all}"
PY="python3"
CKPT=$($PY -c "import sys; sys.path.insert(0,'$CODE'); from common import load_config; print(load_config()['paths']['checkpoints'])")
RES=$($PY -c "import sys; sys.path.insert(0,'$CODE'); from common import load_config; print(load_config()['paths']['results'])")
LOG="$EXP/logs/run_all.log"; mkdir -p "$EXP/logs" "$EXP/results" "$EXP/checkpoints"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
ts() { date -u '+%Y-%m-%d %H:%M:%S'; }
step() {  # step <name> <command...>
  local name="$1"; shift
  echo "[$(ts)] START $name :: $*" | tee -a "$LOG"
  local t0=$(date +%s)
  "$@" > "$EXP/logs/$name.log" 2>&1
  local rc=$?
  echo "[$(ts)] END   $name rc=$rc ($(( $(date +%s) - t0 ))s)" | tee -a "$LOG"
  return $rc
}
want() { [ "$TIER" = "all" ] || [ "$TIER" -ge "$1" ] 2>/dev/null; }

# SMOKE=1 runs the whole orchestration on tiny subsets (CPU check); use with CSGO_CONFIG=<smoke config>
if [ "${SMOKE:-0}" = "1" ]; then
  SM="--smoke"; BELQ="--max_rounds 8 --no_cache"; SIMN="--n_states 16 --n_roll 16 --chunk 8"; TACN="--n_rounds 2 --n_roll 32 --m_configs 8"
  EVN="--n 24 --n_smoke 16 --m_samples 8 --bs 8"; LATN="--n 30"; FIDN="--n_rounds 8 --n_roll 8 --chunk 8"; ITERS="--iters 4 --smoke"
else
  SM=""; BELQ=""; SIMN="--n_states 3000 --n_roll 256"; TACN="--n_rounds 600 --n_roll 256 --m_configs 16"
  EVN="--n 2000 --n_smoke 3000 --m_samples 64"; LATN="--n 1020"; FIDN="--n_rounds 600 --n_roll 64"; ITERS="--iters 3000"
fi
SEEDS="0 1 2"
ABL_SEEDS="0 1"
ABL_SET="--set data.train_stride=4 --set train.epochs=3"

# ------------------------------------------------------------------ Tier 1: core
if want 1; then
  # tabular baselines run on CPU concurrently with GPU training (6 threads)
  ( OMP_NUM_THREADS=6 $PY "$CODE/baselines_tabular.py" --models logreg lgbm xgb lgbm_graph --modes student teacher --threads 6 $SM \
      >> "$EXP/logs/tabular.log" 2>&1; echo "[$(ts)] tabular done rc=$?" >> "$LOG" ) &
  # A3 attachment default: neural graph-diffusion belief kernel; compare with HMM on validation
  [ -f "$EXP/data/processed/beliefs/hmm/mass.npy" ] || step belief_hmm $PY "$CODE/precompute_beliefs.py" --variant hmm $BELQ
  step belief_neural_train $PY "$CODE/train_belief.py" $ITERS
  step belief_neural_cache $PY "$CODE/precompute_beliefs.py" --variant neural --neural_ckpt "$CKPT/neural_belief_s0/kernel.pt" $BELQ
  BELIEF=$($PY "$CODE/criteria.py" belief | tail -1); echo "$BELIEF" > "$RES/final_belief.txt"
  echo "[$(ts)] belief kernel for Student inputs: $BELIEF" | tee -a "$LOG"
  BSET="--belief_variant $BELIEF"
  # A1+A5: HGT Teacher, Student (KD) and Student (direct), seed 0
  step teacher_hgt_s0 $PY "$CODE/train_wp.py" --name teacher_hgt --mode teacher --encoder hgt --seed 0 $BSET $SM
  step student_kd_hgt_s0 $PY "$CODE/train_wp.py" --name student_kd_hgt --mode student --encoder hgt --seed 0 $BSET \
       --kd "$CKPT/teacher_hgt_s0/best.pt" --kd_encoder hgt $SM
  step student_hgt_s0 $PY "$CODE/train_wp.py" --name student_hgt --mode student --encoder hgt --seed 0 $BSET $SM
  # non-graph neural Student baselines (cheap), seed 0
  for m in mlp deepsets settransformer; do
    step ${m}_student_s0 $PY "$CODE/train_wp.py" --name ${m}_student --mode student --encoder $m --seed 0 $BSET $SM
  done
  wait  # tabular baselines must be finished for C1
  # C1 on validation: HGT -> GATv2 -> GraphGPS -> (fallback) GBDT + graph-derived features
  FINAL_ENC=""
  for enc in hgt gatv2 gps; do
    if [ "$enc" != "hgt" ]; then
      step student_kd_${enc}_s0 $PY "$CODE/train_wp.py" --name student_kd_${enc} --mode student --encoder $enc --seed 0 $BSET \
           --kd "$CKPT/teacher_hgt_s0/best.pt" --kd_encoder hgt $SM
    fi
    if $PY "$CODE/criteria.py" c1 --cand student_kd_${enc}; then FINAL_ENC=$enc; break; fi
  done
  if [ -z "$FINAL_ENC" ]; then
    echo "[$(ts)] C1 failed for hgt/gatv2/gps -> final fallback GBDT + graph features (tab_lgbm_graph_student)" | tee -a "$LOG"
    $PY "$CODE/criteria.py" c1 --cand tab_lgbm_graph_student || true
    FINAL_ENC=hgt   # graph Student kept for the tools; the GBDT fallback is reported alongside
  fi
  echo "$FINAL_ENC" > "$RES/final_encoder.txt"
  # distillation check (val): KD -> KD with mu=0 -> direct
  STUDENT=student_kd_${FINAL_ENC}
  if ! $PY "$CODE/criteria.py" kd --kd student_kd_${FINAL_ENC} --direct student_${FINAL_ENC}; then
    [ "$FINAL_ENC" != "hgt" ] && step student_${FINAL_ENC}_s0 $PY "$CODE/train_wp.py" --name student_${FINAL_ENC} --mode student --encoder $FINAL_ENC --seed 0 $BSET $SM
    step student_kdmu0_${FINAL_ENC}_s0 $PY "$CODE/train_wp.py" --name student_kdmu0_${FINAL_ENC} --mode student --encoder $FINAL_ENC --seed 0 $BSET \
         --kd "$CKPT/teacher_hgt_s0/best.pt" --kd_encoder hgt --set kd.mu=0.0 $SM
    if $PY "$CODE/criteria.py" kd --kd student_kdmu0_${FINAL_ENC} --direct student_${FINAL_ENC}; then STUDENT=student_kdmu0_${FINAL_ENC}; else STUDENT=student_${FINAL_ENC}; fi
  fi
  echo "$STUDENT" > "$RES/final_student.txt"
  echo "[$(ts)] final Student configuration: $STUDENT" | tee -a "$LOG"
  # multi-agent Monte-Carlo simulator: fit, calibrate (C4), fall back to GNN movement / shorter horizon
  step sim_fit $PY "$CODE/sim_fit.py" $SM
  step sim_main $PY "$CODE/simulate.py" calibrate --variant main $SIMN
  step sim_value_only $PY "$CODE/simulate.py" calibrate --variant value_only $SIMN      # reference: no rollout
  TAC_H=20
  if ! $PY "$CODE/criteria.py" c4 --variant main; then
    step sim_move_gnn $PY "$CODE/simulate.py" calibrate --variant move_gnn $SIMN
    if ! $PY "$CODE/criteria.py" c4 --variant move_gnn; then
      step sim_h10 $PY "$CODE/simulate.py" calibrate --variant h10 $SIMN
      TAC_H=10
      if ! $PY "$CODE/criteria.py" c4 --variant h10; then
        step sim_h5 $PY "$CODE/simulate.py" calibrate --variant h5 $SIMN
        TAC_H=5
        $PY "$CODE/criteria.py" c4 --variant h5 || echo "[$(ts)] C4 not met by main/move_gnn/h10/h5 -> simulator outputs reported with this limitation" | tee -a "$LOG"
      fi
    fi
  fi
  echo "$TAC_H" > "$RES/tactic_horizon.txt"
  step sim_tactics_T $PY "$CODE/simulate.py" tactics --side T $TACN --horizon $TAC_H
  step sim_tactics_CT $PY "$CODE/simulate.py" tactics --side CT $TACN --horizon $TAC_H
  # tools on the final Student (seed 0)
  step latency_eager $PY "$CODE/eval_tools.py" latency --run ${STUDENT}_s0 $LATN --device cpu
  if ! $PY "$CODE/criteria.py" c5; then
    step latency_streaming $PY "$CODE/eval_tools.py" latency --streaming --run ${STUDENT}_s0 $LATN --device cpu
    $PY "$CODE/criteria.py" c5 || echo "[$(ts)] C5 not met even with cached history -> attribution computed asynchronously (reported)" | tee -a "$LOG"
  fi
  step turning $PY "$CODE/eval_tools.py" turning --run ${STUDENT}_s0
  step attribution $PY "$CODE/eval_tools.py" attribution --run ${STUDENT}_s0 $EVN
  step pos_cvar $PY "$CODE/eval_tools.py" pos_cvar --run ${STUDENT}_s0 --teacher_run teacher_hgt_s0 $EVN
  # remaining seeds of the main models (Teacher, final Student, direct Student)
  for s in 1 2; do
    step teacher_hgt_s$s $PY "$CODE/train_wp.py" --name teacher_hgt --mode teacher --encoder hgt --seed $s $BSET $SM
    if [[ "$STUDENT" == student_kd* ]]; then
      KDSET="--kd $CKPT/teacher_hgt_s$s/best.pt --kd_encoder hgt"
      [[ "$STUDENT" == student_kdmu0* ]] && KDSET="$KDSET --set kd.mu=0.0"
      step ${STUDENT}_s$s $PY "$CODE/train_wp.py" --name $STUDENT --mode student --encoder $FINAL_ENC --seed $s $BSET $KDSET $SM
    fi
    step student_${FINAL_ENC}_s$s $PY "$CODE/train_wp.py" --name student_${FINAL_ENC} --mode student --encoder $FINAL_ENC --seed $s $BSET $SM
  done
  $PY "$CODE/criteria.py" final --student "$STUDENT" --teacher teacher_hgt
fi

BELIEF=$(cat "$RES/final_belief.txt" 2>/dev/null || echo hmm); BSET="--belief_variant $BELIEF"
STUDENT=$(cat "$RES/final_student.txt" 2>/dev/null || echo student_kd_hgt)
FINAL_ENC=$(cat "$RES/final_encoder.txt" 2>/dev/null || echo hgt)
# ablations use the configuration of the selected final Student (KD / KD with mu=0 / direct)
case "$STUDENT" in
  student_kdmu0*) KD0="--kd $CKPT/teacher_hgt_s0/best.pt --kd_encoder hgt --set kd.mu=0.0";;
  student_kd*)    KD0="--kd $CKPT/teacher_hgt_s0/best.pt --kd_encoder hgt";;
  *)              KD0="";;
esac

# ------------------------------------------------------------------ Tier 2: graph baselines + ablations (seed 0)
if want 2; then
  for mode in student teacher; do
    step player_gat_${mode}_s0 $PY "$CODE/train_wp.py" --name player_gat_${mode} --mode $mode --encoder player_gat --seed 0 $BSET $SM
    step gcn_${mode}_s0 $PY "$CODE/train_wp.py" --name gcn_${mode} --mode $mode --encoder gcn --seed 0 $BSET $SM
  done
  for m in mlp deepsets settransformer; do
    step ${m}_teacher_s0 $PY "$CODE/train_wp.py" --name ${m}_teacher --mode teacher --encoder $m --seed 0 $BSET $SM
  done
  [ -f "$EXP/data/processed/beliefs/hmm_nosound/mass.npy" ] || step belief_nosound $PY "$CODE/precompute_beliefs.py" --variant hmm_nosound $BELQ
  [ -f "$EXP/data/processed/beliefs/hmm_noneg/mass.npy" ] || step belief_noneg $PY "$CODE/precompute_beliefs.py" --variant hmm_noneg $BELQ
  for s in 0; do
    step abl_full_s$s       $PY "$CODE/train_wp.py" --name abl_full       --mode student --encoder $FINAL_ENC --seed $s $BSET $KD0 $ABL_SET $SM
    step abl_noRegion_s$s   $PY "$CODE/train_wp.py" --name abl_noRegion   --mode student --encoder $FINAL_ENC --seed $s $BSET $KD0 $ABL_SET --set model.use_regions=false $SM
    step abl_GCN_s$s        $PY "$CODE/train_wp.py" --name abl_GCN        --mode student --encoder gcn        --seed $s $BSET $KD0 $ABL_SET $SM
    step abl_noBelief_s$s   $PY "$CODE/train_wp.py" --name abl_noBelief   --mode student --encoder $FINAL_ENC --seed $s $BSET $KD0 $ABL_SET --set model.use_belief=false $SM
    # noSound / noNeg are HMM-filter variants: if the Student uses the neural kernel, add the matching HMM reference
    [ "$BELIEF" != "hmm" ] && step abl_fullHMM_s$s $PY "$CODE/train_wp.py" --name abl_fullHMM --mode student --encoder $FINAL_ENC --seed $s --belief_variant hmm $KD0 $ABL_SET $SM
    step abl_noSound_s$s    $PY "$CODE/train_wp.py" --name abl_noSound    --mode student --encoder $FINAL_ENC --seed $s --belief_variant hmm_nosound $KD0 $ABL_SET $SM
    step abl_noNeg_s$s      $PY "$CODE/train_wp.py" --name abl_noNeg      --mode student --encoder $FINAL_ENC --seed $s --belief_variant hmm_noneg $KD0 $ABL_SET $SM
    step abl_noEquip_s$s    $PY "$CODE/train_wp.py" --name abl_noEquip    --mode student --encoder $FINAL_ENC --seed $s $BSET $KD0 $ABL_SET --set model.use_equip=false $SM
    [ -n "$KD0" ] && step abl_noKD_s$s $PY "$CODE/train_wp.py" --name abl_noKD --mode student --encoder $FINAL_ENC --seed $s $BSET $ABL_SET $SM   # (= abl_full when the final Student has no KD)
    step abl_noTemporal_s$s $PY "$CODE/train_wp.py" --name abl_noTemporal --mode student --encoder $FINAL_ENC --seed $s $BSET $KD0 $ABL_SET --set model.temporal=false $SM
    step abl_noUtil_s$s     $PY "$CODE/train_wp.py" --name abl_noUtil     --mode student --encoder $FINAL_ENC --seed $s $BSET $KD0 $ABL_SET --set model.use_util=false $SM
  done
fi

# ------------------------------------------------------------------ Tier 3: extra seeds + simulator ablations
if want 3; then
  for v in duel_const move_uncond init_true init_uniform no_bootstrap; do
    step sim_$v $PY "$CODE/simulate.py" calibrate --variant $v $SIMN
  done
  step sim_fidelity $PY "$CODE/simulate.py" fidelity $FIDN
  for s in 1 2; do
    for m in mlp deepsets settransformer; do
      step ${m}_student_s$s $PY "$CODE/train_wp.py" --name ${m}_student --mode student --encoder $m --seed $s $BSET $SM
    done
    step player_gat_student_s$s $PY "$CODE/train_wp.py" --name player_gat_student --mode student --encoder player_gat --seed $s $BSET $SM
    step gcn_student_s$s $PY "$CODE/train_wp.py" --name gcn_student --mode student --encoder gcn --seed $s $BSET $SM
  done
  for s in 1; do
    KDs="$KD0"
    for ab in full noRegion noBelief noEquip noKD noTemporal noUtil; do
      case $ab in
        full) X="";; noRegion) X="--set model.use_regions=false";; noBelief) X="--set model.use_belief=false";;
        noEquip) X="--set model.use_equip=false";; noTemporal) X="--set model.temporal=false";; noUtil) X="--set model.use_util=false";; noKD) X="";;
      esac
      K="$KDs"; [ "$ab" = "noKD" ] && K=""
      [ "$ab" = "noKD" ] && [ -z "$KDs" ] && continue
      step abl_${ab}_s$s $PY "$CODE/train_wp.py" --name abl_$ab --mode student --encoder $FINAL_ENC --seed $s $BSET $K $ABL_SET $X $SM
    done
    [ "$BELIEF" != "hmm" ] && step abl_fullHMM_s$s $PY "$CODE/train_wp.py" --name abl_fullHMM --mode student --encoder $FINAL_ENC --seed $s --belief_variant hmm $KDs $ABL_SET $SM
    step abl_GCN_s$s     $PY "$CODE/train_wp.py" --name abl_GCN     --mode student --encoder gcn --seed $s $BSET $KDs $ABL_SET $SM
    step abl_noSound_s$s $PY "$CODE/train_wp.py" --name abl_noSound --mode student --encoder $FINAL_ENC --seed $s --belief_variant hmm_nosound $KDs $ABL_SET $SM
    step abl_noNeg_s$s   $PY "$CODE/train_wp.py" --name abl_noNeg   --mode student --encoder $FINAL_ENC --seed $s --belief_variant hmm_noneg $KDs $ABL_SET $SM
  done
fi
echo "[$(ts)] run_all.sh tier=$TIER finished" | tee -a "$LOG"
