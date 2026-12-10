#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# =============================================================================
# SSRR 2026 -- full from-scratch reproduction of the main-study table models.
#
#   Trains  (43 runs, ~5 days on one RTX 5090) -> evaluates -> rebuilds tables.
#   * RESUMABLE: every run is skipped if its best.pt already exists, so a crash
#     or a Ctrl-C never loses completed work -- just re-run this script.
#   * cache=disk by default for portability; SSRR_CACHE=ram uses RAM when available.
#   * Priority order: Real -> L/30k (Tables III/IV) -> n,s/30k (Table V)
#     -> 10k,20k (Table VI) -> Sec IV-E controls. The headline finishes first.
#
# Usage:   nohup bash reproduce_all.sh > logs/reproduce_master.log 2>&1 &
#          tail -f logs/reproduce_master.log
# =============================================================================
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ -f configs/env.sh ] && source configs/env.sh   # optional: overrides the repo-relative defaults

PY="${SSRR_PY:-python3}"            # override with SSRR_PY=/path/to/venv/bin/python3 if needed
CACHE="${SSRR_CACHE:-disk}"         # disk = portable default; SSRR_CACHE=ram is faster if you have ~36 GB RAM/run free
WORKERS="${SSRR_WORKERS:-4}"
export SSRR_DATA="${SSRR_DATA:-$PWD/SULAND}"
export SSRR_DATASETS="${SSRR_DATASETS:-$PWD/datasets}"
export SSRR_RUNS_BASE="${SSRR_RUNS_BASE:-$PWD}"
export SSRR_EVAL="${SSRR_EVAL:-$PWD/eval_results}"
export SSRR_OUT="${SSRR_OUT:-$PWD/results}"
mkdir -p logs

# init weights in CWD so Ultralytics doesn't re-download each run
for w in yolo11l.pt yolo11s.pt yolo11n.pt; do
  if [[ ! -e "$w" && -f "$SSRR_DATASETS/../$w" ]]; then
    ln -s "$SSRR_DATASETS/../$w" "$w"
  fi
done

stamp(){ date '+%Y-%m-%d %H:%M:%S'; }
phase(){ echo; echo "############################################################"; \
         echo "###  [$(stamp)]  $*"; \
         echo "############################################################"; }
run(){
  echo; echo ">>> [$(stamp)] $*"
  local rc=0
  "$@" || rc=$?
  echo "<<< [$(stamp)] rc=$rc"
  return "$rc"
}

echo "============================================================"
echo "  SSRR reproduce_all  --  started $(stamp)"
echo "  runs   -> $SSRR_RUNS_BASE/runs/detect"
echo "  evals  -> $SSRR_EVAL"
echo "  tables -> $SSRR_OUT"
echo "  data   -> $SSRR_DATA  |  synth -> $SSRR_DATASETS"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || true

# ============================ TRAINING ======================================
phase "TRAIN 1/5  Real baselines (l, s, n)"
run "$PY" training/train_real_sizes.py --models l s n

phase "TRAIN 2/5  14 synthetic configs at L/30k  (Tables III, IV)"
run "$PY" training/train_ablation.py --models l --sizes 30k --strict --cache "$CACHE" --workers "$WORKERS"

phase "TRAIN 3/5  n,s at 30k for 4 selected configs  (Table V)"
run "$PY" training/train_ablation.py --models n s --sizes 30k --only baseline sun_off t_10 n_0 --strict --cache "$CACHE" --workers "$WORKERS"

phase "TRAIN 4/5  Baseline + Sun-Off at l,s,n x 10k,20k  (Table VI)"
run "$PY" training/train_ablation.py --models l s n --sizes 10k 20k --only baseline sun_off --strict --cache "$CACHE" --workers "$WORKERS"

phase "TRAIN 5/5  Sec IV-E class-balance / volume controls (l, s, n)"
run "$PY" training/train_prevalence_volume.py --models l s n --cache "$CACHE" --workers "$WORKERS"

# ============================ EVALUATION ====================================
phase "EVAL  synthetic ablation (only the trained config/size combinations)"
D="$SSRR_EVAL/ablation_suland"
for sz in l s n; do for ds in 30k 20k 10k; do
  case "$sz/$ds" in
    l/30k)  run "$PY" evaluation/eval_ablation_suland.py --size "$sz" --datasize "$ds" --strict --outdir "$D/yolo11${sz}_${ds}" ;;
    [ns]/30k) run "$PY" evaluation/eval_ablation_suland.py --size "$sz" --datasize "$ds" --configs baseline sun_off t_10 n_0 --strict --outdir "$D/yolo11${sz}_${ds}" ;;
    *)      run "$PY" evaluation/eval_ablation_suland.py --size "$sz" --datasize "$ds" --configs baseline sun_off --strict --outdir "$D/yolo11${sz}_${ds}" ;;
  esac
done; done

phase "EVAL  real baselines (l, s, n) -> written into the 30k dirs"
for sz in l s n; do
  run "$PY" evaluation/eval_real_ablation_suland.py --size "$sz" --outdir "$D/yolo11${sz}_30k"
done

phase "EVAL  IoU sweep (L, 30k)  (Table IV / Fig 3)"
run "$PY" evaluation/eval_iou_sweep_conf_0.25_0.5_0.75.py --size l --datasize 30k --strict --outdir "$SSRR_EVAL/iou_conf_sweep/yolo11l_30k"

phase "EVAL  standard AP50 and mAP50-95 (L, 30k)"
run "$PY" evaluation/eval_standard_ap.py --repo "$SSRR_RUNS_BASE" --out-dir "$SSRR_EVAL/standard_ap/yolo11l_30k" --force

phase "EVAL  Sec IV-E class-balance / volume controls"
run "$PY" evaluation/eval_prevalence_volume.py

# ============================ TABLES ========================================
phase "TABLES  rebuild RESULTS_1..4 from the fresh eval CSVs"
run "$PY" analysis/make_results1_log.py
run "$PY" analysis/make_results2_log.py
run "$PY" analysis/make_results3_log.py
run "$PY" analysis/make_results4_log.py

echo
echo "============================================================"
echo "  SSRR reproduce_all  --  FINISHED $(stamp)"
echo "  tables -> $SSRR_OUT/RESULTS_*.txt"
echo "  Sec IV-E -> $SSRR_EVAL/prevalence_volume/"
echo "============================================================"
