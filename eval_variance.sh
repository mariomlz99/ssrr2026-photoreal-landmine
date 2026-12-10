#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# SSRR 2026 - full eval + multi-seed variance aggregation. Run AFTER variance_study.sh finishes.
#
#   PART 1  canonical seed-42 eval -> every paper table (eval_results/ + results/ via make_results1-4)
#   PART 2  per-seed eval (seeds 42-46, headline subset) + within_rep -> mean+-std variance table
#
# Usage: bash eval_variance.sh canonical  # seed-42 tables, including standard AP
#        bash eval_variance.sh variance   # five-seed table (both archives required)
#        bash eval_variance.sh all        # both phases (default)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[ -f configs/env.sh ] && source configs/env.sh
PY="${SSRR_PY:-python3}"
export SSRR_RUNS_BASE="${SSRR_RUNS_BASE:-$PWD}"
export SSRR_EVAL="${SSRR_EVAL:-$PWD/eval_results}"
export SSRR_OUT="${SSRR_OUT:-$PWD/results}"
mkdir -p logs
HEADLINE="baseline h_off t_10 sun_off n_30 inv_off"   # + real (eval_real_ablation_suland)
log(){ echo ">>> [$(date +'%F %T')] $*"; }
MODE="${1:-all}"
case "$MODE" in canonical|variance|all) ;; *) echo "usage: $0 [canonical|variance|all]" >&2; exit 2 ;; esac

############ PART 1 - canonical full-paper tables (seed 42) ############
if [[ "$MODE" == canonical || "$MODE" == all ]]; then
log "PART 1  canonical seed-42 eval (all paper tables)"
export SSRR_RUN_SEED=42
D="$SSRR_EVAL/ablation_suland"
for sz in l s n; do for ds in 30k 20k 10k; do
  case "$sz/$ds" in
    l/30k)  "$PY" evaluation/eval_ablation_suland.py --size "$sz" --datasize "$ds" --strict --outdir "$D/yolo11${sz}_${ds}" ;;
    [ns]/30k) "$PY" evaluation/eval_ablation_suland.py --size "$sz" --datasize "$ds" --configs baseline sun_off t_10 n_0 --strict --outdir "$D/yolo11${sz}_${ds}" ;;
    *)      "$PY" evaluation/eval_ablation_suland.py --size "$sz" --datasize "$ds" --configs baseline sun_off --strict --outdir "$D/yolo11${sz}_${ds}" ;;
  esac
done; done
for sz in l s n; do
  "$PY" evaluation/eval_real_ablation_suland.py --size "$sz" --outdir "$D/yolo11${sz}_30k"
done
"$PY" evaluation/eval_iou_sweep_conf_0.25_0.5_0.75.py --size l --datasize 30k --strict --outdir "$SSRR_EVAL/iou_conf_sweep/yolo11l_30k"
"$PY" evaluation/eval_standard_ap.py --repo "$SSRR_RUNS_BASE" --out-dir "$SSRR_EVAL/standard_ap/yolo11l_30k" --force
"$PY" evaluation/eval_prevalence_volume.py
for i in 1 2 3 4; do "$PY" "analysis/make_results${i}_log.py"; done
log "PART 1 done -> evaluation in $SSRR_EVAL and reports in $SSRR_OUT"
fi

############ PART 2 - multi-seed variance (headline subset) ############
if [[ "$MODE" == variance || "$MODE" == all ]]; then
log "PART 2  per-seed headline eval (seeds 42-46) + within_rep"
for S in 42 43 44 45 46; do
  export SSRR_RUN_SEED="$S"
  OUT="$SSRR_EVAL/variance/seed${S}"
  log "  seed $S -> $OUT"
  "$PY" evaluation/eval_ablation_suland.py     --size l --datasize 30k --configs $HEADLINE --strict --outdir "$OUT"
  "$PY" evaluation/eval_real_ablation_suland.py --size l                                    --outdir "$OUT"
done
# sigma_within: 2nd seed-42 realization (separate base) for the 3 probe configs
export SSRR_SKIP_WITHIN=0
if [[ -d "$PWD/_within_rep/runs/detect" ]]; then
  export SSRR_RUN_SEED=42
  WR="$SSRR_EVAL/variance/within_rep"
  SSRR_RUNS_BASE="$PWD/_within_rep" "$PY" evaluation/eval_ablation_suland.py     --size l --datasize 30k --configs baseline t_10 --strict --outdir "$WR"
  SSRR_RUNS_BASE="$PWD/_within_rep" "$PY" evaluation/eval_real_ablation_suland.py --size l                                          --outdir "$WR"
else
  log "Optional within-run repeat not present; skipping within_rep evaluation"
  export SSRR_SKIP_WITHIN=1
fi
log "PART 2 eval done -> aggregating"

"$PY" analysis/make_variance_table.py
log "=== eval_variance.sh COMPLETE -> $SSRR_EVAL/variance/variance_table.csv (+ printed summary) ==="
fi
