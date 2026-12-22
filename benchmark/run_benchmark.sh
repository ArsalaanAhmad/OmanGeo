#!/usr/bin/env bash
# Run the full benchmark: every model x target x seed -> train, predict, evaluate; then summarise.
# Safe to re-run: finished runs (metrics file present) are skipped, unfinished ones resume from last.pt.
#
#   bash benchmark/run_benchmark.sh                                  # everything (defaults below)
#   MODELS="unet_r34" TARGETS="fixed" SEEDS="0" bash benchmark/run_benchmark.sh
#   RUNS_ROOT=/content/drive/MyDrive/oman_runs bash benchmark/run_benchmark.sh   # keep runs on Google Drive
#
# Default plan: 3 seeds on the fixed split, 1 seed per CV fold (set CV_SEEDS="0 1 2" for the full grid).
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"unet_r34 deeplabv3plus_r50 segformer_b2"}
TARGETS=${TARGETS:-"fixed cv0 cv1 cv2 cv3 cv4"}
SEEDS=${SEEDS:-"0 1 2"}
CV_SEEDS=${CV_SEEDS:-"0"}
RUNS_ROOT=${RUNS_ROOT:-runs}
RF=${RF:-1}                      # also run the Random Forest baseline (CPU)
PY=${PY:-python}

for target in $TARGETS; do
  if [[ $target == fixed ]]; then seeds=$SEEDS; else seeds=$CV_SEEDS; fi
  for seed in $seeds; do
    if [[ $RF == 1 && ! -f $RUNS_ROOT/rf/$target/seed$seed/metrics_test.json ]]; then
      echo "=== rf | $target | seed $seed"
      $PY benchmark/rf_baseline.py --target "$target" --seed "$seed" --runs-root "$RUNS_ROOT"
    fi
    for model in $MODELS; do
      run=$RUNS_ROOT/$model/$target/seed$seed
      if [[ -f $run/metrics_test.json ]]; then echo "skip $run (done)"; continue; fi
      echo "=== $model | $target | seed $seed"
      $PY benchmark/train.py --config "benchmark/configs/$model.yaml" --target "$target" --seed "$seed" --runs-root "$RUNS_ROOT"
      if [[ $target == fixed ]]; then
        $PY benchmark/predict.py --run "$run" --split probe
      fi
      $PY benchmark/predict.py --run "$run" --split test
      # finished: drop optimizer state from last.pt (~3x smaller) so many runs fit in free Drive space
      $PY -c "import torch,sys; p=sys.argv[1]; c=torch.load(p,map_location='cpu',weights_only=False); torch.save({'model':c['model'],'epoch':c.get('epoch')},p)" "$run/last.pt"
    done
  done
done

$PY benchmark/summarize.py --runs-root "$RUNS_ROOT"
