#!/bin/bash
# CFO training augmentation, seed 42 (physics / no-physics pair).
# Reproduces the "After augmentation" group of Table IV and Fig. 3.
# Batch size is pinned to 512 because config.py defaults to 256; the main table,
# the ablation and the baselines were all trained at 512, so leaving this at the
# default would mix protocols.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p logs
echo "=== cfo_aug queue start $(date) ===" | tee logs/cfo_aug_queue.log

run() {
  local tag="$1"; shift
  echo "[$(date +%H:%M:%S)] START $tag" | tee -a logs/cfo_aug_queue.log
  $PY train_v2.py "$@" --tag "$tag" 2>&1 | tee "logs/${tag}.log"
  echo "[$(date +%H:%M:%S)] DONE  $tag" | tee -a logs/cfo_aug_queue.log
}

# with physics v3 + CFO augmentation
run cfoaug_phys_s42 --phys-v3 --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --batch-size 512 --split-seed 42 --seed 42
# without physics + CFO augmentation (paired control)
run cfoaug_nophys_s42 --no-phys-feat --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --batch-size 512 --split-seed 42 --seed 42

echo "=== cfo_aug queue end $(date) ===" | tee -a logs/cfo_aug_queue.log
# paired evaluation of both models on the same CFO-perturbed test set
$PY eval_cfo_compare.py 2>&1 | tee logs/cfo_aug_compare.log
