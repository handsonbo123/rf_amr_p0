#!/bin/bash
# 3-seed replication of the CFO-augmented group (seeds 43 and 44; seed 42 comes
# from run_cfo_aug.sh). Batch size is pinned to 512 for the same reason as there.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p logs
echo "=== cfo 3seed queue start $(date) ===" | tee logs/cfo_3seed_queue.log

run() {
  local tag="$1"; shift
  echo "[$(date +%H:%M:%S)] START $tag" | tee -a logs/cfo_3seed_queue.log
  $PY train_v2.py "$@" --tag "$tag" 2>&1 | tee "logs/${tag}.log"
  echo "[$(date +%H:%M:%S)] DONE  $tag" | tee -a logs/cfo_3seed_queue.log
}

# s43
run cfoaug_phys_s43 --phys-v3 --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --batch-size 512 --split-seed 42 --seed 43
run cfoaug_nophys_s43 --no-phys-feat --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --batch-size 512 --split-seed 42 --seed 43
# s44
run cfoaug_phys_s44 --phys-v3 --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --batch-size 512 --split-seed 42 --seed 44
run cfoaug_nophys_s44 --no-phys-feat --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --batch-size 512 --split-seed 42 --seed 44

echo "=== cfo 3seed queue end $(date) ===" | tee -a logs/cfo_3seed_queue.log
# three-seed review once all six checkpoints exist
$PY eval_cfo_3seed.py 2>&1 | tee logs/cfo_3seed_review.log
