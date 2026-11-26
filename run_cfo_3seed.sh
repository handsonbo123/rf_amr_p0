#!/bin/bash
# 3-seed 复核：复用已有 s42，补训 s43/s44 的 CFO 增广组（phys/nophys）
cd /root/autodl-tmp/rf_amr_p0
PY=/root/miniconda3/bin/python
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
    --epochs 40 --split-seed 42 --seed 43
run cfoaug_nophys_s43 --no-phys-feat --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --split-seed 42 --seed 43
# s44
run cfoaug_phys_s44 --phys-v3 --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --split-seed 42 --seed 44
run cfoaug_nophys_s44 --no-phys-feat --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --split-seed 42 --seed 44

echo "=== cfo 3seed queue end $(date) ===" | tee -a logs/cfo_3seed_queue.log
# 6 个 checkpoint 齐后做 3-seed 复核评估
$PY eval_cfo_3seed.py 2>&1 | tee logs/cfo_3seed_review.log
