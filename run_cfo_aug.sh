#!/bin/bash
# 路线2：CFO 训练增广，验证能否把 G3 翻正的 Δtest 拉回正值
cd /root/autodl-tmp/rf_amr_p0
PY=/root/miniconda3/bin/python
mkdir -p logs
echo "=== cfo_aug queue start $(date) ===" | tee logs/cfo_aug_queue.log

run() {
  local tag="$1"; shift
  echo "[$(date +%H:%M:%S)] START $tag" | tee -a logs/cfo_aug_queue.log
  $PY train_v2.py "$@" --tag "$tag" 2>&1 | tee "logs/${tag}.log"
  echo "[$(date +%H:%M:%S)] DONE  $tag" | tee -a logs/cfo_aug_queue.log
}

# 有物理 v3 + CFO 增广
run cfoaug_phys_s42 --phys-v3 --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --split-seed 42 --seed 42
# 无物理 + CFO 增广（配对对照）
run cfoaug_nophys_s42 --no-phys-feat --cfo-aug --cfo-aug-level 0.01 --cfo-aug-copies 1 \
    --epochs 40 --split-seed 42 --seed 42

echo "=== cfo_aug queue end $(date) ===" | tee -a logs/cfo_aug_queue.log
# 训练完自动评估：增广前后在同一 CFO 测试集上配对
$PY eval_cfo_compare.py 2>&1 | tee logs/cfo_aug_compare.log
