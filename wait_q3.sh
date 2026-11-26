#!/bin/bash
# 等待 Q1 多seed队列结束后，自动跑 Q3 消融细化
cd /root/autodl-tmp/rf_amr_p0
PY=/root/miniconda3/bin/python
LOG=q3_ablation.log
echo "=== Q3 消融细化（等待Q1完成后自动启动）===" > $LOG
# 等待 Q1_DONE 标记
while ! grep -q 'Q1_DONE' queue.log; do
  if grep -q 'ALL' queue.log 2>/dev/null; then break; fi
  sleep 20
done
sleep 10
echo "=== Q3 启动 $(date +%H:%M:%S) ===" >> $LOG
# 2x2 消融矩阵：GRU开关 × 物理量开关（seed42，与主结果对齐）
$PY -u train_v2.py --epochs 40 --batch-size 512 --no-gru --no-phys-feat --tag abl_bare_s42 >> $LOG 2>&1
$PY -u train_v2.py --epochs 40 --batch-size 512 --no-phys-feat --tag abl_gruonly_s42 >> $LOG 2>&1
$PY -u train_v2.py --epochs 40 --batch-size 512 --no-gru --tag abl_physonly_s42 >> $LOG 2>&1
echo "Q3_DONE $(date +%H:%M:%S)" >> $LOG
