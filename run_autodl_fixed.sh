#!/bin/bash
# AutoDL GPU 实验脚本（适配远程环境：python 在 /root/miniconda3/bin/）
# 用法：bash run_autodl_fixed.sh [quick|full]
cd /root/autodl-tmp/rf_amr_p0
PY=/root/miniconda3/bin/python
set -e

echo "=== 环境检查 ==="
$PY -c 'import torch,numpy,scipy,sklearn,matplotlib; print("torch",torch.__version__,"cuda",torch.cuda.is_available())'

MODE=${1:-quick}
EPOCHS=100
BS=256
COMMON="--epochs $EPOCHS --batch-size $BS --device cuda"

if [ "$MODE" = "quick" ]; then
  echo "=== 快速验证：真实数据子集 3 epoch（GPU，约1分钟）==="
  $PY train.py --real-subset --model pgtnet --epochs 5 --batch-size 128 --device cuda --tag gpu_quick
  echo "=== QUICK DONE ==="
  exit 0
fi

echo "=== FULL MODE：完整实验矩阵 ==="
echo "--- E1 基线 CNN ---"
$PY train.py --model cnn $COMMON --tag cnn_s42
echo "--- E1 基线 ResNet ---"
$PY train.py --model resnet $COMMON --tag resnet_s42
echo "--- E2 PGTNet 完整 ---"
$PY train.py --model pgtnet --attn window $COMMON --tag pgtnet_s42
echo "--- E3 消融 无物理 ---"
$PY train.py --model pgtnet_nophys $COMMON --tag nophys_s42
echo "--- E4 消融 全注意力 ---"
$PY train.py --model pgtnet --attn full $COMMON --tag fullattn_s42
echo "--- E5 λ 扫描 ---"
for L in 0.05 0.2 0.5; do
  $PY train.py --model pgtnet --attn window $COMMON --lambda-phys $L --tag lambda_${L}
done
echo "--- E8 多 seed ---"
for S in 43 44; do
  $PY train.py --model pgtnet --attn window $COMMON --seed $S --tag pgtnet_s${S}
done
echo "=== ALL DONE ==="
ls -lh results/ figures/
