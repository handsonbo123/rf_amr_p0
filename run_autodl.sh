#!/bin/bash
# AutoDL GPU 完整实验一键脚本
# 用法：bash run_autodl.sh
# 前置：把整个 rf_amr_p0 目录上传到 AutoDL，GPU 环境装 torch/numpy/scipy/scikit-learn

cd "$(dirname "$0")"
set -e

# 若 AutoDL 上没有预处理数据，先解析（约 30 秒）
if [ ! -f data/RML2016.10a.npz ]; then
  echo "[setup] 解析原始 pickle ..."
  python3 data/data_utils.py data/extracted/10a/RML2016.10a_dict.pkl data/RML2016.10a.npz
fi

EPOCHS=100
BS=256
COMMON="--epochs $EPOCHS --batch-size $BS --device cuda"

echo "=== E1: 基线 CNN ==="
python3 train.py --model cnn $COMMON --tag cnn_s42

echo "=== E1: 基线 ResNet ==="
python3 train.py --model resnet $COMMON --tag resnet_s42

echo "=== E2: PGTNet 完整（物理+窗口注意力） ==="
python3 train.py --model pgtnet --attn window $COMMON --tag pgtnet_s42

echo "=== E3: 消融 无物理 ==="
python3 train.py --model pgtnet_nophys $COMMON --tag nophys_s42

echo "=== E4: 消融 全注意力 ==="
python3 train.py --model pgtnet --attn full $COMMON --tag fullattn_s42

echo "=== E5: 物理正则权重扫描 ==="
for L in 0.05 0.2 0.5; do
  python3 train.py --model pgtnet --attn window $COMMON --lambda-phys $L --tag lambda_${L}
done

echo "=== E8: 多 seed ==="
for S in 43 44; do
  python3 train.py --model pgtnet --attn window $COMMON --seed $S --tag pgtnet_s${S}
done

echo "=== ALL DONE ==="
ls -lh results/ figures/
