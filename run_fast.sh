#!/bin/bash
# GPU 高效实验矩阵（train_fast：全量数据常驻显存，utilization 90%+）
cd /root/autodl-tmp/rf_amr_p0
PY=/root/miniconda3/bin/python
set -e

echo "=== 环境 ==="
$PY -c 'import torch; print("torch",torch.__version__,"cuda",torch.cuda.is_available())'

MODE=${1:-full}
if [ "$MODE" = "quick" ]; then
  echo "=== 快速验证 5 epoch ==="
  $PY -u train_fast.py --model pgtnet --epochs 5 --batch-size 256 --tag fast_quick
  exit 0
fi

E=40
B=512

echo "=== E1 CNN 基线 ==="
$PY -u train_fast.py --model cnn --epochs $E --batch-size $B --tag cnn_s42
echo "=== E1 ResNet 基线 ==="
$PY -u train_fast.py --model resnet --epochs $E --batch-size $B --tag resnet_s42
echo "=== E1 LSTM 基线 ==="
$PY -u train_fast.py --model lstm --epochs $E --batch-size $B --tag lstm_s42
echo "=== E2 PGTNet 完整 ==="
$PY -u train_fast.py --model pgtnet --attn window --epochs $E --batch-size $B --tag pgtnet_s42
echo "=== E3 消融 无物理 ==="
$PY -u train_fast.py --model pgtnet_nophys --epochs $E --batch-size $B --tag nophys_s42
echo "=== E4 消融 全注意力 ==="
$PY -u train_fast.py --model pgtnet --attn full --epochs $E --batch-size $B --tag fullattn_s42
echo "=== E5 λ扫描 ==="
for L in 0.05 0.2 0.5; do
  $PY -u train_fast.py --model pgtnet --attn window --epochs $E --batch-size $B --lambda-phys $L --tag lambda_${L}
done
echo "=== E8 多 seed ==="
for S in 43 44; do
  $PY -u train_fast.py --model pgtnet --attn window --epochs $E --batch-size $B --seed $S --tag pgtnet_s${S}
done
echo "=== ALL DONE ==="
ls -lh results/*.json
