#!/bin/bash
# 剩余泛化实验队列：G1无物理 + G2/G3 相位噪声/CFO 有物理无物理配对
# 已完成：gen_extrap_phys_s42（有物理SNR外推）
cd /root/autodl-tmp/rf_amr_p0
PY=/root/miniconda3/bin/python
mkdir -p logs results
echo "=== queue start $(date) ===" | tee logs/queue_gen.log

run() {
  local tag="$1"; shift
  echo "[$(date +%H:%M:%S)] START $tag" | tee -a logs/queue_gen.log
  $PY gen_eval.py "$@" --tag "$tag" 2>&1 | tee "logs/${tag}.log"
  echo "[$(date +%H:%M:%S)] DONE  $tag" | tee -a logs/queue_gen.log
}

# G1 SNR外推 无物理（有物理已完成）
run gen_extrap_nophys_s42 --mode snr_extrap --train-snr-min -4 --no-phys-feat

# G2 相位噪声 配对
run gen_pn_phys_s42    --mode perturb --perturb phase_noise --level 0.2 --phys-v3
run gen_pn_nophys_s42  --mode perturb --perturb phase_noise --level 0.2 --no-phys-feat

# G3 CFO 配对
run gen_cfo_phys_s42   --mode perturb --perturb cfo --level 0.01 --phys-v3
run gen_cfo_nophys_s42 --mode perturb --perturb cfo --level 0.01 --no-phys-feat

echo "=== queue end $(date) ===" | tee -a logs/queue_gen.log
# 全部 6 组齐后自动汇总
$PY analyze_generalization.py 2>&1 | tee logs/analysis_generalization.log
