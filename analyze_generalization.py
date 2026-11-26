"""泛化实验结果分析：G1 SNR外推 + G2/G3 信道扰动配对"""
import json, os
import numpy as np

R = "results"

def L(tag):
    fp = os.path.join(R, f"result_gen_{tag}.json")
    return json.load(open(fp))

print("=" * 70)
print("G1: SNR 外推 —— 训练 SNR>=-4，未见 -20~-6 低 SNR 段")
print("=" * 70)
p = L("gen_extrap_phys_s42")
n = L("gen_extrap_nophys_s42")
print(f"有物理: test={p['test_mean']:.4f} lowSNR={p['test_lowsnr']:.4f} "
      f"unseen段={p['unseen_snr_acc']:.4f}")
print(f"无物理: test={n['test_mean']:.4f} lowSNR={n['test_lowsnr']:.4f} "
      f"unseen段={n['unseen_snr_acc']:.4f}")
print(f"配对 Δ: test={p['test_mean']-n['test_mean']:+.4f}  "
      f"lowSNR={p['test_lowsnr']-n['test_lowsnr']:+.4f}  "
      f"unseen={p['unseen_snr_acc']-n['unseen_snr_acc']:+.4f}")
print("\n未见 SNR 段逐档 (有物理 vs 无物理):")
for s in p["unseen_snrs"]:
    pv = p["test_snr_map"].get(str(s), float("nan"))
    nv = n["test_snr_map"].get(str(s), float("nan"))
    print(f"  {s:4d}dB: {pv:.4f} vs {nv:.4f}  Δ={pv-nv:+.4f}")

print()
print("=" * 70)
print("G2/G3: 信道扰动鲁棒性 —— 掉点越小越鲁棒")
print("=" * 70)
for label, pt, nt in [
    ("相位噪声(0.2)", "gen_pn_phys_s42", "gen_pn_nophys_s42"),
    ("CFO(0.01)", "gen_cfo_phys_s42", "gen_cfo_nophys_s42"),
]:
    p, n = L(pt), L(nt)
    print(f"\n[{label}]")
    print(f"  有物理: clean={p['clean_mean']:.4f} → pert={p['test_mean']:.4f}  "
          f"掉点={p['drop_mean']:+.4f} (low {p['drop_lowsnr']:+.4f})")
    print(f"  无物理: clean={n['clean_mean']:.4f} → pert={n['test_mean']:.4f}  "
          f"掉点={n['drop_mean']:+.4f} (low {n['drop_lowsnr']:+.4f})")
    print(f"  配对: 有物理比无物理 少掉 {n['drop_mean']-p['drop_mean']:+.4f} "
          f"(low {n['drop_lowsnr']-p['drop_lowsnr']:+.4f}) "
          f"| 扰动后绝对优势 Δtest={p['test_mean']-n['test_mean']:+.4f} "
          f"Δlow={p['test_lowsnr']-n['test_lowsnr']:+.4f}")
