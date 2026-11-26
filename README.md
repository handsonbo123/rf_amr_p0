# RF-AMR-P0 项目状态（2026-11-24）

物理引导轻量 Transformer 的低 SNR 调制识别 —— 方向1实验推进。

## 一句话状态
**设计与代码框架已完成，本地 CPU 端到端验证全部通过；完整训练待上传 AutoDL GPU 执行。**

## 已完成
1. **项目设计**：论文叙事（问题来源→解决方案）、模型架构 PGTNet、实验矩阵 E0–E9、评价指标、风险对策 → 见 `PROJECT.md`
2. **数据集**：获取标准 RML2016.10a（11 类 × 20 SNR × 1000 = 22 万样本），解析为 `data/RML2016.10a.npz`
3. **代码框架**：配置、数据解析/物理特征/分层划分、4 个基线 + PGTNet、训练/评估/画图脚本
4. **本地验证**（CPU）：
   - 合成数据冒烟 3 epoch：loss 2.24→1.62 ✓
   - 真实数据子集 3 epoch：loss 2.33→1.90，acc 9%→41% ✓
   - SNR 分档曲线单调上升（−20dB 0.11 → 4dB 0.68）符合物理预期 ✓
   - 6 个模型架构全部前向通过；PGTNet 参数 15.2 万 ✓

## 关键文件
| 文件 | 作用 |
|---|---|
| `PROJECT.md` | 完整项目设计与实验矩阵 |
| `config.py` | 配置 + 命令行参数 |
| `data/data_utils.py` | 数据解析、物理特征（幅度/相位/频率）、分层划分 |
| `models/pgtnet.py` | 我们的模型（物理门控 + 窗口注意力 + 辅助损失） |
| `models/baselines.py` | CNN/ResNet/LSTM/MCLDNN 基线 |
| `train.py` | 训练 + SNR 分档评估 + 画图 |
| `run_autodl.sh` | AutoDL 完整实验一键脚本 |
| `figures/snr_curve_*.png` | 已生成的 SNR 曲线（验证用） |

## 下一步（AutoDL GPU）
```bash
# 1. 把整个 rf_amr_p0 目录上传到 AutoDL（含 data/RML2016.10a.npz，约 200MB）
# 2. 在 GPU 环境执行
bash run_autodl.sh
# 脚本依次跑：CNN/ResNet 基线 → PGTNet → 无物理消融 → 全注意力消融 → λ 扫描 → 多 seed
```
预计单模型 100 epoch 在单卡约 10–20 分钟，全套约 2–3 小时。

## 论文产出路线
- 主结果图：PGTNet vs 基线的 Accuracy-SNR 曲线（E1/E2）
- 核心卖点图：低 SNR 段（−10~0dB）放大对比（E7）
- 消融表：物理模块 / 注意力类型 / λ 权重（E3/E4/E5）
- 轻量化证据：参数量/FLOPs/时延对比（E9）
- 统计严谨性：3 seed 均值±方差（E8）
- 目标期刊：IEEE Communications Letters（短文，审稿快）/ Signal Processing（免 APC）

## 注意
- 本地验证用的是极小样本 + 3 epoch，**仅为代码连通性验证，不是论文性能数据**。
- RML2016.10a 是 2016 年合成数据集，论文中需说明并补充跨数据集验证（如 RadioML2018 或真实采集）以应对审稿质疑。
