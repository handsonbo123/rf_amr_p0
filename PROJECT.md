> **Document status (added 2026-11-28).** This is the design note written at project start (2026-11-24). It records the plan, not the final implementation, and several items differ from the released code and the paper. Read it as project history only — the paper and the code in this repository are authoritative.

<details>
<summary>Known differences between this note and the final implementation</summary>

| Item | This note (2026-11-24 plan) | Final implementation / paper |
|---|---|---|
| Physics input | 4-D instantaneous amplitude/phase/frequency/normalised amplitude, 6-channel input | 29-D global statistics per record: 8 robust statistics, 4 fourth-order cumulants, 15 cyclostationary correlations, 2 permutation entropies |
| Physics path | sigmoid gate over time positions (PhysicsGate), per sample | global feature vector projected and concatenated; no per-sample gate (it degraded low-SNR accuracy, see Sec. I of the paper) |
| Auxiliary head | predicts the modulation label from the physics branch (CE) | regresses the 29-D physics vector from the temporal branch (MSE, lambda = 0.1) |
| Parameters | ~0.15 M (151,574 in the smoke test) | 194,408 with physics, 185,675 without |
| Split | 7 / 1.5 / 1.5 | 70 / 15 / 15 (154k / 33k / 33k), identical in effect |
| Experiment matrix E1-E9 | "pending AutoDL" | completed; see README for the exact commands |
| Code layout | `models/pgtnet.py`, `models/baselines.py`, `train.py` | `pgtnet_v2.py`, `train_v2.py`, `eval_cfo_*.py` |

</details>

---

# 方向1项目设计：物理引导轻量 Transformer 的低 SNR 调制识别

> 项目代号：RF-AMR-P0　|　建立日期：2026-11-24
> 目标期刊：IEEE Communications Letters / Signal Processing（免 APC）
> 一句话：用**物理信息 + 轻量注意力**解决低 SNR 下 AMR 掉点与泛化差的问题。

---

## 1. 研究问题与叙事（论文骨架）

| 层次 | 现有问题（问题来源） | 我们的方案（解决方案） |
|---|---|---|
| 性能 | 低 SNR（−10~0 dB）识别率骤降，存在 SNR wall | 时频双域表征 + 物理特征门控注入 |
| 效率 | Transformer 全局注意力 O(L²)，难边缘部署 | 局部窗口注意力 O(L·w)，参数量 ~0.15M |
| 泛化 | 纯数据驱动，换信道/换 SNR 就掉点 | 物理一致性辅助损失，抑制信道伪特征 |

**核心假设**：瞬时幅度/相位/频率是调制的物理不变量，显式引导可让模型在低 SNR 下更关注物理本质而非噪声，同时减少对数据量的依赖。

## 2. 模型设计（PGTNet）

```
输入 IQ(2,L) ──► IQ stem ──────────────┐
                                      ├─ concat ─► 物理门控 ─► Proj ─► [Window-Attn + FF]×4 ─► GAP ─► 分类头
物理特征(4,L) ─► Phys stem ───────────┘                              └─ 辅助头(物理一致性) ─► 辅助损失
```

- **IQ stem / Phys stem**：两层 1D 卷积提取局部特征
- **物理门控 PhysicsGate**：用物理特征生成 sigmoid 门控，抑制噪声主导的时隙（残差连接）
- **WindowAttention**：窗口 w=16 的局部注意力，复杂度从 O(128²) 降到 O(128×16)
- **辅助头**：从物理特征直接预测调制，强制物理表征含判别信息
- **损失**：L = CE(logits, y) + λ·CE(aux, y)，λ 默认 0.1

对照模型：`pgtnet_nophys`（去掉物理分支，验证物理模块贡献）、CNN / ResNet / LSTM / MCLDNN。

## 3. 数据集与划分

- **RML2016.10a**（DeepSig，CC BY-NC-SA 4.0）：11 种调制 × 20 个 SNR（−20~18 dB，2 dB 间隔）× 1000 样本 = 220,000 条，每条 128 点 IQ。
- **划分**：按 (调制, SNR) 分层，7:1.5:1.5（训练/验证/测试），固定 seed=42，保证各 SNR 下类别均衡。
- **物理特征**：从 IQ 计算瞬时幅度 A=√(I²+Q²)、相位 φ=atan2(Q,I)、频率 f=dφ/dt、归一化幅度，拼成 6 通道输入。

## 4. 实验矩阵（论文需要的全部实验）

| 编号 | 实验 | 目的 | 状态 |
|---|---|---|---|
| E0 | 代码连通性（合成数据冒烟） | 验证训练/评估/画图全链路 | ✅ 通过（3 ep, loss 2.24→1.62） |
| E0b | 真实数据子集端到端 | 用真实 RML 数据验证 | ✅ 通过（3 ep, loss 2.33→1.90, acc 9%→41%） |
| E1 | 基线 CNN/ResNet/LSTM/MCLDNN | 建立对比基准 | 模型已验证可构建，待 AutoDL 训练 |
| E2 | PGTNet（完整） | 主结果 | 待 AutoDL |
| E3 | PGTNet-nophys 消融 | 验证物理模块贡献 | 待 AutoDL |
| E4 | 注意力类型对比（window/linear/full） | 验证轻量化设计 | 待 AutoDL |
| E5 | λ 物理正则权重扫描（0/0.05/0.1/0.2/0.5） | 超参敏感性 | 待 AutoDL |
| E6 | 跨 SNR 泛化（训练只用高 SNR，测全 SNR） | 验证泛化主张 | 待 AutoDL |
| E7 | 低 SNR 专项（−10~0 dB） | 核心卖点 | 待 AutoDL |
| E8 | 多 seed（42/43/44）均值±方差 | 统计显著性 | 待 AutoDL |
| E9 | 参数量/FLOPs/推理时延 | 轻量化证据 | 部分完成：PGTNet 15.2万参数，CNN 11.6万、ResNet 54万、LSTM 53.7万 |

### 本地验证结果（2026-11-24，CPU，仅代码正确性验证，非论文结果）
- 合成数据冒烟：3 epoch，loss 2.2364→1.6181，val 0.409→0.592，SNR 曲线正常。
- 真实数据子集（每类每 SNR 仅 40 样本）：3 epoch，loss 2.3308→1.8951，val 0.091→0.414。
- 真实数据 SNR 分档（test）：−20 dB 约 0.11 单调升至 4 dB 约 0.68，符合物理预期，证明评估逻辑正确。
- 全部 6 个模型架构前向传播通过；PGTNet 参数量 151,574，轻量优势明确。
- ⚠️ 以上均为极小样本 + 3 epoch 的连通性验证，**不可作为论文性能结论**，完整结果须在 AutoDL GPU 上用全量 22 万样本 + 100 epoch 训练。

## 5. 评价指标

- **主指标**：Accuracy vs SNR 曲线（−20~18 dB）
- **次指标**：低 SNR 段（−10~0 dB）平均准确率、混淆矩阵、参数量、FLOPs、推理时延
- **统计**：3 seed 均值 ± 标准差

## 6. 代码结构与运行

```
rf_amr_p0/
├── config.py              # 配置 + CLI
├── data/data_utils.py     # 数据解析/物理特征/分层划分
├── models/baselines.py    # CNN/ResNet/LSTM/MCLDNN
├── models/pgtnet.py       # 我们的模型
├── train.py               # 训练 + SNR 分档评估 + 画图
├── data/RML2016.10a.npz   # 预处理数据
└── results/ figures/      # 结果与图
```

```bash
# 本地 CPU 冒烟（已做）
python train.py --smoke --model pgtnet --epochs 3 --device cpu --tag smoke

# AutoDL GPU 完整训练（示例）
python train.py --model pgtnet --epochs 100 --batch-size 256 --device cuda --tag pgtnet_s42
python train.py --model pgtnet_nophys --epochs 100 --batch-size 256 --device cuda --tag nophys_s42
python train.py --model cnn --epochs 100 --batch-size 256 --device cuda --tag cnn_s42
```

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| CPU 太慢，无法本地完整训练 | 本地只做冒烟验证，完整训练放 AutoDL GPU |
| 官方数据源要邮箱验证 | 已用 GitCode 镜像获取标准 11 类数据（校验 220 键 ✓） |
| RML 数据集较老，创新点可能被质疑 | 强调物理引导的普适性，补 RadiML2018 或真实数据验证 |
| 物理辅助损失不收敛 | λ 扫描 + 消融，必要时改为主干特征一致性正则 |
