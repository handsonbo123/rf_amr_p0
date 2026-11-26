"""数据解析 / 物理特征 / 分层划分

物理特征（瞬时幅度、相位、频率）是调制的物理不变量：
- 恒包络调制（PSK/FSK）vs 非恒包络（QAM/AM）的核心区分依据
- 相位跳变模式可直接区分 BPSK/QPSK/8PSK
把它们作为显式输入/辅助监督，就是"物理信息引导"的第一层落地。
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODS, SNRS, IN_LEN


# ---------------------------------------------------------------- 数据解析
def parse_raw_pickle(raw_path, out_path):
    """把 RML2016.10a 原始 pickle 转成统一 npz

    原始格式：dict[(mod, snr)] = ndarray(1000, 2, 128) + 'modulations'/ 'snrs' 键
    """
    with open(raw_path, "rb") as f:
        try:
            raw = pickle.load(f, encoding="latin1")
        except Exception:
            f.seek(0)
            raw = pickle.load(f)

    # 有些镜像不带 'modulations' 元数据键，直接从 (mod, snr) 键推断
    tuple_keys = [k for k in raw.keys() if isinstance(k, tuple)]
    if "modulations" in raw:
        mod_list = list(raw["modulations"])
    else:
        mod_list = sorted(set(k[0] for k in tuple_keys))
    print("[parse] modulations:", mod_list)
    # 统一到 config.MODS 顺序
    assert set(mod_list) == set(MODS), (set(mod_list) ^ set(MODS))

    Xs, Ys, Zs = [], [], []
    for mod in MODS:
        for snr in SNRS:
            arr = raw[(mod, snr)]           # (1000, 2, 128)
            n = arr.shape[0]
            Xs.append(arr.astype(np.float32))
            Ys.append(np.full(n, MODS.index(mod), dtype=np.int64))
            Zs.append(np.full(n, snr, dtype=np.int16))
    X = np.concatenate(Xs, 0)   # (220000, 2, 128)
    y = np.concatenate(Ys, 0)
    z = np.concatenate(Zs, 0)
    np.savez_compressed(out_path, X=X, y=y, snr=z)
    print(f"[parse] saved {out_path}  X={X.shape} y={y.shape} snr={z.shape}")
    return out_path


def load_npz(path):
    d = np.load(path)
    return d["X"], d["y"], d["snr"]


# ---------------------------------------------------------------- 物理特征
def physical_features(iq):
    """从 IQ 序列提取物理特征

    输入 iq: (..., 2, L)  —— I 通道在前, Q 通道在后
    输出 feat: (..., 4, L) —— [幅度, 相位, 频率, 归一化幅度]

    说明：
      幅度 A(t)=sqrt(I^2+Q^2) —— 包络，区分恒包络/非恒包络调制
      相位 P(t)=atan2(Q,I)    —— 相位跳变，区分 PSK 阶数
      频率 F(t)=dP/dt         —— 瞬时频率，区分 FSK / 频率调制
    """
    I, Q = iq[..., 0, :], iq[..., 1, :]
    eps = 1e-8
    amp = np.sqrt(I ** 2 + Q ** 2 + eps)
    phase = np.arctan2(Q, I)
    freq = np.diff(np.unwrap(phase, axis=-1), prepend=np.unwrap(phase, axis=-1)[..., :1])
    amp_norm = amp / (amp.mean(axis=-1, keepdims=True) + eps)
    feat = np.stack([amp, phase, freq, amp_norm], axis=-2)  # (..., 4, L)
    return feat.astype(np.float32)


def robust_physics_features(iq):
    """鲁棒物理统计量 (v2)：对噪声稳健的全局标量特征

    与 v1 逐点瞬时值不同，这里提取的是分布的高阶矩/形状统计量，
    在低 SNR 下更稳定（噪声趋于高斯，高阶矩能区分调制的结构差异）。

    输入 iq: (N, 2, L)
    输出 feat: (N, 8) —— 8 维物理统计量
      0-2: 幅度的变异系数、峰度、偏度（恒包络 vs QAM 的关键）
      3-4: 相位差的圆周方差、峰度（PSK 阶数）
      5-6: 功率的 4 阶/2 阶矩比（GFSK/CPFSK 恒包络性）
      7  : 频谱平坦度（噪声 vs 调制信号）
    """
    I, Q = iq[..., 0, :], iq[..., 1, :]
    L = iq.shape[-1]
    eps = 1e-8
    amp = np.sqrt(I ** 2 + Q ** 2 + eps)
    phase = np.arctan2(Q, I)

    # 幅度统计（沿时间轴）
    a_mean = amp.mean(-1, keepdims=True)
    a_std = amp.std(-1)
    cv = a_std / (a_mean.squeeze(-1) + eps)                      # 变异系数
    m2 = ((amp - a_mean) ** 2).mean(-1) + eps
    m3 = ((amp - a_mean) ** 3).mean(-1)
    m4 = ((amp - a_mean) ** 4).mean(-1)
    kurt = m4 / (m2 ** 2)                                         # 峰度
    skew = m3 / (m2 ** 1.5)                                       # 偏度

    # 相位差统计（圆周，抗相位模糊）
    dphase = np.diff(np.unwrap(phase, axis=-1), axis=-1)
    circ_var = 1 - np.abs(np.exp(1j * dphase).mean(-1))           # 圆周方差 0~1
    dp2 = (dphase ** 2).mean(-1) + eps
    dp4 = (dphase ** 4).mean(-1)
    dp_kurt = dp4 / (dp2 ** 2)

    # 功率矩比（恒包络性）
    p2 = (amp ** 2).mean(-1)
    p4 = (amp ** 4).mean(-1)
    power_ratio = p4 / (p2 ** 2 + eps)

    # 频谱平坦度的时域近似：信号功率 / 自相关能量
    # （避免 numpy 2.x 的 rfft dtype 兼容问题，物理上衡量信号的"噪声度"）
    power = (amp ** 2).mean(-1)
    ac = (amp[..., 1:] * amp[..., :-1]).mean(-1)
    spec_flat = power / (np.abs(ac) + eps)

    feat = np.stack([cv, kurt, skew, circ_var, dp_kurt, power_ratio,
                     spec_flat, np.log(a_mean.squeeze(-1) + eps)], axis=-1)
    return feat.astype(np.float32)   # (N, 8)


def enhanced_physics_features(iq, return_names=False):
    """增强物理特征 v3：在原8维鲁棒统计量上补充 AMR 经典强特征

    新增三类（共约 25 维），均对噪声稳健、纯时域实现（规避 numpy FFT dtype 坑）：
      - 4阶累积量 C40/C42：高斯噪声的高阶累积量≈0，天然抗噪；PSK 阶数判别力强
      - 循环平稳时域近似：对 z² 和 |z|² 的多 lag 自相关，反映符号速率/载波周期性
      - 排列熵：对时序排序模式的香农熵，衡量信号复杂度，对单调变换不变

    输入 iq: (N, 2, L)  输出: (N, 25)
    """
    I, Q = iq[..., 0, :], iq[..., 1, :]
    L = iq.shape[-1]
    eps = 1e-8
    base = robust_physics_features(iq)                    # (N, 8)
    z = I + 1j * Q
    p2 = (np.abs(z) ** 2).mean(-1) + eps                  # (N,)

    # --- 4阶累积量（用中心化复数信号；理论：噪声累积量→0）---
    zc = z - z.mean(-1, keepdims=True)
    m20 = (zc ** 2).mean(-1)
    m40 = (zc ** 4).mean(-1)
    m42 = (np.abs(zc) ** 4).mean(-1)
    c40 = (m40 - 3 * m20 ** 2) / (p2 ** 2 + eps)          # 复数 → 取实虚
    c42 = (m42 - np.abs(m20) ** 2 - 2 * p2 ** 2) / (p2 ** 2 + eps)
    cumulants = np.stack([c40.real, c40.imag, c42,
                          np.abs(c40)], axis=-1)           # (N, 4)

    # --- 循环平稳时域近似：z² 与 |z|² 的多 lag 自相关 ---
    # 噪声（零均值独立）的 lag>0 自相关≈0，调制信号的周期结构保留 → 抗噪且有判别力
    lags = [1, 2, 4, 8, 16]
    def acf(seq, lag):
        return (seq[..., lag:] * np.conj(seq[..., :-lag])).mean(-1)
    z2 = zc ** 2
    az2 = np.stack([acf(z2, l) for l in lags], axis=-1) / (p2[..., None] ** 2 + eps)
    ap2 = np.stack([acf(np.abs(zc) ** 2, l) for l in lags], axis=-1) / (p2[..., None] ** 2 + eps)
    cyc = np.concatenate([az2.real, az2.imag, ap2], axis=-1)   # (N, 15)

    # --- 排列熵（order=3，滑窗；对噪声稳健）---
    def perm_entropy(seq):
        # seq: (N, L) 实数；返回 (N,)
        a, b, c = seq[..., :-2], seq[..., 1:-1], seq[..., 2:]
        # 用三个比较位编码 6 种排列（相等情况并入相邻模式）
        p = (a < b).astype(np.int32) * 4 + (b < c).astype(np.int32) * 2 + (a < c).astype(np.int32)
        N = seq.shape[0]; nw = a.shape[-1]
        # 向量化 bincount
        counts = np.zeros((N, 8), dtype=np.float32)
        idx = (np.arange(N)[:, None] * 8 + p).ravel()
        counts += np.bincount(idx, minlength=N * 8).reshape(N, 8)
        prob = counts / max(nw, 1)
        pe = -(prob * np.log(prob + eps)).sum(-1) / np.log(6.0)
        return pe.astype(np.float32)

    pe_amp = perm_entropy(np.sqrt(I ** 2 + Q ** 2 + eps))  # (N,)
    pe_ph = perm_entropy(np.diff(np.unwrap(np.arctan2(Q, I), axis=-1), axis=-1))
    ent = np.stack([pe_amp, pe_ph], axis=-1)                # (N, 2)

    feat = np.concatenate([base, cumulants.astype(np.float32),
                           cyc.astype(np.float32), ent], axis=-1)   # (N, 29)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    if return_names:
        names = (['cv','kurt','skew','circvar','dpkurt','powratio','specflat','logamp']
                 + ['c40r','c40i','c42','abs_c40']
                 + [f'az2r_l{l}' for l in lags] + [f'az2i_l{l}' for l in lags]
                 + [f'ap2_l{l}' for l in lags]
                 + ['pe_amp','pe_phase'])
        return feat, names
    return feat.astype(np.float32)


# ---------------------------------------------------------------- 数据集
class ModDataset(Dataset):
    def __init__(self, X, y, snr, idx, use_phys=True):
        self.X = X[idx]
        self.y = y[idx]
        self.snr = snr[idx]
        self.use_phys = use_phys
        if use_phys:
            self.phys = physical_features(self.X)   # (N, 4, L)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])            # (2, L)
        y = torch.tensor(self.y[i], dtype=torch.long)
        if not self.use_phys:
            return x, y
        p = torch.from_numpy(self.phys[i])         # (4, L)
        return torch.cat([x, p], dim=0), y         # (6, L)


def split_indices(y, snr, ratios=(0.7, 0.15), seed=42, smoke=False):
    """按 (类别, SNR) 分层划分，保证各 SNR 下类别均衡"""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    r1, r2 = ratios
    for c in np.unique(y):
        for s in np.unique(snr):
            idx = np.where((y == c) & (snr == s))[0]
            rng.shuffle(idx)
            if smoke:
                idx = idx[:40]                     # 每 (类,SNR) 只取 40 条
            n = len(idx)
            n_tr, n_va = int(n * r1), int(n * r2)
            tr.extend(idx[:n_tr])
            va.extend(idx[n_tr:n_tr + n_va])
            te.extend(idx[n_tr + n_va:])
    return (np.array(tr), np.array(va), np.array(te))


# ---------------------------------------------------------------- 信道扰动（泛化实验）
def perturb_iq(iq, kind="phase_noise", level=0.15, seed=0):
    """对 IQ 样本 (N,2,L) 施加信道扰动，用于鲁棒性/泛化实验。

    kind:
      - phase_noise: 载波相位噪声 = 恒定相位偏移 + 样本内维纳随机游走
      - cfo:         载波频率偏移 = 线性相位斜坡（归一化频偏 cycles/sample）
      - gain:        平坦增益/幅度缩放
      - awgn:        额外加性高斯白噪声（按信号功率归一）
    level: 扰动强度（相位 rad / 归一化频偏 / 增益相对 std / 噪声相对 std）
    返回 float32 (N,2,L)，与输入同形状。
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(iq, dtype=np.float64).copy()
    N, _, L = x.shape
    z = x[:, 0, :] + 1j * x[:, 1, :]
    if kind == "phase_noise":
        phi0 = rng.normal(0, level, size=(N, 1))
        steps = rng.normal(0, level / np.sqrt(max(L, 1)), size=(N, L))
        phi = phi0 + np.cumsum(steps, axis=1)
        z = z * np.exp(1j * phi)
    elif kind == "cfo":
        df = rng.uniform(-level, level, size=(N, 1))  # cycles/sample
        t = np.arange(L)[None, :]
        z = z * np.exp(1j * 2 * np.pi * df * t)
    elif kind == "gain":
        g = 1.0 + rng.normal(0, level, size=(N, 1))
        z = z * g
    elif kind == "awgn":
        sig = np.sqrt(np.mean(np.abs(z) ** 2, axis=1, keepdims=True) + 1e-12)
        s = level * sig
        z = z + rng.normal(0, s, size=z.shape) + 1j * rng.normal(0, s, size=z.shape)
    else:
        raise ValueError(f"unknown perturb kind: {kind}")
    return np.stack([z.real, z.imag], axis=1).astype(np.float32)


if __name__ == "__main__":
    # 解析原始文件：python data_utils.py <raw.pkl> <out.npz>
    if len(sys.argv) == 3:
        parse_raw_pickle(sys.argv[1], sys.argv[2])
