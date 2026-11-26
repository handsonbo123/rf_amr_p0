"""全局配置 + CLI 参数 —— RML 低SNR调制识别 P0 实验

叙事主线：物理信息引导的轻量 Transformer 解决低 SNR 下的 SNR wall 与泛化问题。
"""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
for d in (RESULT_DIR, FIG_DIR):
    d.mkdir(exist_ok=True)

# RML2016.10a 的 one-hot 列顺序（务必与数据集一致）
MODS = ["8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK",
        "PAM4", "QAM16", "QAM64", "QPSK", "WBFM"]
NUM_CLASSES = len(MODS)
SNRS = list(range(-20, 20, 2))  # -20..18, 共 20 档
IN_LEN = 128


def build_parser():
    p = argparse.ArgumentParser("RF-AMR P0")
    # 数据
    p.add_argument("--data", type=str, default=str(DATA_DIR / "RML2016.10a.npz"),
                   help="预处理后的 .npz 路径")
    p.add_argument("--num-classes", type=int, default=0,
                   help="类别数，0=自动从标签推断（RadioML2018 用24类）")
    p.add_argument("--smoke", action="store_true",
                   help="CPU 冒烟测试：只取少量样本/epoch，验证代码可跑通")
    p.add_argument("--real-subset", action="store_true",
                   help="用真实数据但每(类,SNR)只取少量样本，CPU快速端到端验证")
    p.add_argument("--snr-min", type=int, default=-20)
    p.add_argument("--snr-max", type=int, default=18)
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.15)
    # 模型
    p.add_argument("--model", type=str, default="pgtnet",
                   choices=["cnn", "resnet", "lstm", "mclldnn", "pgtnet", "pgtnet_nophys"])
    p.add_argument("--phys-feat", action="store_true", default=True,
                   help="启用物理特征引导（PGTNet 默认开）")
    p.add_argument("--no-phys-feat", dest="phys_feat", action="store_false")
    p.add_argument("--no-gru", dest="use_gru", action="store_false", default=True,
                   help="消融：关闭BiGRU时序分支")
    p.add_argument("--phys-v3", action="store_true",
                   help="用增强物理特征v3(29维:累积量+循环平稳+排列熵)替代v2的8维")
    p.add_argument("--attn", type=str, default="window", choices=["window", "linear", "full"],
                   help="注意力类型：window=局部窗口(线性复杂度), full=标准自注意力")
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    # 训练
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42,
                   help="训练随机种子（初始化/shuffle）")
    p.add_argument("--split-seed", type=int, default=42,
                   help="数据划分种子；固定它可让不同seed共享同一test集，做公平配对比较")
    p.add_argument("--lambda-phys", type=float, default=0.1,
                   help="物理一致性正则权重")
    # CFO 训练增广（路线2：修复泛化实验 CFO 翻负）
    p.add_argument("--cfo-aug", action="store_true",
                   help="训练时把 CFO 扰动副本拼入训练集（仅训练集，测试集不动）")
    p.add_argument("--cfo-aug-level", type=float, default=0.01,
                   help="增广的归一化频偏上限 cycles/sample（与测试扰动一致）")
    p.add_argument("--cfo-aug-copies", type=int, default=1,
                   help="每条训练样本生成的 CFO 增广副本数")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--tag", type=str, default="", help="实验标签，用于结果文件名")
    return p


def resolve_device(name):
    import torch
    if name == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
