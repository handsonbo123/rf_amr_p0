"""训练脚本 —— 支持基线/PGTNet、SNR分层评估、物理一致性正则

用法：
  # 合成数据冒烟测试（CPU，验证代码）
  python train.py --smoke --model pgtnet --epochs 3 --device cpu
  # 真实数据（AutoDL GPU）
  python train.py --model pgtnet --epochs 100 --device cuda --tag pgtnet_s42
"""
import sys
import time
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import build_parser, resolve_device, MODS, SNRS, RESULT_DIR, FIG_DIR
from data.data_utils import load_npz, ModDataset, split_indices, physical_features
from models import baselines, pgtnet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_synthetic(n_per=40, seed=42):
    """生成合成 IQ 数据用于冒烟测试（代码连通性验证，不代表真实性能）"""
    rng = np.random.default_rng(seed)
    X, y, z = [], [], []
    L = 128
    for c in range(len(MODS)):
        for s in SNRS:
            # 简单的复正弦 + 噪声，幅度/相位随类别变化，保证可学习
            t = np.arange(L)
            for _ in range(n_per):
                ph = rng.uniform(0, 2 * np.pi)
                freq = 0.05 * (c % 4)
                sig = (0.6 + 0.05 * c) * np.exp(1j * (2 * np.pi * freq * t + ph))
                noise = rng.normal(0, 10 ** (-s / 20), L) + 1j * rng.normal(0, 10 ** (-s / 20), L)
                iq = sig + noise
                X.append(np.stack([iq.real, iq.imag]).astype(np.float32))
                y.append(c); z.append(s)
    return np.array(X), np.array(y, dtype=np.int64), np.array(z, dtype=np.int16)


def build_model(args, device):
    common = dict(num_classes=len(MODS))
    if args.model == "cnn":
        m = baselines.CNN1D(in_ch=6 if args.phys_feat else 2, **common)
    elif args.model == "resnet":
        m = baselines.ResNet1D(in_ch=6 if args.phys_feat else 2, **common)
    elif args.model == "lstm":
        m = baselines.LSTMModel(in_ch=6 if args.phys_feat else 2, **common)
    elif args.model == "mclldnn":
        m = baselines.MCLDNN(in_ch=6 if args.phys_feat else 2, **common)
    elif args.model in ("pgtnet", "pgtnet_nophys"):
        np_ = args.model == "pgtnet_nophys"
        m = pgtnet.PGTNet(in_ch=2 if np_ else 6, embed_dim=args.embed_dim,
                          depth=args.depth, heads=args.n_heads, attn_type=args.attn,
                          use_phys=not np_, phys_aux=args.phys_feat and not np_, **common)
    else:
        raise ValueError(args.model)
    return m.to(device)


def snr_accuracy(model, loader, device, snr_arr):
    """按 SNR 分档统计准确率（论文核心图：Accuracy vs SNR）"""
    model.eval()
    correct = {}
    total = {}
    with torch.no_grad():
        for x, y, s in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if isinstance(out, tuple):
                out = out[0]
            pred = out.argmax(1)
            for si, c, p in zip(s.numpy(), y.cpu().numpy(), pred.cpu().numpy()):
                si = int(si)
                correct[si] = correct.get(si, 0) + int(c == p)
                total[si] = total.get(si, 0) + 1
    return {s: correct.get(s, 0) / max(total.get(s, 1), 1) for s in sorted(total)}


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"[info] device={device} model={args.model} smoke={args.smoke}")

    # ---- 数据
    if args.smoke:
        X, y, z = make_synthetic(n_per=40, seed=args.seed)
        print(f"[info] synthetic data: X={X.shape}")
    else:
        X, y, z = load_npz(args.data)
        print(f"[info] real data: X={X.shape}")

    # real-subset 用真实数据但大幅降采样，便于 CPU 端到端验证
    subset = args.smoke or args.real_subset
    idx_tr, idx_va, idx_te = split_indices(
        y, z, (args.train_ratio, args.val_ratio), seed=args.seed, smoke=subset)
    print(f"[info] split: train={len(idx_tr)} val={len(idx_va)} test={len(idx_te)}")

    use_phys = args.phys_feat and args.model != "pgtnet_nophys"
    tr = ModDataset(X, y, z, idx_tr, use_phys=use_phys)
    va = ModDataset(X, y, z, idx_va, use_phys=use_phys)
    te = ModDataset(X, y, z, idx_te, use_phys=use_phys)

    # 需要 SNR 信息：重新构造带 snr 的 loader
    class SnrDataset(torch.utils.data.Dataset):
        def __init__(self, ds, snr_full, idx):
            self.ds, self.snr = ds, snr_full[idx]

        def __len__(self):
            return len(self.ds)

        def __getitem__(self, i):
            x, y = self.ds[i]
            return x, y, int(self.snr[i])

    # GPU 环境用多 worker + pin_memory 提升吞吐；CPU 冒烟保持 0 worker
    nw = 4 if device.type == "cuda" else 0
    pin = device.type == "cuda"
    trl = DataLoader(SnrDataset(tr, z, idx_tr), batch_size=args.batch_size,
                     shuffle=True, num_workers=nw, pin_memory=pin, drop_last=False)
    val = DataLoader(SnrDataset(va, z, idx_va), batch_size=args.batch_size,
                     num_workers=nw, pin_memory=pin)
    tel = DataLoader(SnrDataset(te, z, idx_te), batch_size=args.batch_size,
                     num_workers=nw, pin_memory=pin)

    # ---- 模型 / 优化
    model = build_model(args, device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[info] params = {nparam:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    best_acc, best_ep = 0.0, -1
    history = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y, _ in trl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            if isinstance(out, tuple):
                logits, aux = out
                loss = ce(logits, y) + args.lambda_phys * ce(aux, y)
            else:
                logits, loss = out, ce(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y); n += len(y)
        sched.step()

        acc_map = snr_accuracy(model, val, device, z)
        mean_acc = float(np.mean(list(acc_map.values())))
        low_snr = float(np.mean([acc_map[s] for s in acc_map if -10 <= s <= 0] or [0]))
        history.append({"ep": ep, "loss": loss_sum / max(n, 1),
                        "val_mean": mean_acc, "val_lowsnr": low_snr,
                        "snr_map": {str(k): round(v, 4) for k, v in acc_map.items()}})
        if mean_acc > best_acc:
            best_acc, best_ep = mean_acc, ep
            torch.save({"model": model.state_dict(), "args": vars(args), "ep": ep},
                       RESULT_DIR / f"best_{args.model}_{args.tag or 'run'}.pt")
        if ep <= 3 or ep % 10 == 0:
            print(f"[ep {ep:3d}] loss={loss_sum/max(n,1):.4f} val_mean={mean_acc:.4f} "
                  f"low_snr={low_snr:.4f} best={best_acc:.4f}@{best_ep} ({time.time()-t0:.0f}s)")

    # ---- 测试
    ckpt = torch.load(RESULT_DIR / f"best_{args.model}_{args.tag or 'run'}.pt",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_map = snr_accuracy(model, tel, device, z)
    test_mean = float(np.mean(list(test_map.values())))
    summary = {"model": args.model, "tag": args.tag, "params": nparam,
               "best_epoch": best_ep, "val_mean": best_acc,
               "test_mean": test_mean, "test_snr_map": {str(k): round(v, 4) for k, v in test_map.items()},
               "history": history}
    fp = RESULT_DIR / f"result_{args.model}_{args.tag or 'run'}.json"
    with open(fp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] test_mean={test_mean:.4f}  result -> {fp}  total={time.time()-t0:.0f}s")

    # ---- SNR 曲线图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ss = sorted(test_map.keys())
        plt.figure(figsize=(7, 4.5))
        plt.plot(ss, [test_map[s] for s in ss], "o-", label=f"{args.model} test")
        plt.xlabel("SNR (dB)"); plt.ylabel("Accuracy"); plt.grid(True, alpha=.3)
        plt.title(f"AMR Accuracy vs SNR ({args.model})"); plt.legend()
        plt.savefig(FIG_DIR / f"snr_curve_{args.model}_{args.tag or 'run'}.png", dpi=150)
        plt.close()
        print(f"[fig] saved SNR curve")
    except Exception as e:
        print(f"[warn] plot failed: {e}")


if __name__ == "__main__":
    main()
