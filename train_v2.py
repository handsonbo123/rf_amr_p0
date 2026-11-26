"""PGTNet v2 训练：鲁棒物理统计量 + 时序建模 + 物理一致性正则

关键修复（v1 -> v2）：
  - 物理特征: 逐点瞬时值(4,L) -> 全局鲁棒统计量(8,)
  - 注入方式: 逐点门控调制主干 -> 拼接分类头（不污染时序特征）
  - 时序建模: 仅窗口注意力 -> +BiGRU（LSTM 是最佳基线）
  - 物理损失: CE辅助分类 -> 统计量回归一致性(MSE)
"""
import sys, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import build_parser, resolve_device, MODS, RESULT_DIR, FIG_DIR
from data.data_utils import (load_npz, physical_features, robust_physics_features,
                             enhanced_physics_features, split_indices, perturb_iq)
from models import pgtnet_v2


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, Xg, Pg, yg, idx, sg, device, bs=2048):
    model.eval()
    correct, total = {}, {}
    for i in range(0, len(idx), bs):
        sub = idx[i:i + bs]
        out = model(Xg[sub], Pg[sub] if Pg is not None else None)
        if isinstance(out, tuple):
            out = out[0]
        pred = out.argmax(1)
        ys, ps, ss = yg[sub].cpu().numpy(), pred.cpu().numpy(), sg[sub].cpu().numpy()
        for s, yy, pp in zip(ss, ys, ps):
            s = int(s)
            correct[s] = correct.get(s, 0) + int(yy == pp)
            total[s] = total.get(s, 0) + 1
    return {s: correct.get(s, 0) / max(total.get(s, 1), 1) for s in sorted(total)}


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device("cuda")
    assert device.type == "cuda"

    Xnp, ynp, snp = load_npz(args.data)
    itr_np, iva_np, ite_np = split_indices(
        ynp, snp, (args.train_ratio, args.val_ratio), seed=args.split_seed, smoke=args.smoke)
    if args.split_seed != args.seed:
        print(f"[info] split fixed @seed={args.split_seed}, train shuffle @seed={args.seed}", flush=True)
    print(f"[info] data={Xnp.shape} split={len(itr_np)}/{len(iva_np)}/{len(ite_np)}", flush=True)

    use_phys = args.phys_feat
    phys_dim = 0
    mu = std = None
    if use_phys:
        if args.phys_v3:
            pf = enhanced_physics_features(Xnp)    # (N, 29) 增强特征
            fname = "enhanced v3"
        else:
            pf = robust_physics_features(Xnp)      # (N, 8) 鲁棒统计量
            fname = "robust v2"
        phys_dim = pf.shape[1]
        # 标准化（用训练集统计）
        mu, std = pf[itr_np].mean(0), pf[itr_np].std(0) + 1e-6
        pf = (pf - mu) / std
        print(f"[info] {fname} phys feat: {pf.shape} (standardized)", flush=True)
    else:
        pf = None

    # ---- CFO 训练增广（路线2）----
    # 仅对训练集副本施加 CFO 并重算物理特征（CFO 破坏循环平稳结构，特征必须跟着变），
    # 标准化沿用训练集 mu/std；验证/测试集索引与数据完全不动。
    if args.cfo_aug:
        aug_x, aug_y, aug_s, aug_p = [], [], [], []
        for k in range(args.cfo_aug_copies):
            xa = perturb_iq(Xnp[itr_np], 'cfo', args.cfo_aug_level,
                            seed=args.seed + 1000 + k)
            aug_x.append(xa)
            aug_y.append(ynp[itr_np]); aug_s.append(snp[itr_np])
            if use_phys:
                pa = (enhanced_physics_features(xa) if args.phys_v3
                      else robust_physics_features(xa))
                aug_p.append((pa - mu) / std)
        n_orig = len(Xnp)
        Xnp = np.concatenate([Xnp] + aug_x, 0)
        ynp = np.concatenate([ynp] + aug_y, 0)
        snp = np.concatenate([snp] + aug_s, 0)
        aug_idx = np.concatenate([
            np.arange(n_orig + k * len(itr_np), n_orig + (k + 1) * len(itr_np))
            for k in range(args.cfo_aug_copies)])
        itr_np = np.concatenate([itr_np, aug_idx])
        if use_phys:
            pf = np.concatenate([pf] + aug_p, 0)
        print(f"[info] CFO aug: copies={args.cfo_aug_copies} level={args.cfo_aug_level} "
              f"train_n={len(itr_np)} (val={len(iva_np)} test={len(ite_np)} untouched)", flush=True)

    # IQ / 物理特征常驻显存
    Xg = torch.from_numpy(Xnp).to(device)
    yg = torch.from_numpy(ynp.astype(np.int64)).to(device)
    sg = torch.from_numpy(snp.astype(np.int64)).to(device)
    itr, iva, ite = (torch.from_numpy(x).to(device) for x in (itr_np, iva_np, ite_np))
    Pg = torch.from_numpy(pf).to(device) if use_phys else None

    n_classes = args.num_classes if args.num_classes > 0 else int(ynp.max()) + 1
    model = pgtnet_v2.PGTNetV2(
        num_classes=n_classes, phys_dim=phys_dim,
        embed_dim=args.embed_dim, depth=args.depth, heads=args.n_heads,
        use_phys=use_phys, phys_aux=use_phys, use_gru=args.use_gru).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[info] model=PGTNetV2 params={nparam:,} phys={use_phys}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    best_acc, best_ep, history = 0.0, -1, []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = itr[torch.randperm(len(itr), device=device)]
        loss_sum = 0.0
        for i in range(0, len(perm), args.batch_size):
            sub = perm[i:i + args.batch_size]
            out = model(Xg[sub], Pg[sub] if Pg is not None else None)
            if isinstance(out, tuple):
                logits, pred_phys, true_phys = out
                loss = ce(logits, yg[sub]) + args.lambda_phys * mse(pred_phys, true_phys)
            else:
                loss = ce(out, yg[sub])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(sub)
        sched.step()

        acc_map = evaluate(model, Xg, Pg, yg, iva, sg, device)
        mean_acc = float(np.mean(list(acc_map.values())))
        low = float(np.mean([acc_map[s] for s in acc_map if -10 <= s <= 0] or [0]))
        history.append({"ep": ep, "loss": round(loss_sum / len(itr), 4),
                        "val_mean": round(mean_acc, 4), "val_lowsnr": round(low, 4)})
        if mean_acc > best_acc:
            best_acc, best_ep = mean_acc, ep
            torch.save({"model": model.state_dict(), "args": vars(args), "ep": ep},
                       RESULT_DIR / f"best_v2_{args.tag or 'run'}.pt")
        if ep <= 3 or ep % 5 == 0 or ep == args.epochs:
            print(f"[ep {ep:3d}] loss={loss_sum/len(itr):.4f} val={mean_acc:.4f} "
                  f"lowsnr={low:.4f} best={best_acc:.4f}@{best_ep} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    ck = torch.load(RESULT_DIR / f"best_v2_{args.tag or 'run'}.pt",
                    map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    test_map = evaluate(model, Xg, Pg, yg, ite, sg, device)
    low_test = float(np.mean([test_map[s] for s in test_map if -10 <= int(s) <= 0]))
    summary = {"model": "PGTNetV2", "tag": args.tag, "phys": use_phys,
               "gru": args.use_gru, "seed": args.seed, "split_seed": args.split_seed,
               "data": str(args.data),
               "lambda": args.lambda_phys, "params": nparam, "best_epoch": best_ep,
               "val_mean": best_acc, "test_mean": float(np.mean(list(test_map.values()))),
               "test_lowsnr": low_test,
               "test_snr_map": {str(k): round(v, 4) for k, v in test_map.items()},
               "history": history}
    fp = RESULT_DIR / f"result_v2_{args.tag or 'run'}.json"
    with open(fp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] test={summary['test_mean']:.4f} lowSNR={low_test:.4f} "
          f"best_ep={best_ep} params={nparam:,} total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
