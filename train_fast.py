"""GPU 高效训练脚本：全量数据预加载进显存，消除 DataLoader 瓶颈

3090 24GB 显存，数据仅 ~500MB，全部常驻 GPU。
每个 epoch 直接在显存里按索引取 batch，GPU 利用率可达 90%+。
"""
import sys, time, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import build_parser, resolve_device, MODS, RESULT_DIR, FIG_DIR
from data.data_utils import load_npz, physical_features, split_indices
from models import baselines, pgtnet


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_model(args):
    nc = len(MODS)
    if args.model == "cnn":
        return baselines.CNN1D(in_ch=6 if args.phys_feat else 2, num_classes=nc)
    if args.model == "resnet":
        return baselines.ResNet1D(in_ch=6 if args.phys_feat else 2, num_classes=nc)
    if args.model == "lstm":
        return baselines.LSTMModel(in_ch=6 if args.phys_feat else 2, num_classes=nc)
    if args.model == "mclldnn":
        return baselines.MCLDNN(in_ch=6 if args.phys_feat else 2, num_classes=nc)
    if args.model in ("pgtnet", "pgtnet_nophys"):
        no = args.model == "pgtnet_nophys"
        return pgtnet.PGTNet(in_ch=2 if no else 6, embed_dim=args.embed_dim,
                             depth=args.depth, heads=args.n_heads, attn_type=args.attn,
                             use_phys=not no, phys_aux=args.phys_feat and not no,
                             num_classes=nc)
    raise ValueError(args.model)


@torch.no_grad()
def evaluate(model, X, y, idx, snr, device, bs=2048):
    model.eval()
    correct = {}
    total = {}
    for i in range(0, len(idx), bs):
        sub = idx[i:i + bs]
        out = model(X[sub])
        if isinstance(out, tuple):
            out = out[0]
        pred = out.argmax(1)
        ys = y[sub].cpu().numpy()
        ps = pred.cpu().numpy()
        ss = snr[sub].cpu().numpy()
        for s, yy, pp in zip(ss, ys, ps):
            s = int(s)
            correct[s] = correct.get(s, 0) + int(yy == pp)
            total[s] = total.get(s, 0) + 1
    return {s: correct.get(s, 0) / max(total.get(s, 1), 1) for s in sorted(total)}


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device("cuda")
    assert device.type == "cuda", "train_fast.py 需要 GPU"

    Xnp, ynp, snp = load_npz(args.data)
    idx_tr, idx_va, idx_te = split_indices(ynp, snp, (args.train_ratio, args.val_ratio),
                                           seed=args.seed, smoke=args.smoke)
    print(f"[info] data={Xnp.shape} split={len(idx_tr)}/{len(idx_va)}/{len(idx_te)}", flush=True)

    # 物理特征预计算（CPU 4秒），与 IQ 拼接成 6 通道
    if args.phys_feat and args.model != "pgtnet_nophys":
        pf = physical_features(Xnp)
        Xin = np.concatenate([Xnp, pf], axis=1)
    else:
        Xin = Xnp
    # 一次性搬到 GPU
    Xg = torch.from_numpy(Xin).to(device)
    yg = torch.from_numpy(ynp.astype(np.int64)).to(device)
    sg = torch.from_numpy(snp.astype(np.int64)).to(device)
    itr = torch.from_numpy(idx_tr).to(device)
    iva = torch.from_numpy(idx_va).to(device)
    ite = torch.from_numpy(idx_te).to(device)
    print(f"[info] data on GPU: {Xg.shape}, {Xg.element_size()*Xg.numel()/1e6:.0f} MB", flush=True)

    model = build_model(args).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[info] model={args.model} params={nparam:,} attn={args.attn}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()
    best_acc, best_ep, history = 0.0, -1, []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = itr[torch.randperm(len(itr), device=device)]
        loss_sum = 0.0
        for i in range(0, len(perm), args.batch_size):
            sub = perm[i:i + args.batch_size]
            out = model(Xg[sub])
            if isinstance(out, tuple):
                logits, aux = out
                loss = ce(logits, yg[sub]) + args.lambda_phys * ce(aux, yg[sub])
            else:
                loss = ce(out, yg[sub])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(sub)
        sched.step()

        acc_map = evaluate(model, Xg, yg, iva, sg, device)
        mean_acc = float(np.mean(list(acc_map.values())))
        low = float(np.mean([acc_map[s] for s in acc_map if -10 <= s <= 0] or [0]))
        history.append({"ep": ep, "loss": round(loss_sum / len(itr), 4),
                        "val_mean": round(mean_acc, 4), "val_lowsnr": round(low, 4)})
        if mean_acc > best_acc:
            best_acc, best_ep = mean_acc, ep
            torch.save({"model": model.state_dict(), "args": vars(args), "ep": ep},
                       RESULT_DIR / f"best_{args.model}_{args.tag or 'run'}.pt")
        if ep <= 3 or ep % 10 == 0 or ep == args.epochs:
            print(f"[ep {ep:3d}] loss={loss_sum/len(itr):.4f} val={mean_acc:.4f} "
                  f"lowsnr={low:.4f} best={best_acc:.4f}@{best_ep} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    # 测试
    ck = torch.load(RESULT_DIR / f"best_{args.model}_{args.tag or 'run'}.pt",
                    map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    test_map = evaluate(model, Xg, yg, ite, sg, device)
    summary = {"model": args.model, "tag": args.tag, "attn": args.attn,
               "params": nparam, "best_epoch": best_ep, "val_mean": best_acc,
               "test_mean": float(np.mean(list(test_map.values()))),
               "test_snr_map": {str(k): round(v, 4) for k, v in test_map.items()},
               "history": history}
    fp = RESULT_DIR / f"result_{args.model}_{args.tag or 'run'}.json"
    with open(fp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] test_mean={summary['test_mean']:.4f} best_ep={best_ep} "
          f"total={time.time()-t0:.0f}s -> {fp}", flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ss = sorted(test_map.keys())
        plt.figure(figsize=(7, 4.5))
        plt.plot(ss, [test_map[s] for s in ss], "o-", label=f"{args.model}")
        plt.xlabel("SNR (dB)"); plt.ylabel("Accuracy"); plt.grid(True, alpha=.3)
        plt.title(f"Accuracy vs SNR ({args.model})"); plt.legend()
        plt.savefig(FIG_DIR / f"snr_{args.model}_{args.tag or 'run'}.png", dpi=150)
        plt.close()
    except Exception as e:
        print(f"[warn] plot: {e}", flush=True)


if __name__ == "__main__":
    main()
