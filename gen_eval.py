"""泛化实验评估：SNR外推 / 信道扰动鲁棒性

复用 PGTNetV2 与已验证的训练循环，不改动主线 train_v2.py。

用法：
  # G1 SNR外推：训练只用 SNR>=-4，测全部（含未见低SNR）
  python gen_eval.py --mode snr_extrap --train-snr-min -4 --phys-v3 --tag extrap_phys_s42
  python gen_eval.py --mode snr_extrap --train-snr-min -4 --no-phys-feat --tag extrap_nophys_s42
  # G2/G3 信道扰动：正常训练，测试 IQ 加扰动后重算物理特征
  python gen_eval.py --mode perturb --perturb phase_noise --level 0.2 --phys-v3 --tag pn_phys_s42
  python gen_eval.py --mode perturb --perturb cfo --level 0.01 --phys-v3 --tag cfo_phys_s42
"""
import sys, time, json, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULT_DIR
from data.data_utils import (load_npz, split_indices, enhanced_physics_features,
                             robust_physics_features, perturb_iq)
from models import pgtnet_v2


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def eval_acc(model, X, P, y, s, idx, device, bs=2048):
    """给定索引子集与对应数据张量，返回 {snr: acc}。"""
    model.eval()
    correct, total = {}, {}
    for i in range(0, len(idx), bs):
        sub = idx[i:i + bs]
        out = model(X[sub], P[sub] if P is not None else None)
        if isinstance(out, tuple):
            out = out[0]
        pred = out.argmax(1)
        ys = y[sub].cpu().numpy()
        ps = pred.cpu().numpy()
        ss = s[sub].cpu().numpy()
        for snr, yy, pp in zip(ss, ys, ps):
            snr = int(snr)
            correct[snr] = correct.get(snr, 0) + int(yy == pp)
            total[snr] = total.get(snr, 0) + 1
    return {k: correct[k] / max(total[k], 1) for k in sorted(total)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['snr_extrap', 'perturb'], required=True)
    p.add_argument('--train-snr-min', type=int, default=-4,
                   help='SNR外推：训练集最低SNR，低于此值完全不参与训练')
    p.add_argument('--perturb', choices=['phase_noise', 'cfo', 'gain', 'awgn'],
                   default='phase_noise')
    p.add_argument('--level', type=float, default=0.2)
    p.add_argument('--phys-v3', action='store_true')
    p.add_argument('--no-phys-feat', dest='phys_feat', action='store_false', default=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--lambda-phys', type=float, default=0.1)
    p.add_argument('--embed-dim', type=int, default=64)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--n-heads', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--tag', default='')
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xnp, ynp, snp = load_npz('data/RML2016.10a.npz')
    itr, iva, ite = split_indices(ynp, snp, (0.7, 0.15),
                                  seed=args.split_seed, smoke=args.smoke)

    unseen_snrs = []
    if args.mode == 'snr_extrap':
        itr = itr[snp[itr] >= args.train_snr_min]
        iva = iva[snp[iva] >= args.train_snr_min]
        unseen_snrs = sorted(set(snp[ite].tolist()) - set(snp[itr].tolist()))
        print(f'[info] SNR外推: train SNR>={args.train_snr_min}, '
              f'train_n={len(itr)}, unseen段={unseen_snrs}', flush=True)
    print(f'[info] split train/val/test={len(itr)}/{len(iva)}/{len(ite)}', flush=True)

    Xg = torch.from_numpy(Xnp).to(device)
    yg = torch.from_numpy(ynp.astype(np.int64)).to(device)
    sg = torch.from_numpy(snp.astype(np.int64)).to(device)
    itr_t = torch.from_numpy(itr).to(device)
    iva_t = torch.from_numpy(iva).to(device)
    ite_t = torch.from_numpy(ite).to(device)

    use_phys = args.phys_feat
    mu = std = None
    if use_phys:
        pf = (enhanced_physics_features(Xnp) if args.phys_v3
              else robust_physics_features(Xnp))
        mu, std = pf[itr].mean(0), pf[itr].std(0) + 1e-6
        pf = (pf - mu) / std
        Pg = torch.from_numpy(pf).to(device)
        phys_dim = pf.shape[1]
        print(f'[info] phys feat {pf.shape} ({"v3" if args.phys_v3 else "v2"})', flush=True)
    else:
        Pg, phys_dim = None, 0

    # 测试集构造：扰动模式下对 ite 的 IQ 施加扰动并重算物理特征
    local_idx = torch.arange(len(ite), device=device)
    if args.mode == 'perturb':
        Xte_np = perturb_iq(Xnp[ite], args.perturb, args.level, seed=args.seed)
        Xte = torch.from_numpy(Xte_np).to(device)
        if use_phys:
            pf_te = (enhanced_physics_features(Xte_np) if args.phys_v3
                     else robust_physics_features(Xte_np))
            pf_te = (pf_te - mu) / std
            Pte = torch.from_numpy(pf_te).to(device)
        else:
            Pte = None
        yte, ste = yg[ite_t], sg[ite_t]
        print(f'[info] perturb={args.perturb} level={args.level}', flush=True)
    else:
        Xte = Xg[ite_t]
        Pte = Pg[ite_t] if Pg is not None else None
        yte, ste = yg[ite_t], sg[ite_t]

    model = pgtnet_v2.PGTNetV2(
        num_classes=int(ynp.max()) + 1, phys_dim=phys_dim,
        embed_dim=args.embed_dim, depth=args.depth, heads=args.n_heads,
        use_phys=use_phys, phys_aux=use_phys, use_gru=True).to(device)
    nparam = sum(x.numel() for x in model.parameters())
    print(f'[info] model params={nparam:,} phys={use_phys}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
    best, best_ep, t0 = 0.0, -1, time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = itr_t[torch.randperm(len(itr_t), device=device)]
        ls = 0.0
        for i in range(0, len(perm), args.batch_size):
            sub = perm[i:i + args.batch_size]
            out = model(Xg[sub], Pg[sub] if Pg is not None else None)
            if isinstance(out, tuple):
                logits, pp, tp = out
                loss = ce(logits, yg[sub]) + args.lambda_phys * mse(pp, tp)
            else:
                loss = ce(out, yg[sub])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ls += loss.item() * len(sub)
        sched.step()
        vmap = eval_acc(model, Xg, Pg, yg, sg, iva_t, device)
        vmean = float(np.mean(list(vmap.values())))
        if vmean > best:
            best, best_ep = vmean, ep
            torch.save({'model': model.state_dict(), 'args': vars(args), 'ep': ep},
                       RESULT_DIR / f'best_gen_{args.tag}.pt')
        if ep <= 3 or ep % 10 == 0 or ep == args.epochs:
            print(f'[ep {ep:3d}] loss={ls/max(len(itr),1):.4f} val={vmean:.4f} '
                  f'best={best:.4f}@{best_ep} [{time.time()-t0:.0f}s]', flush=True)

    ck = torch.load(RESULT_DIR / f'best_gen_{args.tag}.pt',
                    map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])

    # 扰动模式：同时评估"正常测试"与"扰动测试"，量化掉点
    clean_map = None
    if args.mode == 'perturb':
        Xcl = Xg[ite_t]
        Pcl = Pg[ite_t] if Pg is not None else None
        # 修复：Xcl 是测试集子集，必须用切好的 yte/ste 对齐；
        # 原来传 yg/sg 全局标签 + local_idx 局部索引会错位，导致 clean≈随机。
        clean_map = eval_acc(model, Xcl, Pcl, yte, ste, local_idx, device)

    tmap = eval_acc(model, Xte, Pte, yte, ste, local_idx, device)
    tmean = float(np.mean(list(tmap.values())))
    low = float(np.mean([v for k, v in tmap.items() if -10 <= k <= 0]))
    unseen_acc = (float(np.mean([tmap[k] for k in unseen_snrs if k in tmap]))
                  if (args.mode == 'snr_extrap' and unseen_snrs) else None)

    summary = {
        'model': 'PGTNetV2', 'tag': args.tag, 'mode': args.mode, 'phys': use_phys,
        'phys_v3': args.phys_v3, 'gru': True, 'seed': args.seed, 'split_seed': args.split_seed,
        'train_snr_min': args.train_snr_min if args.mode == 'snr_extrap' else None,
        'perturb': args.perturb if args.mode == 'perturb' else None,
        'level': args.level if args.mode == 'perturb' else None,
        'params': nparam, 'best_epoch': best_ep, 'val_mean': best,
        'test_mean': tmean, 'test_lowsnr': low,
        'unseen_snr_acc': unseen_acc, 'unseen_snrs': unseen_snrs,
        'test_snr_map': {str(k): round(v, 4) for k, v in tmap.items()},
    }
    if clean_map is not None:
        clean_mean = float(np.mean(list(clean_map.values())))
        clean_low = float(np.mean([v for k, v in clean_map.items() if -10 <= k <= 0]))
        summary['clean_mean'] = round(clean_mean, 4)
        summary['clean_lowsnr'] = round(clean_low, 4)
        summary['drop_mean'] = round(clean_mean - tmean, 4)
        summary['drop_lowsnr'] = round(clean_low - low, 4)
        summary['clean_snr_map'] = {str(k): round(v, 4) for k, v in clean_map.items()}
    with open(RESULT_DIR / f'result_gen_{args.tag}.json', 'w') as f:
        json.dump(summary, f, indent=2)
    extra = f' unseen={unseen_acc:.4f}' if unseen_acc is not None else ''
    if clean_map is not None:
        extra += f' drop={summary["drop_mean"]:+.4f}(low {summary["drop_lowsnr"]:+.4f})'
    print(f'[done] mode={args.mode} test={tmean:.4f} lowSNR={low:.4f}{extra} '
          f'best_ep={best_ep} params={nparam:,} [{time.time()-t0:.0f}s]', flush=True)


if __name__ == '__main__':
    main()
