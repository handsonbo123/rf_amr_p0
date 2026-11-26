"""加载 checkpoint，在 clean 与 CFO 扰动测试集上评估（增广前后严格配对）。

与 gen_eval.py 的区别：gen_eval 重新训练；本脚本直接加载已有 checkpoint，
在同一扰动测试集上比较不同训练策略（增广 vs 不增广）的鲁棒性。
mu/std 从固定 split 的训练集重算，与训练时一致。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULT_DIR
from data.data_utils import (load_npz, split_indices, enhanced_physics_features,
                             robust_physics_features, perturb_iq)
from models import pgtnet_v2
from gen_eval import eval_acc

LEVEL = 0.01   # 与 G3 泛化实验一致


def load_ckpt(tag):
    """自动匹配 best_v2_{tag}.pt 或 best_gen_{tag}.pt"""
    for pat in (f'best_v2_{tag}.pt', f'best_gen_{tag}.pt'):
        fp = RESULT_DIR / pat
        if fp.exists():
            ck = torch.load(fp, map_location='cpu', weights_only=False)
            return ck
    raise FileNotFoundError(f'no checkpoint for tag={tag}')


def evaluate_one(tag, device, Xnp, ynp, snp, itr_np, ite_np):
    ck = load_ckpt(tag)
    a = ck['args']
    # 兼容 train_v2(args Namespace) / gen_eval(vars dict)
    g = (lambda k, d=None: a.get(k, d)) if isinstance(a, dict) else (lambda k, d=None: getattr(a, k, d))
    use_phys = bool(g('phys_feat', True))
    phys_v3 = bool(g('phys_v3', False))

    # 训练集 mu/std（与训练时一致：只用原始训练集 itr）
    Pg = None
    mu = std = None
    if use_phys:
        pf = (enhanced_physics_features(Xnp) if phys_v3
              else robust_physics_features(Xnp))
        mu, std = pf[itr_np].mean(0), pf[itr_np].std(0) + 1e-6
        pf = (pf - mu) / std
        Pg = torch.from_numpy(pf).to(device)
        phys_dim = pf.shape[1]
    else:
        phys_dim = 0

    model = pgtnet_v2.PGTNetV2(
        num_classes=int(ynp.max()) + 1, phys_dim=phys_dim,
        embed_dim=int(g('embed_dim', 64)), depth=int(g('depth', 4)),
        heads=int(g('n_heads', 4)),
        use_phys=use_phys, phys_aux=use_phys, use_gru=True).to(device)
    model.load_state_dict(ck['model'])

    Xg = torch.from_numpy(Xnp).to(device)
    yg = torch.from_numpy(ynp.astype(np.int64)).to(device)
    sg = torch.from_numpy(snp.astype(np.int64)).to(device)
    ite_t = torch.from_numpy(ite_np).to(device)
    local_idx = torch.arange(len(ite_np), device=device)

    # clean
    pcl = Pg[ite_t] if Pg is not None else None
    clean = eval_acc(model, Xg[ite_t], pcl, yg[ite_t], sg[ite_t], local_idx, device)

    # CFO 扰动：重算物理特征
    Xcfo = perturb_iq(Xnp[ite_np], 'cfo', LEVEL, seed=42)
    if use_phys:
        pfc = (enhanced_physics_features(Xcfo) if phys_v3
               else robust_physics_features(Xcfo))
        pfc = (pfc - mu) / std
        Pcfo = torch.from_numpy(pfc).to(device)
    else:
        Pcfo = None
    Xcfo_t = torch.from_numpy(Xcfo).to(device)
    pert = eval_acc(model, Xcfo_t, Pcfo, yg[ite_t], sg[ite_t], local_idx, device)

    cm = float(np.mean(list(clean.values())))
    pm = float(np.mean(list(pert.values())))
    clow = float(np.mean([v for k, v in clean.items() if -10 <= k <= 0]))
    plow = float(np.mean([v for k, v in pert.items() if -10 <= k <= 0]))
    out = {'tag': tag, 'phys': use_phys, 'phys_v3': phys_v3,
           'clean': round(cm, 4), 'cfo': round(pm, 4), 'drop': round(cm - pm, 4),
           'clean_low': round(clow, 4), 'cfo_low': round(plow, 4),
           'drop_low': round(clow - plow, 4)}
    print(json.dumps(out), flush=True)
    return out


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xnp, ynp, snp = load_npz('data/RML2016.10a.npz')
    itr, iva, ite = split_indices(ynp, snp, (0.7, 0.15), seed=42)
    print(f'[info] split train/val/test={len(itr)}/{len(iva)}/{len(ite)} device={device}', flush=True)

    tags = sys.argv[1:] or [
        'gen_cfo_phys_s42', 'gen_cfo_nophys_s42',       # 无增广基线
        'cfoaug_phys_s42', 'cfoaug_nophys_s42',         # CFO 增广
    ]
    outs = {}
    for t in tags:
        try:
            outs[t] = evaluate_one(t, device, Xnp, ynp, snp, itr, ite)
        except Exception as e:
            print(f'[skip] {t}: {e}', flush=True)

    print('\n=== 配对汇总 ===', flush=True)
    def show(label, pt, nt):
        if pt not in outs or nt not in outs:
            print(f'{label}: 缺数据'); return
        p, n = outs[pt], outs[nt]
        print(f'{label}: 有物理 cfo={p["cfo"]:.4f} drop={p["drop"]:+.4f} | '
              f'无物理 cfo={n["cfo"]:.4f} drop={n["drop"]:+.4f} | '
              f'Δcfo={p["cfo"]-n["cfo"]:+.4f} Δdrop={p["drop"]-n["drop"]:+.4f}', flush=True)
    show('无增广(基线)', 'gen_cfo_phys_s42', 'gen_cfo_nophys_s42')
    show('CFO增广', 'cfoaug_phys_s42', 'cfoaug_nophys_s42')

    with open(RESULT_DIR / 'cfo_aug_compare.json', 'w') as f:
        json.dump(outs, f, indent=2)


if __name__ == '__main__':
    main()
