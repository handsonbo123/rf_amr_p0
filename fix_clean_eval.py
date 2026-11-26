"""修复 clean 评估标签错位 bug：从已有 checkpoint 重算干净测试集准确率。
不重训，只重新推理并更新 result_gen_*.json 的 clean/drop 字段。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULT_DIR
from data.data_utils import load_npz, split_indices, enhanced_physics_features, robust_physics_features
from models import pgtnet_v2
from gen_eval import eval_acc

TAGS = ['gen_pn_phys_s42', 'gen_pn_nophys_s42',
        'gen_cfo_phys_s42', 'gen_cfo_nophys_s42']


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xnp, ynp, snp = load_npz('data/RML2016.10a.npz')
    Xg = torch.from_numpy(Xnp).to(device)
    yg = torch.from_numpy(ynp.astype(np.int64)).to(device)
    sg = torch.from_numpy(snp.astype(np.int64)).to(device)

    for tag in TAGS:
        ck = torch.load(RESULT_DIR / f'best_gen_{tag}.pt',
                        map_location=device, weights_only=False)
        args = ck['args']
        use_phys = args['phys_feat']
        itr, iva, ite = split_indices(ynp, snp, (0.7, 0.15),
                                      seed=args['split_seed'], smoke=args.get('smoke', False))
        ite_t = torch.from_numpy(ite).to(device)
        local_idx = torch.arange(len(ite), device=device)

        Pg = None
        if use_phys:
            pf = (enhanced_physics_features(Xnp) if args['phys_v3']
                  else robust_physics_features(Xnp))
            mu, std = pf[itr].mean(0), pf[itr].std(0) + 1e-6
            pf = (pf - mu) / std
            Pg = torch.from_numpy(pf).to(device)
            phys_dim = pf.shape[1]
        else:
            phys_dim = 0

        model = pgtnet_v2.PGTNetV2(
            num_classes=int(ynp.max()) + 1, phys_dim=phys_dim,
            embed_dim=args['embed_dim'], depth=args['depth'], heads=args['n_heads'],
            use_phys=use_phys, phys_aux=use_phys, use_gru=True).to(device)
        model.load_state_dict(ck['model'])

        # 关键修复：X/标签用同一批 ite 索引，杜绝错位
        clean_map = eval_acc(model, Xg[ite_t],
                             Pg[ite_t] if Pg is not None else None,
                             yg[ite_t], sg[ite_t], local_idx, device)
        clean_mean = float(np.mean(list(clean_map.values())))
        clean_low = float(np.mean([v for k, v in clean_map.items() if -10 <= k <= 0]))

        fp = RESULT_DIR / f'result_gen_{tag}.json'
        r = json.load(open(fp))
        tmean, tlow = r['test_mean'], r['test_lowsnr']
        r['clean_mean'] = round(clean_mean, 4)
        r['clean_lowsnr'] = round(clean_low, 4)
        r['drop_mean'] = round(clean_mean - tmean, 4)
        r['drop_lowsnr'] = round(clean_low - tlow, 4)
        r['clean_snr_map'] = {str(k): round(v, 4) for k, v in clean_map.items()}
        r['clean_fixed'] = True
        with open(fp, 'w') as f:
            json.dump(r, f, indent=2)
        print(f'[{tag}] clean={clean_mean:.4f} low={clean_low:.4f} '
              f'| pert={tmean:.4f}/{tlow:.4f} '
              f'| drop={r["drop_mean"]:+.4f} (low {r["drop_lowsnr"]:+.4f})', flush=True)


if __name__ == '__main__':
    main()
