"""3-seed 复核：CFO 增广是否损害干净集主线 + CFO 翻正是否稳定。

复用 eval_cfo_compare.evaluate_one（同一 CFO 测试集、level=0.01、seed=42）。
对每个 seed 配对 phys/nophys，输出 3-seed 均值±方差，并与主线 fixB 对比。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULT_DIR
from data.data_utils import load_npz, split_indices
from eval_cfo_compare import evaluate_one

SEEDS = [42, 43, 44]


def mean_std(xs):
    return float(np.mean(xs)), float(np.std(xs, ddof=1))


def load_fixb(seed, phys):
    fp = RESULT_DIR / f'result_v2_fixB_{"phys" if phys else "nophys"}_s{seed}.json'
    if not fp.exists():
        return None
    return json.load(open(fp))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xnp, ynp, snp = load_npz('data/RML2016.10a.npz')
    itr, iva, ite = split_indices(ynp, snp, (0.7, 0.15), seed=42)
    print(f'[info] split={len(itr)}/{len(iva)}/{len(ite)} device={device}', flush=True)

    outs = {}
    for kind in ('phys', 'nophys'):
        for s in SEEDS:
            tag = f'cfoaug_{kind}_s{s}'
            try:
                outs[tag] = evaluate_one(tag, device, Xnp, ynp, snp, itr, ite)
            except Exception as e:
                print(f'[skip] {tag}: {e}', flush=True)

    print('\n' + '=' * 68, flush=True)
    print('复核 1：干净集是否受损（增广后 clean vs 主线 fixB test）', flush=True)
    print('=' * 68, flush=True)
    aug_phys_clean, base_phys_test = [], []
    for s in SEEDS:
        a = outs.get(f'cfoaug_phys_s{s}')
        b = load_fixb(s, True)
        if a:
            aug_phys_clean.append(a['clean'])
        if b:
            base_phys_test.append(b['test_mean'])
        print(f'  seed {s}: 增广 clean={a["clean"] if a else "NA"} | '
              f'主线 fixB test={round(b["test_mean"],4) if b else "NA"}', flush=True)
    if len(aug_phys_clean) == 3:
        am, asd = mean_std(aug_phys_clean)
        print(f'  增广 3-seed: {am:.4f} ± {asd:.4f}', flush=True)
    if len(base_phys_test) == 3:
        bm, bsd = mean_std(base_phys_test)
        print(f'  主线 3-seed: {bm:.4f} ± {bsd:.4f}', flush=True)
    if len(aug_phys_clean) == 3 and len(base_phys_test) == 3:
        print(f'  >> 干净集差异 Δ={am-bm:+.4f} '
              f'({"未受损" if am >= bm - 0.002 else "有损害"})', flush=True)

    print('\n' + '=' * 68, flush=True)
    print('复核 2：CFO 下物理增益 3-seed 是否都翻正', flush=True)
    print('=' * 68, flush=True)
    dcfo, ddrop = [], []
    for s in SEEDS:
        p = outs.get(f'cfoaug_phys_s{s}')
        n = outs.get(f'cfoaug_nophys_s{s}')
        if p and n:
            d1 = p['cfo'] - n['cfo']
            d2 = p['drop'] - n['drop']
            dcfo.append(d1); ddrop.append(d2)
            print(f'  seed {s}: 有物理 cfo={p["cfo"]:.4f} vs 无物理 {n["cfo"]:.4f} '
                  f'| Δcfo={d1:+.4f} {"✅" if d1 > 0 else "❌"} '
                  f'| Δdrop={d2:+.4f}', flush=True)
    if dcfo:
        m, sd = mean_std(dcfo)
        print(f'  >> Δcfo 3-seed: {m:+.4f} ± {sd:.4f} '
              f'| 全正={all(x > 0 for x in dcfo)}', flush=True)

    with open(RESULT_DIR / 'cfo_aug_3seed_summary.json', 'w') as f:
        json.dump({'per_seed': outs,
                   'aug_phys_clean_mean': mean_std(aug_phys_clean) if aug_phys_clean else None,
                   'base_phys_test_mean': mean_std(base_phys_test) if base_phys_test else None,
                   'dcfo_each': dcfo,
                   'dcfo_mean_std': mean_std(dcfo) if dcfo else None}, f, indent=2)
    print(f'\n[saved] {RESULT_DIR / "cfo_aug_3seed_summary.json"}', flush=True)


if __name__ == '__main__':
    main()
