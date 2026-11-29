# RF-AMR-P0 — Physics-Guided Lightweight Modulation Recognition

Code for the paper *Physics-Guided Lightweight Modulation Recognition: On the Role of Distribution Consistency in Feature Priors* (submitted to IEEE Communications Letters).

## Data

RML2016.10a (DeepSig, CC BY-NC-SA 4.0), DOI: [10.21227/wz93-h307](https://doi.org/10.21227/wz93-h307).
Download the dataset and place it as `data/RML2016.10a.npz`. The dataset itself is **not** included in this repository.

## Main scripts

- `config.py` — configuration and command-line arguments.
- `data_utils.py` — IQ perturbation (`perturb_iq`) and 29-dimensional physics feature extraction (`enhanced_physics_features`).
- `pgtnet_v2.py` — window-attention + BiGRU backbone with the physics prior.
- `train_v2.py` — training; `--cfo-aug` perturbs training IQ and recomputes physics features on the perturbed copy.
- `eval_cfo_compare.py`, `eval_cfo_3seed.py` — CFO evaluation; the 29-D features are recomputed on perturbed test IQ using training-set mu/std, with no clean-feature side information.
- `analyze_generalization.py`, `fix_clean_eval.py`, `gen_eval.py` — analysis helpers.
- `gen_figs_col.py` — generates the three paper figures at single-column width (3.5 in), so the labels print at their designed size. Requires `results/*.json` (not included).
- `gen_paper_figs.py` — **legacy**: the same three figures on a 7-in canvas. Not used for the paper, because scaling it down to one column shrinks every label by about half.
- `run_cfo_3seed.sh`, `run_cfo_aug.sh`, `wait_q3.sh` — launchers for the CFO and ablation runs. `resume_gen.sh` — queue launcher for the generalization runs (`gen_eval.py`: SNR extrapolation, and the phase-noise / CFO pairs).
- `train.py`, `train_fast.py`, `run_fast.sh`, `run_autodl_fixed.sh` — **legacy**: early connectivity/smoke runs and baseline scaffolding. The paper's numbers do not come from these.

## Reproducing the reported results

Settings that are **not** the `config.py` defaults are marked in bold.

```bash
# fixed-split main result (physics)
python train_v2.py --phys-v3 --epochs 40 --batch-size 512 --split-seed 42 --seed 42 --tag fixB_phys_s42

# fixed-split main result (no physics)
python train_v2.py --no-phys-feat --epochs 40 --batch-size 512 --split-seed 42 --seed 42 --tag fixB_nophys_s42

# CFO augmentation, seeds 42/43/44
bash run_cfo_aug.sh && bash run_cfo_3seed.sh
```

`--epochs` defaults to **100** and `--batch-size` to **256**; every result in the paper uses **40** and **512**. The `run_cfo_*.sh` launchers pin both. The data split is stratified by (modulation, SNR) at **70/15/15** (`--train-ratio 0.7`, `--val-ratio 0.15`, 154,000 / 33,000 / 33,000 records), fixed by `--split-seed 42`. The 29-D physics features are standardized with **training-set** mean and standard deviation only.

## Reported results (3 seeds: 42, 43, 44)

Fixed split: test accuracy 0.6164 +/- 0.0007, low-SNR (-10 to 0 dB) 0.5842 +/- 0.0015; 194k parameters (36% of the LSTM baseline). CFO augmentation brings the physics gain under CFO to -0.0003 +/- 0.0028 (one positive, two negative), i.e. statistically indistinguishable from zero, and it is not free: clean-set accuracy is **0.6140 +/- 0.0002**, 0.24 points below the non-augmented 0.6164. That gap is not all attributable to augmentation: the group was retrained on a second GPU, where two identical-configuration repeats of the non-augmented baseline give 0.6149 and 0.6144 (0.6158 on the first device). Since identical repeats differ by up to 0.26 points on this setup, 0.24 points is an upper bound on the clean-set cost, not a measured value.

## Notes

- `data/`, `results/`, `logs/`, `models/`, checkpoints and `*.log` are excluded by `.gitignore`.
- All `+/-` values are ddof=1 sample standard deviations.
- The augmented group was first trained at the `config.py` default batch size (256) while every other group used 512. It has been retrained at 512; the numbers above are from that rerun, and the older 256 evaluation is kept in `results/` as `*_bs256_3090.json` for provenance.
- `PROJECT.md` is the 2026-11-24 design note, kept for provenance. Where it disagrees with the paper (feature set, auxiliary head, parameter count), the paper and the code are authoritative.
