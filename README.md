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
- `gen_paper_figs.py` — generates the three paper figures; requires `results/*.json` (not included).
- `run_*.sh` — experiment launchers.

## Reported results (3 seeds: 42, 43, 44)

Fixed split: test accuracy 0.6164 +/- 0.0007, low-SNR (-10 to 0 dB) 0.5842 +/- 0.0015; 194k parameters (36% of the LSTM baseline). CFO augmentation restores the physics gain to +0.0016 +/- 0.0021 (two positive, one -0.0006); clean-set accuracy 0.6160 +/- 0.0014.

## Notes

- `data/`, `results/`, `logs/`, `models/`, checkpoints and `*.log` are excluded by `.gitignore`.
- All `+/-` values are ddof=1 sample standard deviations.
