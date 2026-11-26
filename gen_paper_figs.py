"""Generate English-labeled vector PDF figures for the IEEE Communications Letters draft.
Most numbers are read from results/*.json. The two CFO-augmentation values in Fig. 2
are transcribed from the manuscript's three-seed table and kept as named constants
below, because per-seed CFO-augmentation JSON files are not part of the bundle.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'pdf.fonttype': 42,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

ROOT = os.path.dirname(os.path.abspath(__file__))


def _project_root():
    """Handle both layouts: script at project root, or script inside paper/."""
    if os.path.isdir(os.path.join(ROOT, 'results')):
        return ROOT
    parent = os.path.dirname(ROOT)
    if os.path.isdir(os.path.join(parent, 'results')):
        return parent
    return ROOT  # submission bundle: results/*.json is not distributed


PROJECT = _project_root()
PAPER = ROOT if os.path.isfile(os.path.join(ROOT, 'manuscript.tex')) else os.path.join(PROJECT, 'paper')
RES = os.path.join(PROJECT, 'results')
FIG = os.path.join(PAPER, 'figures')  # matches \includegraphics paths in manuscript.tex
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def low_snr(d):
    """Mean accuracy over -10, -8, -6, -4, -2, 0 dB."""
    m = d['test_snr_map']
    return np.mean([m[str(s)] for s in (-10, -8, -6, -4, -2, 0)])


# Fig. 2, CFO+augmentation group: transcribed from the manuscript's three-seed
# table (overall delta = mean of +0.0020, +0.0035, -0.0006) and the CFO low-SNR
# accuracy logs. Replace with results/*.json when those artifacts are available.
AUG_CFO_OVERALL_GAIN = 0.0016333333333333384
AUG_CFO_PHYS_LOW = np.mean([0.5458, 0.5413, 0.5457])
AUG_CFO_NO_PHYS_LOW = np.mean([0.5387, 0.5409, 0.5456])


# ---------- Figure 1: SNR curve (main, 3-seed mean with std shading) ----------
P = [load(f'result_v2_fixB_phys_s{s}.json') for s in (42, 43, 44)]
N = [load(f'result_v2_fixB_nophys_s{s}.json') for s in (42, 43, 44)]
snrs = np.array([int(s) for s in P[0]['test_snr_map'].keys()])
pc = np.array([[d['test_snr_map'][str(s)] for s in snrs] for d in P])
nc = np.array([[d['test_snr_map'][str(s)] for s in snrs] for d in N])

fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.plot(snrs, pc.mean(0), '-o', ms=3.5, color='#c0392b', lw=1.6, label='PGTNetV2 w/ physics (v3)')
ax.fill_between(snrs, pc.mean(0) - pc.std(0, ddof=1), pc.mean(0) + pc.std(0, ddof=1),
                color='#c0392b', alpha=0.15)
ax.plot(snrs, nc.mean(0), '-s', ms=3.2, color='#2c3e50', lw=1.4, label='PGTNetV2 w/o physics')
ax.axvspan(-10, 0, color='#f1c40f', alpha=0.10, zorder=0)
ax.text(-5, 0.14, 'low-SNR region\n(-10 to 0 dB)', ha='center', va='center', fontsize=7.5, color='#7a6a13')

for name, key, color, ls, mk in [
    ('LSTM', 'result_lstm_lstm_s42.json', '#2980b9', '--', '^'),
    ('CNN', 'result_cnn_cnn_s42.json', '#27ae60', ':', 'D'),
    ('ResNet', 'result_resnet_resnet_s42.json', '#8e44ad', '-.', 'v'),
]:
    d = load(key)
    ax.plot(snrs, [d['test_snr_map'][str(s)] for s in snrs], ls, marker=mk, ms=3,
            color=color, lw=1.1, alpha=0.85, label=name)

ax.set_xlabel('SNR (dB)')
ax.set_ylabel('Classification accuracy')
ax.set_ylim(0.05, 1.0)
ax.set_xlim(snrs.min(), snrs.max())
ax.legend(loc='lower right', ncol=2, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig1_snr_curve.pdf'), bbox_inches='tight')
plt.close(fig)

# ---------- Figure 2: physics gain across protocols ----------
def gen(tag):
    return load(f'result_gen_{tag}.json')

p_e, n_e = gen('gen_extrap_phys_s42'), gen('gen_extrap_nophys_s42')
p_p, n_p = gen('gen_pn_phys_s42'), gen('gen_pn_nophys_s42')
protocols = ['Fixed\ntest set', 'SNR\nextrapolation', 'Phase noise\n(0.2 rad)', 'CFO (0.01)\n+ augmentation']
dtest = [np.mean([a['test_mean'] - b['test_mean'] for a, b in zip(P, N)]),
         p_e['test_mean'] - n_e['test_mean'],
         p_p['test_mean'] - n_p['test_mean'],
         AUG_CFO_OVERALL_GAIN]
dlow = [np.mean([a['test_lowsnr'] - b['test_lowsnr'] for a, b in zip(P, N)]),
        p_e['test_lowsnr'] - n_e['test_lowsnr'],
        p_p['test_lowsnr'] - n_p['test_lowsnr'],
        AUG_CFO_PHYS_LOW - AUG_CFO_NO_PHYS_LOW]

x = np.arange(len(protocols))
w = 0.36
fig, ax = plt.subplots(figsize=(7.0, 2.9))
b1 = ax.bar(x - w / 2, np.array(dtest) * 100, w, label='Overall accuracy gain', color='#2980b9')
b2 = ax.bar(x + w / 2, np.array(dlow) * 100, w, label='Low-SNR gain', color='#c0392b')
ax.axhline(0, color='black', lw=0.8)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:+.2f}', (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2 if h >= 0 else -8), textcoords='offset points',
                    ha='center', fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(protocols, fontsize=8)
ax.set_ylabel('Physics gain, $\\Delta$ accuracy (percentage points)')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_ylim(-2.5, 2.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig2_physics_gain.pdf'), bbox_inches='tight')
plt.close(fig)

# ---------- Figure 3: CFO augmentation before/after ----------
c = load('cfo_aug_compare.json')
labels = ['w/ physics', 'w/o physics']
before = [c['gen_cfo_phys_s42']['drop'] * 100, c['gen_cfo_nophys_s42']['drop'] * 100]
after = [c['cfoaug_phys_s42']['drop'] * 100, c['cfoaug_nophys_s42']['drop'] * 100]
x = np.arange(2)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
b1 = ax.bar(x - 0.18, before, 0.36, label='Before augmentation', color='#c0392b')
b2 = ax.bar(x + 0.18, after, 0.36, label='After augmentation', color='#27ae60')
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f} pp', (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel('Accuracy drop under CFO (percentage points)')
ax.set_ylim(0, 15)
ax.legend(framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig3_cfo_aug.pdf'), bbox_inches='tight')
plt.close(fig)

# sanity dump for the manuscript author
print('low-SNR baselines:', {k: round(low_snr(load(k)), 4) for k in
      ['result_lstm_lstm_s42.json', 'result_cnn_cnn_s42.json', 'result_resnet_resnet_s42.json']})
print('figures written to', FIG)
for f in sorted(os.listdir(FIG)):
    print(' ', f, os.path.getsize(os.path.join(FIG, f)), 'bytes')
