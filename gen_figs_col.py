"""Regenerate the three paper figures at IEEE single-column width (3.5 in).

Reason: the previous versions were designed on a 7.0 in canvas and then scaled by
\\includegraphics[width=\\columnwidth], i.e. shrunk to ~51 %, so 9 pt text was printed
at ~4.5 pt. The editorial office rejected the submission for exactly this
("text in the figures is too small"). Here the canvas is already 3.5 in wide, so the
figures are included at ~1:1 and the 8 pt text stays 8 pt on paper.

The numerical content is IDENTICAL to gen_paper_figs.py: same result/*.json files,
same formulas, same hard-coded transcriptions (AUG_CFO_*). Only geometry and font
sizes change.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'legend.fontsize': 6.2,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.2,
    'ytick.major.size': 2.2,
    'lines.linewidth': 1.0,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'pdf.fonttype': 42,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.4,
})

COL = 3.5  # inches, IEEE single column

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, 'results')
OUT = os.path.join(BASE, 'figures_col')
os.makedirs(OUT, exist_ok=True)


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


AUG_CFO_OVERALL_GAIN = -0.0003333333333332966   # batch 512, three seeds: -0.03 pp
AUG_CFO_PHYS_LOW = np.mean([0.5446, 0.5296, 0.5393])
AUG_CFO_NO_PHYS_LOW = np.mean([0.5380, 0.5380, 0.5396])

# ---------- Figure 1: SNR curve ----------
P = [load(f'result_v2_fixB_phys_s{s}.json') for s in (42, 43, 44)]
N = [load(f'result_v2_fixB_nophys_s{s}.json') for s in (42, 43, 44)]
snrs = np.array([int(s) for s in P[0]['test_snr_map'].keys()])
pc = np.array([[d['test_snr_map'][str(s)] for s in snrs] for d in P])
nc = np.array([[d['test_snr_map'][str(s)] for s in snrs] for d in N])

fig, ax = plt.subplots(figsize=(COL, 2.35))
ax.plot(snrs, pc.mean(0), '-o', ms=2.0, mew=0.5, color='#c0392b', lw=1.1,
        label='PGTNetV2 w/ physics')
ax.fill_between(snrs, pc.mean(0) - pc.std(0, ddof=1), pc.mean(0) + pc.std(0, ddof=1),
                color='#c0392b', alpha=0.18, lw=0)
ax.plot(snrs, nc.mean(0), '-s', ms=1.9, mew=0.5, color='#2c3e50', lw=1.0,
        label='PGTNetV2 w/o physics')
ax.axvspan(-10, 0, color='#f1c40f', alpha=0.12, zorder=0)

for name, key, color, ls, mk in [
    ('LSTM', 'result_lstm_lstm_s42.json', '#2980b9', (0, (4, 2)), '^'),
    ('CNN', 'result_cnn_cnn_s42.json', '#27ae60', (0, (1, 1.5)), 'D'),
    ('ResNet', 'result_resnet_resnet_s42.json', '#8e44ad', (0, (5, 1.5, 1, 1.5)), 'v'),
]:
    d = load(key)
    ax.plot(snrs, [d['test_snr_map'][str(s)] for s in snrs], ls=ls, marker=mk, ms=1.7,
            mew=0.4, color=color, lw=0.9, alpha=0.9, label=name)

ax.set_xlabel('SNR (dB)', labelpad=1.5)
ax.set_ylabel('Accuracy', labelpad=1.5)
ax.set_ylim(0.05, 1.0)
ax.set_xlim(snrs.min(), snrs.max())
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(loc='lower right', ncol=1, framealpha=0.92, fontsize=6.8,
          handlelength=2.2, handletextpad=0.45, borderpad=0.25, labelspacing=0.22,
          edgecolor='0.75', borderaxespad=0.3)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, 'fig1_snr_curve.pdf'))
plt.close(fig)

# ---------- Figure 2: physics gain across protocols ----------
def gen(tag):
    return load(f'result_gen_{tag}.json')


p_e, n_e = gen('gen_extrap_phys_s42'), gen('gen_extrap_nophys_s42')
p_p, n_p = gen('gen_pn_phys_s42'), gen('gen_pn_nophys_s42')
protocols = ['Fixed\ntest set', 'SNR\nextrap.', 'Phase\nnoise', 'CFO +\naugm.']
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
fig, ax = plt.subplots(figsize=(COL, 2.05))
b1 = ax.bar(x - w / 2, np.array(dtest) * 100, w, label='Overall', color='#2980b9')
b2 = ax.bar(x + w / 2, np.array(dlow) * 100, w, label='Low SNR', color='#c0392b')
ax.axhline(0, color='black', lw=0.6)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:+.2f}', (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 1.6 if h >= 0 else -6.5), textcoords='offset points',
                    ha='center', fontsize=6.2)
ax.set_xticks(x)
ax.set_xticklabels(protocols, fontsize=7.0)
ax.set_ylabel('Physics gain $\\Delta$ (pp)', labelpad=1.5)
ax.legend(loc='upper right', framealpha=0.92, fontsize=6.2, handlelength=1.4,
          handletextpad=0.45, borderpad=0.25, labelspacing=0.22, edgecolor='0.75',
          borderaxespad=0.25)
ax.set_ylim(-2.6, 2.6)
ax.set_yticks([-2, -1, 0, 1, 2])
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, 'fig2_physics_gain.pdf'))
plt.close(fig)

# ---------- Figure 3: CFO augmentation before/after ----------
# "Before" is taken from the original evaluation of the gen_cfo_* checkpoints on the
# device that trained them (archived as cfo_aug_compare_bs256_3090.json). Re-evaluating
# the same checkpoints on the second GPU moves the drop by one test sample
# (12.46 vs 12.45 pp); we keep the original evaluation so that Fig. 3 agrees with
# Table III and with the text. "After" uses the retrained batch-512 checkpoints.
c = load('cfo_aug_compare.json')
_arch = os.path.join(RES, 'cfo_aug_compare_bs256_3090.json')
cb = load('cfo_aug_compare_bs256_3090.json') if os.path.exists(_arch) else c
labels = ['w/ physics', 'w/o physics']
before = [cb['gen_cfo_phys_s42']['drop'] * 100, cb['gen_cfo_nophys_s42']['drop'] * 100]
after = [c['cfoaug_phys_s42']['drop'] * 100, c['cfoaug_nophys_s42']['drop'] * 100]
x = np.arange(2)
fig, ax = plt.subplots(figsize=(COL, 2.0))
b1 = ax.bar(x - 0.18, before, 0.36, label='Before augmentation', color='#c0392b')
b2 = ax.bar(x + 0.18, after, 0.36, label='After augmentation', color='#27ae60')
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f} pp', (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 1.6), textcoords='offset points', ha='center', fontsize=6.8)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel('Accuracy drop under CFO (pp)', labelpad=1.5)
ax.set_ylim(0, 15)
ax.set_yticks([0, 3, 6, 9, 12, 15])
ax.legend(framealpha=0.92, fontsize=6.4, handlelength=1.4, handletextpad=0.45,
          borderpad=0.25, labelspacing=0.22, edgecolor='0.75', borderaxespad=0.25)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, 'fig3_cfo_aug.pdf'))
plt.close(fig)

print('gain values (overall / low):')
print('  ', np.round(np.array(dtest) * 100, 3))
print('  ', np.round(np.array(dlow) * 100, 3))
print('cfo drops before/after:', np.round(before, 2), np.round(after, 2))
for f in sorted(os.listdir(OUT)):
    print(' ', f, os.path.getsize(os.path.join(OUT, f)), 'bytes')
