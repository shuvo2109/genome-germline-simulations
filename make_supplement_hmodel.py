"""
Supplementary Fig. S3: main-text Fig. 3C,D regenerated from the generalized h-model (hmodel.py).
    C: mean protocell fitness over 500 generations at k = 10, 20, 50 for h = 1 (pre-genome) and h = 0 (post-genome).
    D: equilibrium fitness (generations 400-500) versus k for h = 1, 0.9, 0.5 and 0.

Seeds are the same as in make_figures.py, so the h = 1 and h = 0 curves are identical to Fig. 3C,D.

Run:
    python make_supplement_hmodel.py

Output:
    fig3CD_recreated.pdf
    data/fig_S3.csv
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import hmodel as H
from figdata import dump_figure_data

mpl.rcParams.update({
    'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 10,
    'axes.titlesize': 11,
    'legend.fontsize': 7, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'lines.linewidth': 1.5,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'mathtext.default': 'regular',
})

pre_color, post_color = '#D55E00', '#0072B2'
h_colors = {1.0: '#D55E00', 0.9: '#CC79A7', 0.5: '#009E73', 0.0: '#0072B2'}
h_markers = {1.0: 'o', 0.9: 's', 0.5: '^', 0.0: 'D'}

n_reps = 5
p = H.Par()  # M=100, G=500, mu=mu_t=0.005, s=0.02, tau=10, n=10, U=0.005

fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(6.5, 3.1))

# ---- C: trajectories (same seeds as make_figures.py panel C)
k_style = {10: '-', 20: '--', 50: ':'}
for k in (10, 20, 50):
    pre = np.mean([H.simulate(1.0, k, p, 42 + r + k * 100) for r in range(n_reps)], axis=0)
    post = np.mean([H.simulate(0.0, k, p, 42 + r + k * 100 + 5000) for r in range(n_reps)], axis=0)
    ax_c.plot(np.arange(p.G), pre, color=pre_color, ls=k_style[k], alpha=0.85, label=f'h = 1, k = {k}')
    ax_c.plot(np.arange(p.G), post, color=post_color, ls=k_style[k], alpha=0.85, label=f'h = 0, k = {k}')
    print(f'  panel C: k={k} done')

ax_c.set(xlabel='Protocell generations', ylabel='Mean protocell fitness', xlim=(0, 500), ylim=(0, 1.05))
ax_c.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='0.8', handlelength=1.8, fontsize=6.5)
ax_c.set_title('C', loc='left', fontweight='bold', pad=6)

# ---- D: equilibrium fitness vs k (same seeds as make_figures.py panel D)
k_scan = np.array([1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100])
for h in (1.0, 0.9, 0.5, 0.0):
    means, stds = [], []
    
    for k in k_scan:
        res = []
        
        for r in range(n_reps):
            base = 1000 + r + k * 100
            seed = base if h == 1.0 else (base + 5000 if h == 0.0 else base + 10000)

            res.append(H.simulate(h, k, p, seed)[400:].mean())
        means.append(np.mean(res)); stds.append(np.std(res))

    ax_d.errorbar(k_scan, means, yerr=stds, color=h_colors[h], marker=h_markers[h], markersize=4, capsize=3, label=f'h = {h:g}')
    print(f'  panel D: h={h:g} done')

ax_d.set(xlabel='Network complexity, k', ylabel='Equilibrium fitness', xlim=(0, 105), ylim=(0, 1.05))
ax_d.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='0.8')
ax_d.set_title('D', loc='left', fontweight='bold', pad=6)
fig.tight_layout(w_pad=2.0)
dump_figure_data(fig, 'fig_S3')
fig.savefig('fig3CD_recreated.pdf')
print('Saved fig3CD_recreated.pdf and data/fig_S3.csv')