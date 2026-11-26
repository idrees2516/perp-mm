#!/usr/bin/env python3
"""Charts for the v0.7 production-readiness report (Template 07 blue family)."""
import matplotlib
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Template 07 palette
ACCENT = '#2d7ab3'
DEEP = '#1a4a7a'
MUTRED = '#a85a5a'
MUTED = '#5a7a96'
BORDER = '#c0d0e2'
TEXTP = '#142840'

OUT = '/home/z/my-project/scripts/report_assets'

# ---------------- Chart 1: fee-tier ladder (aggregate PnL per tier) ----------------
tiers = ['+1.50\n(desk)', '+1.00', '+0.50', '+0.25', '0.00\n(zero-maker)', '-0.50\n(rebate)']
best = [-4180, -3068, -1905, -1281, -586, 1432]
desk = [-15009, -14211, -13414, -13015, -12616, -11818]

fig, ax = plt.subplots(figsize=(8.6, 4.1), constrained_layout=True)
x = range(len(tiers))
w = 0.38
b1 = ax.bar([i - w/2 for i in x], best, width=w, color=ACCENT, label='best-d0 ladder (per-pair optimum)', zorder=3)
b2 = ax.bar([i + w/2 for i in x], desk, width=w, color=BORDER, label='desk 2-sigma ladder (uniform)', zorder=3)
for r, v in zip(b1, best):
    ax.text(r.get_x() + r.get_width()/2, v - 480 if v < 0 else v + 260, f'{v:+,.0f}',
            ha='center', va='top' if v < 0 else 'bottom', fontsize=8.2, color=ACCENT, fontweight='bold')
for r, v in zip(b2, desk):
    ax.text(r.get_x() + r.get_width()/2, v - 480, f'{v:+,.0f}', ha='center', va='top', fontsize=8.2, color=MUTED)
ax.axhline(0, color=TEXTP, lw=0.8)
ax.set_xticks(list(x)); ax.set_xticklabels(tiers, fontsize=9)
ax.set_ylabel('held-out PnL, 43-pair book (USD)', fontsize=9.5, color=TEXTP)
ax.set_ylim(-17500, 3200)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.spines['left'].set_color(BORDER); ax.spines['bottom'].set_color(BORDER)
ax.tick_params(colors=MUTED, labelsize=9)
ax.grid(axis='y', linestyle='--', alpha=0.2, linewidth=0.5, zorder=0)
ax.legend(loc='lower right', frameon=False, fontsize=8.5)
fig.savefig(f'{OUT}/chart_tiers.png', dpi=200)
plt.close(fig)

# ---------------- Chart 2: pairs by best-policy PnL (desk tier, this window) ----------------
pairs = [
    ('gate ADA/USDT', 571), ('okx XANT/USDT', 527), ('coinbase DOT/USD', 306),
    ('coinbase LINK/USD', 270), ('okx AERO/USDT', 231), ('okx XPDD/USDT', 219),
    ('gate LINK/USDT', 174), ('gate XRP/USDT', 116), ('bitget BTC/USDT', 93),
    ('coinbase SOL/USD', 50),
    ('gate ETH/USDT', -46), ('kraken BTC/USD', -167), ('okx XNVDL/USDT', -416),
    ('coinbase BCH/USD', -126), ('kraken AVAX/USD', -778),
]
pairs = sorted(pairs, key=lambda t: t[1])
labels = [p[0] for p in pairs]; vals = [p[1] for p in pairs]
colors = [ACCENT if v > 0 else MUTRED for v in vals]

fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
bars = ax.barh(labels, vals, color=colors, zorder=3, height=0.62)
for b, v in zip(bars, vals):
    ax.text(v + (18 if v > 0 else -18), b.get_y() + b.get_height()/2, f'{v:+,.0f}',
            va='center', ha='left' if v > 0 else 'right', fontsize=8.2,
            color=ACCENT if v > 0 else MUTRED, fontweight='bold')
ax.axvline(0, color=TEXTP, lw=0.8)
ax.set_xlabel('best-policy held-out PnL (USD), 39.5-min window, desk fee 1.5 bps', fontsize=9.5, color=TEXTP)
ax.set_xlim(-1050, 800)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.spines['left'].set_color(BORDER); ax.spines['bottom'].set_color(BORDER)
ax.tick_params(colors=MUTED, labelsize=8.6)
ax.grid(axis='x', linestyle='--', alpha=0.2, linewidth=0.5, zorder=0)
fig.savefig(f'{OUT}/chart_pairs.png', dpi=200)
plt.close(fig)
print('charts written to', OUT)
