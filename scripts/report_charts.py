#!/usr/bin/env python3
"""Charts for the perp-mm profitability + RL research reports.
Follows typesetting/charts.md: no top/right spines, dashed grid at 20%
opacity, 2.5pt lines, first/last/max/min labels only, legend without
border, palette-derived colors.
"""
import json
import os
import csv

import matplotlib
import matplotlib.pyplot as plt
matplotlib.font_manager.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
matplotlib.font_manager.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = '/home/z/my-project/report_assets'
DATA = '/home/z/my-project/perp-mm/data'
os.makedirs(OUT, exist_ok=True)

# Report 1 palette
C1_ACCENT = '#87702a'
C1_ACCENT2 = '#5e42b2'
C1_HEADER = '#7c704a'
C1_ICON = '#a8914b'
C1_TEXT = '#272624'
C1_MUTED = '#908d86'
C1_ERR = '#a2534c'
C1_OK = '#42895a'
# Report 2 palette
C2_ACCENT = '#8d7325'
C2_ACCENT2 = '#775acd'
C2_HEADER = '#736844'
C2_TEXT = '#22211f'
C2_MUTED = '#85827b'


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(C1_MUTED)
    ax.spines['bottom'].set_color(C1_MUTED)
    ax.tick_params(colors=C1_TEXT, labelsize=9)
    ax.grid(True, linestyle='--', alpha=0.2, linewidth=0.5)


# ---------------------------------------------------------------- chart 1
# Real BTC-PERPETUAL tape: mid path + EWMA sigma (the backtest's ground truth)
tape = json.load(open(f'{DATA}/deribit/perp_trades_12h.json'))['trades']
ts = [t['timestamp'] / 60000.0 for t in tape]  # minutes since window start
t0 = ts[0]
ts = [x - t0 for x in ts]
px = [t['price'] for t in tape]
# EWMA sigma per second (same estimator as the backtest)
last_px, last_ts, sig = px[0], tape[0]['timestamp'], 6.0
sig_series, sig_t = [], []
for t, p in zip(tape, px):
    if t['timestamp'] > last_ts:
        dt = max((t['timestamp'] - last_ts), 1) / 1000.0
        r = (p / last_px) ** 0 if False else (p / last_px)
        var = (r.ln() if hasattr(r, 'ln') else __import__('math').log(r)) ** 2 / max(dt, 0.5)
        sig = (0.94 * sig * sig + 0.06 * var) ** 0.5
        sig_series.append(sig)
        sig_t.append((t['timestamp'] / 60000.0) - t0)
        last_px = p
        last_ts = t['timestamp']

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True,
                               gridspec_kw={'height_ratios': [2.4, 1]})
step = max(1, len(ts) // 2000)
ax1.plot(ts[::step], px[::step], color=C1_ACCENT, linewidth=1.1)
style_ax(ax1)
ax1.set_ylabel('BTC-PERPETUAL price (USD)', fontsize=9, color=C1_TEXT)
imin, imax = min(range(len(px)), key=lambda i: px[i]), max(range(len(px)), key=lambda i: px[i])
ax1.annotate(f'max {px[imax]:,.0f}', (ts[imax], px[imax]), textcoords='offset points',
             xytext=(-40, 6), fontsize=8, color=C1_TEXT)
ax1.annotate(f'min {px[imin]:,.0f}', (ts[imin], px[imin]), textcoords='offset points',
             xytext=(-40, -12), fontsize=8, color=C1_TEXT)
ax2.plot(sig_t, sig_series, color=C1_ACCENT2, linewidth=1.6)
style_ax(ax2)
ax2.set_ylabel('sigma (USD/s^0.5, EWMA)', fontsize=9, color=C1_TEXT)
ax2.set_xlabel('minutes (80,000 real trades, 1.49 h window)', fontsize=9, color=C1_TEXT)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/tape_mid.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chart 2
# Live session: real mid vs our AS quotes
rows = list(csv.DictReader(open(f'{DATA}/backtest/live_session.csv')))
lt = [(float(r['ts']) / 1000.0) for r in rows]
lt0 = lt[0]
lt = [x - lt0 for x in lt]
mid = [float(r['mid']) for r in rows]
bid = [float(r['bid']) for r in rows]
ask = [float(r['ask']) for r in rows]
sz = [float(r['bid_contracts']) for r in rows]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True,
                               gridspec_kw={'height_ratios': [2.4, 1]})
ax1.plot(lt, mid, color=C1_TEXT, linewidth=1.6, label='live mid')
ax1.plot(lt, bid, color=C1_OK, linewidth=1.2, linestyle='--', label='our bid')
ax1.plot(lt, ask, color=C1_ERR, linewidth=1.2, linestyle='--', label='our ask')
style_ax(ax1)
ax1.legend(loc='lower left', frameon=False, fontsize=8, ncol=3)
ax1.set_ylabel('price (USD)', fontsize=9, color=C1_TEXT)
ax2.plot(lt, sz, color=C1_ICON, linewidth=1.6, marker='o', markersize=2.5)
style_ax(ax2)
ax2.set_ylabel('quoted size (contracts)', fontsize=9, color=C1_TEXT)
ax2.set_xlabel('seconds (30 polls x 2 s, live Deribit book)', fontsize=9, color=C1_TEXT)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/live_quotes.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chart 3
# Options replay: per-instrument PnL vs fees
insts = ['BTC-27NOV26-\n50000-P', 'BTC-27NOV26-\n56000-P', 'BTC-27NOV26-\n62000-P']
pnl_usd = [-399.4, 2207.5, 17492.0]
fees_usd = [399.4 * 0.0, 896.0, 1771.0]
opts = list(csv.DictReader(open(f'{DATA}/backtest/options_replay.csv')))
pnl_usd = [float(r['pnl_usd']) for r in opts]
fees_usd = [float(r['fees_btc']) * 62000 for r in opts]
insts = [r['instrument'].replace('BTC-27NOV26-', '') for r in opts]
fig, ax = plt.subplots(figsize=(7.4, 3.2))
y = range(len(insts))
bars = ax.barh([i + 0.21 for i in y], pnl_usd, height=0.38, color=C1_ACCENT, label='PnL (USD)')
ax.barh([i - 0.21 for i in y], fees_usd, height=0.38, color=C1_ICON, alpha=0.55, label='fees paid (USD)')
ax.set_yticks(list(y))
ax.set_yticklabels(insts, fontsize=9)
style_ax(ax)
ax.axvline(0, color=C1_MUTED, linewidth=0.8)
for i, v in enumerate(pnl_usd):
    ax.annotate(f'{v:+,.0f}', (v, i + 0.21), textcoords='offset points',
                xytext=(6 if v > 0 else -6, -3), fontsize=8,
                ha='left' if v > 0 else 'right', color=C1_TEXT)
ax.legend(loc='lower right', frameon=False, fontsize=8)
ax.set_xlabel('USD over the 48 h real option tape (fills only through our IV quotes)', fontsize=9, color=C1_TEXT)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/options_pnl.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chart 4
# Venue fee economics (verified schedules, bps of notional)
venues = ['Deribit\nperp', 'Derive\nperp', 'Deribit\nblock', 'Deribit\noptions', 'Derive\noptions', 'Aevo\noptions', 'Paradigm\nmaker']
maker = [1.5, 1.0, 2.5, 3.0, 1.0, 3.0, 2.5]
taker = [3.5, 3.0, 2.5, 3.0, 3.0, 5.0, 2.5]
x = range(len(venues))
fig, ax = plt.subplots(figsize=(7.4, 3.0))
ax.bar([i - 0.21 for i in x], maker, width=0.38, color=C1_ACCENT, label='maker')
ax.bar([i + 0.21 for i in x], taker, width=0.38, color=C1_ACCENT2, alpha=0.8, label='taker')
ax.set_xticks(list(x))
ax.set_xticklabels(venues, fontsize=8)
style_ax(ax)
ax.set_ylabel('fee (bps of notional)', fontsize=9, color=C1_TEXT)
ax.legend(frameon=False, fontsize=8, loc='upper right')
ax.annotate('Derive options add a $0.50 taker base fee;\noption fees cap at 12.5% of premium',
            (0.02, 0.86), xycoords='axes fraction', fontsize=7.5, color=C1_MUTED)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/venue_fees.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chart 5
# RL training curve
tr = list(csv.DictReader(open(f'{DATA}/backtest/rl_training.csv')))
it = [float(r['iter']) for r in tr]
mr = [float(r['mean_return']) for r in tr]
ent = [float(r['entropy']) for r in tr]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.2), sharex=True,
                               gridspec_kw={'height_ratios': [2.2, 1]})
ax1.plot(it, mr, color=C2_ACCENT, linewidth=2.0)
style_ax(ax1)
ax1.set_ylabel('mean episode return (risk-shaped)', fontsize=9, color=C2_TEXT)
ax1.axhline(0, color=C2_MUTED, linewidth=0.8)
ax2.plot(it, ent, color=C2_ACCENT2, linewidth=1.8)
style_ax(ax2)
ax2.set_ylabel('policy entropy (nats)', fontsize=9, color=C2_TEXT)
ax2.set_xlabel('PPO iteration (60 iters x 10 episodes x 12,000 venue steps)', fontsize=9, color=C2_TEXT)
ax2.axhline(1.9459, color=C2_MUTED, linewidth=0.8, linestyle='--')
ax2.annotate('max entropy ln(7) = 1.946 (uniform policy)', (0.02, 0.18),
             xycoords='axes fraction', fontsize=7.5, color=C2_MUTED)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/rl_training.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chart 6
# RL evaluation: baseline vs tuned across regimes (|I| and maxDD)
ev = list(csv.DictReader(open(f'{DATA}/backtest/rl_eval.csv')))
d = {r['policy']: r for r in ev}
regimes = ['standard\n(Deribit fees)', 'rough-vol\nstress', 'rebate venue\n(maker -0.05 bps)']
base_inv = [float(d['baseline']['mean_abs_inv']), float(d['baseline_stress']['mean_abs_inv']), float(d['baseline_rebate']['mean_abs_inv'])]
tuned_inv = [float(d['tuned']['mean_abs_inv']), float(d['tuned_stress']['mean_abs_inv']), float(d['tuned_rebate']['mean_abs_inv'])]
base_dd = [float(d['baseline']['max_dd']), float(d['baseline_stress']['max_dd']), float(d['baseline_rebate']['max_dd'])]
tuned_dd = [float(d['tuned']['max_dd']), float(d['tuned_stress']['max_dd']), float(d['tuned_rebate']['max_dd'])]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
x = range(3)
w = 0.36
b1 = ax1.bar([i - w / 2 for i in x], base_inv, width=w, color=C2_MUTED, label='baseline (1,1,1)')
t1 = ax1.bar([i + w / 2 for i in x], tuned_inv, width=w, color=C2_ACCENT, label='PPO-tuned')
ax1.set_xticks(list(x))
ax1.set_xticklabels(regimes, fontsize=8)
style_ax(ax1)
ax1.set_ylabel('mean |inventory| (lots)', fontsize=9, color=C2_TEXT)
ax1.legend(frameon=False, fontsize=7.5, loc='upper left')
for i, (bv, tv) in enumerate(zip(base_inv, tuned_inv)):
    ax1.annotate(f'-{(1 - tv / bv) * 100:.0f}%', (i + w / 2, tv), textcoords='offset points',
                 xytext=(0, 4), fontsize=7.5, ha='center', color=C2_ACCENT)
ax2.bar([i - w / 2 for i in x], base_dd, width=w, color=C2_MUTED, label='baseline')
ax2.bar([i + w / 2 for i in x], tuned_dd, width=w, color=C2_ACCENT, label='PPO-tuned')
ax2.set_xticks(list(x))
ax2.set_xticklabels(regimes, fontsize=8)
style_ax(ax2)
ax2.set_ylabel('max drawdown', fontsize=9, color=C2_TEXT)
for i, (bv, tv) in enumerate(zip(base_dd, tuned_dd)):
    ax2.annotate(f'-{(1 - tv / bv) * 100:.0f}%', (i + w / 2, tv), textcoords='offset points',
                 xytext=(0, 4), fontsize=7.5, ha='center', color=C2_ACCENT)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/rl_eval.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chart 7
# Learned policy probe: action distributions (5 states x 7 actions)
import numpy as np
actions = ['keep', 'widen', 'tighten', 'skew+', 'skew-', 'size+', 'size-']
probes = {
    'calm, flat': [0.25, 0.26, 0.01, 0.41, 0.01, 0.04, 0.02],
    'vol doubled': [0.24, 0.26, 0.01, 0.41, 0.02, 0.04, 0.02],
    'long inventory': [0.24, 0.26, 0.01, 0.41, 0.02, 0.05, 0.02],
    'buy pressure': [0.25, 0.23, 0.01, 0.43, 0.02, 0.05, 0.02],
    'jump + vol': [0.23, 0.23, 0.02, 0.39, 0.03, 0.06, 0.03],
}
M = np.array([probes[k] for k in probes])
fig, ax = plt.subplots(figsize=(7.4, 3.0))
im = ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    'pal', ['#ffffff', C2_ACCENT]), aspect='auto', vmin=0, vmax=0.5)
ax.set_xticks(range(len(actions)))
ax.set_xticklabels(actions, fontsize=9)
ax.set_yticks(range(len(probes)))
ax.set_yticklabels(list(probes.keys()), fontsize=9)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                color=C2_TEXT if M[i, j] < 0.3 else 'white')
ax.spines[:].set_visible(False)
ax.tick_params(colors=C2_TEXT, length=0)
fig.tight_layout(pad=1.6)
fig.savefig(f'{OUT}/rl_policy.png', dpi=200)
plt.close(fig)

print('charts written to', OUT, os.listdir(OUT))
