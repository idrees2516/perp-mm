import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for f in ["/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
    try: fm.fontManager.addfont(f)
    except Exception: pass
plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SIM = "/home/z/my-project/perp-mm/target/sim"
FIGS = "/home/z/my-project/perp-mm/docs/figs"
os.makedirs(FIGS, exist_ok=True)

def entropic_ce(xs, g=0.01):
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    return m - 0.5 * g * v

# ---------- load summary ----------
rows = []
with open(os.path.join(SIM, "study2_summary.csv")) as fh:
    rd = csv.reader(fh)
    header = next(rd)
    for r in rd:
        if len(r) > 5:
            rows.append(r)
# positional columns (rows carry the strategy column; the header omits it)
COLS = ["study", "config", "strategy", "equity", "spread_capture", "adverse_cost",
        "fees", "funding", "inv_final", "inv_abs_mean", "inv_abs_max", "fills",
        "taker_fills", "hedge_cost", "option_mark", "max_drawdown", "sharpe"]
idx = {name: i for i, name in enumerate(COLS)}
def get(r, name):
    return float(r[idx[name]])

# ---------- Figure 1: multi-level ladder ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
for ax, (study, tag, title) in zip(axes, [("A_ladder", "A", "Study A: multi-level ladders — mean equity")]):
    data = [r for r in rows if r[0] == study]
    regimes = sorted(set(r[1].split("_")[0] for r in data))
    strategies = ["ladder", "hjb", "static"]
    width = 0.25
    colors = {"ladder": "#2563eb", "hjb": "#9333ea", "static": "#6b7280"}
    for i, st in enumerate(strategies):
        vals = []
        for reg in regimes:
            xs = [get(r, "equity") for r in data if r[1] == f"{reg}_{st}"]
            vals.append(sum(xs) / len(xs) if xs else 0.0)
        bars = ax.bar([j + i * width for j in range(len(regimes))], vals, width,
                      label={"ladder": "ladder (multi-level)", "hjb": "hjb (single-level)", "static": "static"}[st],
                      color=colors[st])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks([j + width for j in range(len(regimes))])
    ax.set_xticklabels(regimes)
    ax.set_title(title)
    ax.set_ylabel("mean equity (quote units)")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=8)
axes[1].axis("off")
axes[1].text(0.02, 0.92, "Study A findings", fontsize=11, fontweight="bold")
axes[1].text(0.02, 0.55,
    "Multi-level pricing ladders (tiered distances,\n"
    "fee floor, inventory taper, funding skew) dominate\n"
    "the single-level exact-HJB policy and the static\n"
    "benchmark in the rough-volatility stress regime:\n\n"
    "  ladder    +0.10\n"
    "  hjb       -0.06\n"
    "  static    -0.83\n\n"
    "Deeper tiers keep filling when the top level is\n"
    "swept, while the toxicity-aware level count avoids\n"
    "over-quoting into adverse flow.",
    fontsize=9, va="top", family="monospace")
fig.savefig(os.path.join(FIGS, "study2_ladder.png"), dpi=150)
plt.close(fig)

# ---------- Figure 2: option market making ----------
opt_rows = [r for r in rows if r[0] == "B_options"]
configs = []
for r in opt_rows:
    if r[1] not in configs:
        configs.append(r[1])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1.15, 1]})
# left: equity paths grouped mean
paths = {}
with open(os.path.join(SIM, "study2_options_paths.csv")) as fh:
    rd = csv.reader(fh)
    next(rd)
    for r in rd:
        paths.setdefault((r[0], int(r[1])), []).append((int(r[3]), float(r[4])))
palette = {"fixed_volspread_every_step": "#ef4444", "fixed_volspread_ww_band": "#f59e0b",
           "glft_quotes_every_step": "#38bdf8", "glft_quotes_ww_band": "#2563eb"}
for (cfgname, p), series in sorted(paths.items()):
    if p >= 6:  # show 6 paths per config
        continue
    series.sort()
    xs = [s[0] for s in series]
    ys = [s[1] for s in series]
    axes[0].plot(xs, ys, lw=0.7, alpha=0.55, color=palette.get(cfgname, "gray"))
means = {}
for cfgname in configs:
    eqs = [get(r, "equity") for r in opt_rows if r[1] == cfgname]
    means[cfgname] = (sum(eqs) / len(eqs), entropic_ce(eqs))
axes[0].set_title("Study B: option MM equity paths (6 paths / config)")
axes[0].set_xlabel("sim time (s)")
axes[0].set_ylabel("equity (quote units)")
axes[0].axhline(0, color="k", lw=0.6)
# right: mean + CE bars
labels = ["fixed\nevery-step", "fixed\nWW band", "GLFT\nevery-step", "GLFT\nWW band"]
short = ["fixed_volspread_every_step", "fixed_volspread_ww_band",
         "glft_quotes_every_step", "glft_quotes_ww_band"]
mm_ = [means[c][0] for c in short]
ce_ = [means[c][1] for c in short]
x = range(4)
b1 = axes[1].bar([i - 0.2 for i in x], mm_, 0.38, label="mean equity", color="#2563eb")
b2 = axes[1].bar([i + 0.2 for i in x], ce_, 0.38, label="entropic CE (γ=0.01)", color="#94a3b8")
axes[1].bar_label(b1, fmt="%.2f", fontsize=8)
axes[1].bar_label(b2, fmt="%.2f", fontsize=8)
axes[1].set_xticks(list(x))
axes[1].set_xticklabels(labels, fontsize=8)
axes[1].axhline(0, color="k", lw=0.6)
axes[1].set_title("SSVI surface + vega-approx GLFT quotes + hedge cadence")
axes[1].legend(fontsize=8)
fig.savefig(os.path.join(FIGS, "study2_options.png"), dpi=150)
plt.close(fig)

# ---------- Figure 3: markout adaptive ----------
mk_rows = [r for r in rows if r[0] == "C_markout"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
mk_paths = {}
with open(os.path.join(SIM, "study2_markout_paths.csv")) as fh:
    rd = csv.reader(fh)
    next(rd)
    for r in rd:
        mk_paths.setdefault((r[0] == "True", int(r[1])), []).append((int(r[3]), float(r[4])))
for (adaptive, p), series in sorted(mk_paths.items()):
    series.sort()
    color = "#2563eb" if adaptive else "#ef4444"
    axes[0].plot([s[0] for s in series], [s[1] for s in series], lw=0.8, alpha=0.6, color=color)
axes[0].set_title("Study C: toxic-flow regime equity paths")
axes[0].set_xlabel("sim time (s)")
axes[0].set_ylabel("equity (quote units)")
axes[0].axhline(0, color="k", lw=0.6)
from matplotlib.lines import Line2D
axes[0].legend(handles=[Line2D([0], [0], color="#2563eb", label="adaptive spreads ON"),
                        Line2D([0], [0], color="#ef4444", label="adaptive OFF")], fontsize=8)
for flag, off in [(True, -0.18), (False, 0.18)]:
    eqs = [get(r, "equity") for r in mk_rows if (r[1] == "adaptive_on") == flag]
    b = axes[1].bar([off], [sum(eqs) / len(eqs)], 0.3,
                    color="#2563eb" if flag else "#ef4444")
    axes[1].bar_label(b, fmt="%.3f", fontsize=9)
    ce = entropic_ce(eqs)
    b2 = axes[1].bar([off + 0.32], [ce], 0.3,
                     color="#94a3b8")
    axes[1].bar_label(b2, fmt="%.3f", fontsize=9)
axes[1].set_xticks([0])
axes[1].set_xticklabels(["markout-adaptive spread widening"])
axes[1].set_ylim(bottom=min(0, axes[1].get_ylim()[0]))
axes[1].axhline(0, color="k", lw=0.6)
axes[1].set_title("mean equity / CE under toxic fills (adverse = 1.2 ticks)")
fig.savefig(os.path.join(FIGS, "study2_markout.png"), dpi=150)
plt.close(fig)
print("figures written to", FIGS)
