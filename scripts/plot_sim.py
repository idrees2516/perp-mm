#!/usr/bin/env python3
"""Plot the Monte-Carlo comparison figures from the mm_sim CSVs."""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIM_DIR = sys.argv[1] if len(sys.argv) > 1 else "target/sim"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "docs/figs"
os.makedirs(OUT_DIR, exist_ok=True)

COLORS = {
    "static": "#888888",
    "as": "#1f77b4",
    "hjb": "#d62728",
    "queue": "#2ca02c",
    "micro": "#9467bd",
    "options": "#8c564b",
}


def load_summary():
    path = os.path.join(SIM_DIR, "mc_summary.csv")
    rows = []
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        for r in reader:
            rows.append(r)
    return header, rows


def main():
    header, rows = load_summary()
    regimes = sorted({r[0] for r in rows})
    strategies = ["static", "as", "hjb", "queue", "micro", "options"]

    # --- Figure 1: mean equity +/- std per strategy per regime ---
    fig, axes = plt.subplots(1, len(regimes), figsize=(6 * len(regimes), 4.2), squeeze=False)
    for j, regime in enumerate(regimes):
        ax = axes[0][j]
        sub = [r for r in rows if r[0] == regime]
        by = {r[1]: r for r in sub}
        xs, ys, es = [], [], []
        for i, s in enumerate(strategies):
            if s not in by:
                continue
            r = by[s]
            xs.append(i)
            ys.append(float(r[2]))
            es.append(float(r[3]))
        ax.bar(xs, ys, yerr=es, capsize=4, color=[COLORS[s] for s in strategies if s in by], alpha=0.85)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(strategies, rotation=30)
        ax.set_title(f"regime: {regime}")
        ax.set_ylabel("mean equity (quote units)")
    fig.suptitle("Monte-Carlo strategy comparison — mean equity ± 1 std")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "mc_equity.png"), dpi=140)
    print("wrote", os.path.join(OUT_DIR, "mc_equity.png"))

    # --- Figure 2: max inventory vs max drawdown scatter ---
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for regime in regimes:
        sub = [r for r in rows if r[0] == regime]
        marker = "o" if regime == "baseline" else "^"
        for r in sub:
            ax.scatter(
                float(r[9]),
                float(r[12]),
                color=COLORS.get(r[1], "#333"),
                marker=marker,
                s=70,
                alpha=0.85,
                label=None,
            )
    # legend proxies
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", mfc=c, ms=10, label=s)
        for s, c in COLORS.items()
    ]
    handles += [
        plt.Line2D([0], [0], marker="o", color="w", mfc="#555", ms=10, label="baseline"),
        plt.Line2D([0], [0], marker="^", color="w", mfc="#555", ms=10, label="rough_stress"),
    ]
    ax.legend(handles=handles, fontsize=8, ncol=2)
    ax.set_xlabel("mean max |inventory| (lots)")
    ax.set_ylabel("mean max drawdown (quote units)")
    ax.set_title("Inventory risk vs drawdown")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "mc_inventory_drawdown.png"), dpi=140)
    print("wrote", os.path.join(OUT_DIR, "mc_inventory_drawdown.png"))

    # --- Figure 3: sample equity paths ---
    path = os.path.join(SIM_DIR, "mc_equity_paths.csv")
    if os.path.exists(path):
        fig, axes = plt.subplots(1, len(regimes), figsize=(6 * len(regimes), 4.2), squeeze=False)
        with open(path) as f:
            reader = csv.DictReader(f)
            data = list(reader)
        for j, regime in enumerate(regimes):
            ax = axes[0][j]
            sub = [d for d in data if d["regime"] == regime and d["path"] == "0"]
            for s in strategies:
                pts = [(int(d["step"]), float(d["equity"])) for d in sub if d["strategy"] == s]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, color=COLORS[s], lw=1.4, label=s)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"regime: {regime} (sample path 0)")
            ax.set_xlabel("minute of session")
            ax.set_ylabel("equity (quote units)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "mc_equity_paths.png"), dpi=140)
        print("wrote", os.path.join(OUT_DIR, "mc_equity_paths.png"))


if __name__ == "__main__":
    main()
