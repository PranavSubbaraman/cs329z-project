"""Figure for the final report: detection, target-bug detection and localization per method, real bugs vs mutants.

Reads results/final/summary.json (written by scripts/summarize_final.py) and writes report/figs/detection.pdf (+ .png).
Bars are means over the three run indices; whiskers span the min and max run (Liger tests and other deterministic
methods have one run, so no whisker).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# fixed categorical order, colorblind-checked (worst adjacent CVD dE 11.8)
METHODS = [("full", "Full agent (Z3)", "#257de0"), ("no_z3", "Agent w/o Z3", "#f47230"),
           ("static", "Static LLM review", "#00b894"), ("random", "Random (budget-matched)", "#f2a600"),
           ("liger", "Liger tests", "#ee7fac")]
METRICS = [("detection_rate", "Detection"), ("target_detection_rate", "Target-bug\ndetection"),
           ("localization_rate", "Localization")]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def panel(ax, agg, title):
    n = len(METHODS)
    w = 0.8 / n
    for j, (key, label, color) in enumerate(METHODS):
        g = agg.get(key)
        if not g:
            continue
        for i, (mk, _) in enumerate(METRICS):
            d = g.get(mk)
            if d is None:
                continue
            x = i + (j - (n - 1) / 2) * w
            ax.bar(x, d["mean"] * 100, width=w - 0.02, color=color, edgecolor="white", linewidth=0.8,
                   label=label if i == 0 else None, zorder=2)
            if d["mean"] == 0:
                # a zero gets a visible stub and a "0" label so it reads as 0%, not as a missing bar
                ax.bar(x, 1.5, width=w - 0.02, color=color, linewidth=0, zorder=2)
                ax.text(x, 3, "0", ha="center", va="bottom", fontsize=6, color=INK2)
            if d.get("n", 1) > 1 and d["max"] > d["min"]:
                ax.plot([x, x], [d["min"] * 100, d["max"] * 100], color=INK, linewidth=1, zorder=3)
    ax.set_xticks(range(len(METRICS)), [m[1] for m in METRICS], fontsize=8, color=INK)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=7, color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="both", length=0)
    ax.set_title(title, fontsize=9, color=INK, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(ROOT, "results/final/summary.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "report/figs/detection"))
    ap.add_argument("--expansion", default=None,
                    help="also plot the expansion set's real bugs and pool the mutants from this combined summary: "
                         "EXPANSION_SUMMARY,COMBINED_SUMMARY (PREREGISTRATION.md deviation 11)")
    a = ap.parse_args()
    s = json.load(open(a.summary))

    def nbuggy(x):
        return len({r["instance"] for r in x["rows"]["real"] if r["side"] == "buggy"})

    if a.expansion:
        e, c = (json.load(open(f)) for f in a.expansion.split(","))
        panels = [(s["aggregate"]["real"], f"Real bugs, original ({nbuggy(s)} buggy)"),
                  (e["aggregate"]["real"], f"Real bugs, expansion ({nbuggy(e)} buggy)"),
                  (c["aggregate"]["mutants"], f"Mutants, all ({len(c.get('mutant_instances') or [])})")]
    else:
        panels = [(s["aggregate"]["real"], f"Real bugs ({nbuggy(s)} buggy instances)"),
                  (s["aggregate"]["mutants"], f"Mutants ({len(s.get('mutant_instances') or [])})")]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 if len(panels) == 2 else 7.4, 1.85), sharey=True)
    for ax, (agg, title) in zip(axes, panels):
        panel(ax, agg, title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(METHODS), fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.0, columnspacing=1.2, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print("wrote", a.out + ".pdf")


if __name__ == "__main__":
    main()
