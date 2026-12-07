"""Figure 9: the candidates the training flow compares, and the Optuna search (AutoML slide).

Run: python -m src.eda.fig9_algorithm_search

Values are the validation metrics logged in MLflow by `python -m flows.training_flow --tune`
(the frozen run: registry version 2, v1.1.0, threshold 0.74).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAROON, GRAY, INK, MUTED = "#800000", "#d6d6d6", "#333333", "#777777"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#bbbbbb"})

names = ["Majority\n(flag nothing)", "Lead-time\nrule", "Logistic\nregression",
         "Gradient\nboosting", "Gradient boosting\n+ Optuna"]
cost = [333.7, 316.5, 265.1, 255.5, 248.4]
prauc = [0.334, 0.528, 0.678, 0.733, 0.737]
trials = [0.71938, 0.71312, 0.72105, 0.71660, 0.73508, 0.72945, 0.71356, 0.73419, 0.73244, 0.72945,
          0.72992, 0.73523, 0.73593, 0.73271, 0.73310, 0.73725, 0.73734, 0.72184, 0.72919, 0.73119,
          0.73475, 0.73360, 0.73355, 0.73150, 0.73581, 0.73125, 0.72284, 0.73365, 0.73703, 0.73742]

fig, (a, b) = plt.subplots(1, 2, figsize=(16, 10), dpi=100, gridspec_kw={"width_ratios": [1.25, 1]})
fig.patch.set_facecolor("white")

bars = a.bar(range(5), cost, color=[GRAY] * 4 + [MAROON], width=0.62)
for i, (c, p) in enumerate(zip(cost, prauc)):
    a.text(i, c + 5, f"{c:.1f}", ha="center", va="bottom", fontsize=17, fontweight="bold", color=INK)
    a.text(i, 18, f"PR-AUC\n{p:.3f}", ha="center", va="bottom", fontsize=12.5,
           color="white" if i == 4 else INK)
a.set_xticks(range(5), names, fontsize=13, color=INK)
a.set_ylim(0, 380)
a.set_title("Candidates logged in MLflow\nvalidation cost per 1,000 bookings (r = 2, lower is better)",
            fontsize=16, color=INK, pad=14)
a.spines[["top", "right"]].set_visible(False)
a.yaxis.grid(True, color="#eeeeee")
a.set_axisbelow(True)

x = list(range(len(trials)))
best, run = [], 0
for v in trials:
    run = max(run, v)
    best.append(run)
b.scatter(x, trials, s=55, color="#9aa7b8", zorder=3, label="trial")
b.step(x, best, where="post", color=MAROON, lw=2.5, zorder=4, label="best so far")
b.scatter([29], [trials[29]], s=160, facecolor="none", edgecolor=MAROON, lw=2.5, zorder=5)
b.annotate("chosen: trial 29\nPR-AUC 0.737, cost 248.4\nthreshold 0.74", xy=(29, trials[29]),
           xytext=(16.5, 0.7215), fontsize=13.5, color=INK,
           arrowprops={"arrowstyle": "->", "color": MAROON, "lw": 1.5})
b.axhline(0.7328, color=MUTED, ls="--", lw=1.4)
b.text(0.3, 0.7331, "untuned gradient boosting 0.733", color=MUTED, fontsize=12, va="bottom")
b.set_xlabel("Optuna trial (TPE sampler, seed 0)", fontsize=14, color=INK)
b.set_ylabel("validation PR-AUC", fontsize=14, color=INK)
b.set_title("Optuna search on gradient boosting\n30 trials, each one an MLflow run", fontsize=16,
            color=INK, pad=14)
b.set_xlim(-1, 30.5)
b.set_ylim(0.709, 0.7405)
b.spines[["top", "right"]].set_visible(False)
b.yaxis.grid(True, color="#eeeeee")
b.legend(loc="lower right", frameon=False, fontsize=12.5)

fig.tight_layout(w_pad=4)
OUT = Path(__file__).resolve().parents[2] / "docs" / "figures" / "fig9_algorithm_search.png"
fig.savefig(OUT, facecolor="white")
print(OUT)
