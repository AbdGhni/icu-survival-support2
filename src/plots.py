"""Figures from results/survival_results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = pathlib.Path(__file__).resolve().parents[1] / "results"
r = json.load(open(R / "survival_results.json"))
NAMES = {"cox_ph": "Cox PH", "random_survival_forest": "Random survival forest",
         "gradient_boosting": "Gradient boosting"}

# Uno's C at 180 days, same patients: (A) vs the SUPPORT model, (B) vs physicians
cp = r["comparators_same_patients"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
for ax, key, est_label in [(axes[0], "support_model_6m", "SUPPORT model\n6-month estimate"),
                           (axes[1], "physician_6m", "Physicians'\n6-month estimate")]:
    e = cp[key]
    labels = [est_label, "Random survival\nforest", "Cox PH", "Gradient\nboosting"]
    vals = [e["estimate"]["uno_c_180d"], e["random_survival_forest"]["uno_c_180d"], e["cox_ph"]["uno_c_180d"],
            e["gradient_boosting"]["uno_c_180d"]]
    ax.barh(labels, vals, color=["#bdbdbd", "#6baed6", "#6baed6", "#6baed6"], edgecolor="black")
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.5, 0.82)  # 0.5 = random ranking
    ax.set_title(f"Same {e['n']:,} test patients", fontsize=9)
    ax.set_xlabel("Uno's C-index, deaths within 180 days")
fig.suptitle("Ranking patients by 6-month risk of death: models vs day-3 estimates", fontsize=10)
fig.tight_layout()
fig.savefig(R / "c_index_comparison.png", dpi=150)

# Calibration at 180 days
fig, ax = plt.subplots(figsize=(4.6, 4.6))
for k, m in [("cox_ph", "o-"), ("random_survival_forest", "s--"), ("gradient_boosting", "^-")]:
    c = r["calibration_180d"][k]
    ax.plot([x["predicted"] for x in c], [x["observed_km"] for x in c], m, ms=4, label=NAMES[k])
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.set_xlabel("predicted 180-day survival (decile mean)")
ax.set_ylabel("observed 180-day survival (Kaplan-Meier)")
ax.set_title("Calibration at 6 months, test split", fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(R / "calibration_180d.png", dpi=150)
print("ok")
