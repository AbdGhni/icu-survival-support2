"""Gradio demo: survival curves for a hypothetical patient from the Cox and
gradient boosting models. Unset variables take the training-set median (for
example "normal" physiology). Research demo on 1989-1994 data, not a clinical
tool.

Run from the repository root after src/survival.py: python demo/app.py
"""
import pathlib

import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
M = joblib.load(ROOT / "results/models.joblib")
COLS, MED, SC = M["columns"], M["median"], M["scaler"]
GROUPS = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Lung Cancer", "MOSF w/Malig", "Coma", "Colon Cancer", "Cirrhosis"]
DZCLASS = {"ARF/MOSF w/Sepsis": "ARF/MOSF", "MOSF w/Malig": "ARF/MOSF", "CHF": "COPD/CHF/Cirrhosis",
           "COPD": "COPD/CHF/Cirrhosis", "Cirrhosis": "COPD/CHF/Cirrhosis", "Lung Cancer": "Cancer",
           "Colon Cancer": "Cancer", "Coma": "Coma"}


# APACHE III (aps) is derived from the SUPPORT physiology score (sps) with a
# linear fit on the training data, so the two correlated scores stay consistent.
APS_A, APS_B = M["aps_from_sps"]


def make_row(age, sex, group, cancer, n_comorb, sps, scoma):
    x = MED.copy()
    for c in COLS:
        if c.startswith(("sex_", "dzgroup_", "dzclass_", "ca_", "income_", "race_")):
            x[c] = 0.0
    x["age"], x["num.co"], x["sps"], x["scoma"] = age, n_comorb, sps, scoma
    x["aps"] = APS_A + APS_B * sps
    # reference categories for variables not shown: the most frequent ones in the training data
    for col in M["reference_categories"]:
        x[col] = 1.0
    for col in (f"sex_{sex}", f"dzgroup_{group}", f"dzclass_{DZCLASS[group]}", f"ca_{cancer}"):
        if col in x.index:
            x[col] = 1.0
    return SC.transform(pd.DataFrame([x[COLS]]))


def predict(age, sex, group, cancer, n_comorb, sps, scoma):
    X = make_row(age, sex, group, cancer, n_comorb, sps, scoma)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    rows = []
    for name, key in [("Cox PH", "cox"), ("Gradient boosting", "gbm")]:
        fn = M[key].predict_survival_function(X)[0]
        t = np.arange(1, 731)
        ax.step(t, fn(t), where="post", label=name)
        rows.append({"model": name, **{f"{d} days": f"{100 * fn(d):.0f}%" for d in (30, 180, 365)}})
    ax.set_ylim(0, 1)
    ax.set_xlabel("days after study entry")
    ax.set_ylabel("predicted survival")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


with gr.Blocks(title="SUPPORT survival models") as app:
    gr.Markdown("# Predicted survival for a seriously ill hospitalised adult (SUPPORT, 1989-1994)\n"
                "Cox and gradient boosting survival models. Variables not shown take the training median (numbers) "
                "or the most frequent category (income, race). "
                "Research demo on 30-year-old data: not for clinical decisions.")
    with gr.Row():
        with gr.Column():
            age = gr.Slider(18, 100, value=65, step=1, label="Age")
            sex = gr.Radio(["male", "female"], value="male", label="Sex")
            group = gr.Dropdown(GROUPS, value="CHF", label="Disease group")
            cancer = gr.Radio(["no", "yes", "metastatic"], value="no", label="Cancer")
            n_comorb = gr.Slider(0, 9, value=2, step=1, label="Number of comorbidities")
            sps = gr.Slider(0, 100, value=24, step=1, label="SUPPORT physiology score, day 3 (median 24)")
            scoma = gr.Slider(0, 100, value=0, step=1, label="SUPPORT coma score, day 3 (0 = no coma)")
            btn = gr.Button("Predict")
        with gr.Column():
            plot = gr.Plot()
            table = gr.Dataframe()
    inputs = [age, sex, group, cancer, n_comorb, sps, scoma]
    btn.click(predict, inputs, [plot, table])
    app.load(predict, inputs, [plot, table])

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7866)
