# Can machine learning beat a 1995 prognostic model? Survival prediction on SUPPORT

The SUPPORT study (9,105 seriously ill adults, five US teaching hospitals, 1989-1994) recorded, at day 3, two 6-month survival estimates for each patient: one from the study's own prognostic model, one from the treating physician. This project fits three survival models on the same day-3 data and compares them with both estimates, on the same held-out patients.

Short answer: the models match the 1995 prognostic model and are slightly, but not significantly, better than the physicians. A first version appeared to beat both; the gain came from a variable measured after day 3 (see "A leak that changed the conclusion").

Research project on public, de-identified data. Not a clinical tool.

![C-index comparison](results/c_index_comparison.png)

## Data and setup

- **Cohort:** SUPPORT2 (Vanderbilt Biostatistics, F. Harrell; distributed by the UCI Machine Learning Repository). 9,105 patients in 8 disease groups: acute respiratory failure or multi-organ failure with sepsis, multi-organ failure with malignancy, heart failure, COPD, cirrhosis, coma, lung cancer and colon cancer. 68% died during follow-up (up to 5.5 years; median follow-up 2.8 years by reverse Kaplan-Meier).
- **Outcome:** time to death (`d.time`, days), censored at last follow-up.
- **Predictors:** 31 variables measured at or before day 3: age, sex, disease group, cancer status, number of comorbidities, physiology scores (SUPPORT, APACHE III, coma), vital signs, labs, activities of daily living, education, income, race.
- **Excluded**, because they are outcomes, measured after day 3, or predictions: in-hospital death, length of stay, costs, average TISS score (days 3-25), do-not-resuscitate orders, the imputed ADL score, the SUPPORT model's estimates (`surv2m`, `surv6m`) and the physicians' estimates (`prg2m`, `prg6m`). The last four serve as comparators.
- **Missing labs** are filled with the "normal" values recommended for SUPPORT (Harrell, *Regression Modeling Strategies*), with a missing-value indicator; other gaps with the training median.
- **Split:** 80% training, 20% test (1,821 patients, 1,240 deaths), stratified on death, seed 42. Every number below is on the test patients.
- **Models (scikit-survival):** Cox proportional hazards (ridge penalty), random survival forest (300 trees), gradient boosting survival (300 trees, depth 3). No hyperparameter search.

## Results

### Comparison with the day-3 estimates (primary analysis)

Both estimates are 6-month survival probabilities, so they are compared at 6 months: Uno's C-index for deaths within 180 days and the time-dependent AUC at 180 days, on exactly the same patients. Differences come from a paired bootstrap over test patients (500 resamples); the intervals do not include the variability of model fitting.

| Same patients | Estimate | Uno's C (180 d) | AUC at 180 d | Model minus estimate, Uno's C (95% CI) |
|---|---|---|---|---|
| All 1,821 | SUPPORT prognostic model | 0.758 | 0.797 | |
| | Cox PH | 0.758 | 0.800 | 0.000 (-0.008 to 0.008) |
| | Gradient boosting | 0.759 | 0.802 | +0.001 (-0.008 to 0.009) |
| | Random survival forest | 0.730 | 0.783 | -0.028 (-0.037 to -0.017) |
| 1,464 with a physician estimate | Physicians | 0.741 | 0.780 | |
| | Cox PH | 0.753 | 0.796 | +0.013 (-0.008 to 0.031) |
| | Gradient boosting | 0.753 | 0.799 | +0.013 (-0.008 to 0.032) |
| | Random survival forest | 0.724 | 0.778 | -0.017 (-0.038 to 0.005) |

### The models over the whole follow-up

| Model | Harrell's C | Time-dependent AUC at 30 / 180 / 365 days | Integrated Brier score (2 years) | Mean calibration error at 180 days |
|---|---|---|---|---|
| Cox PH | 0.737 | 0.811 / 0.800 / 0.794 | 0.177 | 0.030 |
| Random survival forest | 0.717 | 0.769 / 0.783 / 0.787 | 0.178 | 0.065 |
| Gradient boosting | 0.741 | 0.807 / 0.802 / 0.799 | 0.175 | 0.040 |

Calibration error: mean absolute gap between predicted and Kaplan-Meier observed 180-day survival across deciles of predicted risk, weighted by decile size. All numbers: `results/survival_results.json`.

## What the results show

1. **The 1995 SUPPORT model is hard to beat.** On the same day-3 data, Cox and gradient boosting rank patients exactly as well as it does at 6 months (difference 0.000 and +0.001). It was built by experts on these variables, so this is not surprising, but it is a useful baseline check for any "AI beats the score" claim. If anything, the comparison favours the SUPPORT model: according to Knaus et al. (1995) it was developed on Phase I patients, and some of them are probably in this test split (the dataset has no phase variable to check).
2. **The models rank patients slightly better than the physicians, but the difference is not significant** (+0.013, interval -0.008 to 0.031). The physicians' estimates are rounded (48 distinct values, mostly 0.5, 0.6, 0.8), which creates ties and lowers their C-index; they were recorded for the trial, not as a forecasting competition.
3. **The random survival forest is the weakest model** and is significantly worse than the SUPPORT model (-0.028). It is also the least calibrated: it compresses predictions towards the middle and is optimistic for the sickest patients (18% predicted vs 6% observed 180-day survival in the first decile). Cox is the best calibrated (mean error 0.030).
4. **Discrimination differs a lot by disease** (`by_disease_group` in the results file): Cox reaches 0.77 for cirrhosis and 0.74 for sepsis or multi-organ failure, but 0.65-0.67 for heart failure, COPD, lung and colon cancer.
5. **Proportional hazards do not hold for the acute severity scores.** A Schoenfeld residual test on an unpenalised Cox model rejects proportionality for the SUPPORT physiology, APACHE III, coma scores and comorbidity count (p < 1e-12), but not for age (p = 0.80): acute severity weighs on early deaths more than on late ones. Time-varying effects or horizon-specific models are the natural next step.

## A leak that changed the conclusion

The first version of this project included `avtisst`, the average TISS score (intensity of care). It was the model's strongest predictor (hazard ratio 1.46 per standard deviation), and with it Cox and gradient boosting beat the SUPPORT model by 2 to 3 C-index points, with intervals excluding zero. An independent review pointed out that the SUPPORT documentation defines `avtisst` as the average over days 3 to 25: it describes care given after the prediction time, and patients who die early receive intensive care. Removing it erased the gain over the SUPPORT model. The test suite now checks that no post-baseline variable is used.

## Limitations

- Data from 1989-1994, five US hospitals: treatments and survival have changed. The models describe this cohort, not today's patients.
- One random split and one seed; no external validation, no hyperparameter search.
- Physicians' estimates are missing for 20% of test patients.
- The C-index measures ranking, not whether a predicted probability is right; for individual counselling, calibration matters more, and it is only moderate here.
- The hazard ratios come from a ridge-penalised Cox model on standardised columns: they are shrunk towards 1, and "per standard deviation" has little meaning for 0/1 indicators.
- The UCI page does not state a licence ("see linked dataset"); the data is downloaded by `data/download.sh` and not redistributed. `results/models.joblib` contains models fitted on it.

## Demo

`demo/app.py` (Gradio): set age, sex, disease group, cancer status, comorbidities, SUPPORT physiology score and coma score, and see the predicted survival curves from the Cox and gradient boosting models with the 30-, 180- and 365-day survival. The APACHE III score is derived from the SUPPORT physiology score (linear fit on training data); other numbers take the training median, income and race the most frequent category.

![Demo](results/demo.png)

## Run it

```bash
pip install -r requirements.txt
bash data/download.sh
python src/survival.py     # about 7 minutes on a 2-core CPU
python src/plots.py
pytest -q tests
python demo/app.py         # http://localhost:7866
```

Colab: `notebooks/support_survival_colab.ipynb`.

## Sources

- Knaus W. A. et al., 1995. The SUPPORT prognostic model: objective estimates of survival for seriously ill hospitalized adults. Annals of Internal Medicine 122(3):191-203.
- The SUPPORT Principal Investigators, 1995. A controlled trial to improve care for seriously ill hospitalized patients. JAMA 274(20):1591-1598.
- Harrell F. E., 2015. Regression Modeling Strategies, 2nd ed. Springer (SUPPORT case study, imputation values).
- Uno H. et al., 2011. On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. Statistics in Medicine.
- Data: https://archive.ics.uci.edu/dataset/880/support2 (original study data: doi:10.3886/ICPSR02957.v2).
- Pölsterl S., 2020. scikit-survival: a library for time-to-event analysis built on top of scikit-learn. JMLR.

## Author

Abdullah Ghani, Data & AI engineering student at ECE Paris, apprentice Data & AI engineer at Danone Research.
