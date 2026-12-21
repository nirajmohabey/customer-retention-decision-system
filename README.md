# Customer Retention Decision System

## 1. Executive summary

Compare logistic regression and random forest on customer churn data, then choose whom to contact using the cost of an offer and the value of retaining a customer.

## 2. Problem

Telecom subscription businesses lose margin when customers leave. The operational question is not “what is AUC?” but **which customers to touch, with which program, under a budget**. This project frames the task as **retention resource allocation**: convert model scores into **no action**, **marketing campaign**, or **retention program** recommendations, with **cost and upside modeled explicitly** (illustrative numbers in config).

## 3. System overview

```
Raw CSV → stratified split → preprocess (fit on train only)
       → SMOTE (train only) → train LR & RF → pick primary model (val AP)
       → tune tier thresholds (val, business net benefit)
       → score test → predictions.csv / decisions.csv / metrics.json
```

Entry point: `python run.py`  
Validation: `python scripts/validate_pipeline.py`

## 4. Data (leakage-free)

- The checked-in IBM Telco sample is the reviewed baseline. A missing file can be restored from the pinned Git commit in `configs/default.yaml`. The loader accepts the committed CSV and its Windows checkout by SHA-256. For a planned dataset update, independently review its contents and schema, then change the immutable URL and matching digests in `pipeline/load_data.py` together.
- The loader accepts up to 2 MiB, 10,000 rows, the original 21 columns and 128 characters per field. Customer IDs must contain four digits, a hyphen and five uppercase letters. Both churn labels must be present. The projected feature budget is 32 MiB including oversampling. The command-line run allows 5 CPU minutes, 10 elapsed minutes and 6 GiB of process memory. Unix additionally caps each output file at 32 MiB.
- Both report CSVs prefix text that starts with spreadsheet operators, whitespace or control characters with an apostrophe. Numeric model outputs remain numeric.
- **Hard guard**: If columns matching configured leakage substrings appear, the run **aborts** (extended dumps must be cleaned before use).
- **Target**: `Churn` → `y ∈ {0,1}`. **Excluded from features**: `customerID`, `Churn`.

## 5. Modeling

- **Baselines / candidates**: `LogisticRegression` (interpretable linear boundary), `RandomForestClassifier` (nonlinear interactions).
- **Selection**: Whichever achieves higher **average precision** on **validation** (preferred under imbalance vs raw accuracy).
- **Outputs**: `predict_proba` for the positive (churn) class; fixed `random_state` for reproducibility.
- **Imbalance**: **SMOTE** on **training matrix only**, after preprocessing—never on validation or test.

## 6. Evaluation

Reported on **held-out test** (thresholds frozen from validation):

- ROC-AUC, average precision (ranking quality).
- At **Fβ-optimal threshold** (β from config, tuned on validation; **not** fixed at 0.5): precision, recall, F1, accuracy, confusion matrix.
- At **t₂** (high-risk tier boundary): same metrics for “alert / high-touch” slice.
- **Calibration**: 10-bin reliability table (`mean_predicted_prob` vs `fraction_positives`) in `metrics.json`.

Figures are not claimed to be “publication plots”; numbers are in JSON for auditability.

## 7. Decision logic

Risk score `p = P(churn | x)`:

| Condition | Tier | Action |
|-----------|------|--------|
| `p < t₁` | low | `no_action` |
| `t₁ ≤ p < t₂` | medium | `marketing_campaign` |
| `p ≥ t₂` | high | `retention_program` |

`t₁`, `t₂` are chosen by **grid search on validation** to maximize **net benefit per customer** under the same P&L rules as `business_portfolio_summary_test` in `metrics.json` (intervention costs vs modeled incremental value on **observed churners** only—see limitations).

## 8. Business impact

Configurable in `configs/default.yaml` under `business:`:

- `churn_loss_value` — margin at risk if the customer churns (illustrative).
- `cost_marketing_campaign`, `cost_retention_program` — per-customer touch costs.
- `delta_retain_prob_medium`, `delta_retain_prob_high` — **assumed** incremental retain probability vs no action for customers who would churn.

`metrics.json` includes **action counts**, **total intervention cost**, **estimated incremental retained value** (under those assumptions), **net benefit**, and **ROI** on the test cohort. These are **scenario outputs**, not proof of causal lift without experiments.

## 9. Results (honest)

Current run (seed **42**, subject to data version) yields approximately:

- Test **ROC-AUC ~0.84**, **AP ~0.63** (see `outputs/metrics.json`).
- **F1 ~0.61** at validation-tuned threshold **0.62** (not 0.5).
- **Primary model** may be logistic regression or random forest depending on validation AP—**no fixed winner is hard-coded**.

Performance is **strong for a tabular benchmark** but **not** “elite accuracy”; the portfolio value here is **correctness + decision layer + economics**, not leaderboard chasing.

## 10. Limitations

- **Causal retention deltas** are **assumed**, not estimated from randomized campaigns.
- **Single static model**; no online learning, drift monitors, or experiment tracking in-repo.
- **IBM sample** is a teaching distribution; production systems need **your** features, labels, and compliance review.
- **SMOTE** synthesizes training rows; it improves some classifiers but **does not** replace real minority data or business priors.

---

### Repository layout

```
configs/default.yaml      # paths, seeds, costs, model hyperparameters
data/raw/                 # Telco-Customer-Churn.csv (fetched if absent)
data/processed/           # reserved for future artifacts
pipeline/                 # load, split, preprocess
models/                   # training wrappers
evaluation/               # metrics, threshold / tier search
decision_engine/          # tiering + P&L summary
scripts/validate_pipeline.py
run.py
outputs/                  # predictions.csv, decisions.csv, metrics.json
requirements.txt
```

### Commands

```bash
pip install -r requirements.txt
python run.py
python scripts/validate_pipeline.py
```
