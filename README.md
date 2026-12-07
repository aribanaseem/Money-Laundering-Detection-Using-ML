# Detecting Suspicious Money-Laundering Transactions in Banking Using Network-Based Features and Machine Learning

## Project overview

This project develops a machine-learning workflow to rank potentially suspicious banking transactions for investigation. It uses transaction-level, payment, temporal and account-history features from IBM's **HI-Small synthetic anti-money-laundering (AML) dataset**.

The objective is to prioritize a limited number of transactions for review. The model's output is a risk ranking, not a legal conclusion or proof of money laundering.

## Dataset

- **Dataset:** IBM Transactions for Anti-Money Laundering (AML), `HI-Small`
- **File required:** `HI-Small_Trans.csv`
- **Kaggle distribution:** [IBM Transactions for Anti Money Laundering (AML)]([https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml?select=HI-Small_Trans.csv))
- **Original IBM download:** [IBM Box – AML Anti Money Laundering Data](https://ibm.box.com/v/AML-Anti-Money-Laundering-Data)

The data is synthetically generated using a multi-agent virtual-world model. It is not anonymised real customer or bank transaction data. See the IBM repository for dataset background and documentation.

**The CSV is not committed to this repository** because it is approximately 476 MB and exceeds GitHub's 100 MB per-file limit for ordinary Git. Follow `data/README.md` to obtain it from the original source and place it locally.

## Repository structure

```text
AML-Project/
├── README.md
├── Detecting_Money_Laundering_Transactions.ipynb
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
└── outputs/
    └── README.md
```

The notebook generates the result files in `outputs/` when it is run.

## Methodology and process

### 1. Data loading and validation

The notebook loads the transaction CSV while preserving account identifiers as strings. It renames the duplicate account columns to `From Account` and `To Account`.

Data-quality checks cover invalid timestamps, missing account identifiers, non-positive or missing transaction amounts, invalid target labels and exact duplicate rows. In the recorded run:

- Rows before cleaning: **5,078,345**
- Exact duplicates quarantined: **9**
- Rows retained after cleaning: **5,078,336**

The cleaning audit confirms that each input row is either retained or quarantined.

### 2. Exploratory data analysis

The notebook examines class imbalance, transaction amounts, payment formats and transaction patterns. The target is highly imbalanced: laundering transactions represent a very small share of the full dataset.

### 3. Feature engineering

Candidate features include:

- Transaction time and day-of-week indicators
- Same-bank and same-currency indicators
- Log-transformed transaction amount
- Sender and receiver transaction counts
- Distinct counterparties
- Amount relative to the sender's earlier average in the same payment currency
- Hours since the sender's and receiver's previous transactions
- One-hot encoded payment formats and currencies

Account identities combine bank and account identifiers to avoid treating repeated account numbers at different banks as the same account.

**Temporal limitation:** timestamps are recorded to the minute. Transactions sharing the same timestamp are kept together in the train/validation/test split, but account-history features are computed in sorted row order. The minute-level data cannot establish the exact order of transactions sharing a timestamp.

### 4. Chronological data split

The cleaned transactions are sorted by timestamp and divided chronologically:

| Partition | Transactions | Share |
|---|---:|---:|
| Training | 3,047,214 | 60.00% |
| Validation | 1,015,564 | 20.00% |
| Test | 1,015,558 | 20.00% |
| **Total** | **5,078,336** | **100%** |

The validation period is used for strategy/model selection and hyperparameter tuning. The later test period is reserved for final evaluation.

### 5. Feature selection

The notebook starts with 52 candidate features. Feature selection is performed using training-period data and combines:

- Random Forest feature importance
- L1-penalised Logistic Regression (Lasso-style feature selection)
- A correlation check for near-duplicate numeric features (absolute correlation above 0.9)

The recorded run retains **27 features**. The final selected feature list is saved to `outputs/selected_features.csv`, and the decision table is saved to `outputs/feature_selection_decisions.csv`.

### 6. Class-imbalance strategies

Three approaches are compared:

1. No imbalance handling
2. Class weighting
3. Training-only undersampling with minority-class bootstrapping

The validation and test datasets retain their original class distributions. In the recorded run, **class weighting** achieved the highest validation PR-AUC (**0.4108**) and was selected.

### 7. Model development

The notebook compares:

- Logistic Regression
- Random Forest
- Histogram-based Gradient Boosting

A simple baseline ranks transactions by amount only.

Recorded validation results before tuning:

| Model | PR-AUC | ROC-AUC | Precision at top 1% | Recall at top 1% |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.0349 | 0.9559 | 3.44% | 32.28% |
| Random Forest | 0.3859 | 0.9786 | 6.98% | 65.59% |
| Gradient Boosting | 0.4108 | 0.9797 | 7.79% | 73.17% |
| Amount-only baseline | 0.0017 | 0.6834 | 0.16% | 1.48% |

### 8. Hyperparameter tuning

Small parameter grids are evaluated using validation PR-AUC. In the recorded run, the best configurations were:

- Logistic Regression: `C = 0.1`
- Random Forest: `n_estimators = 200`, `max_depth = 15`
- Gradient Boosting: `max_iter = 300`, `learning_rate = 0.1`, `max_depth = 6`

Gradient Boosting achieved the highest tuned validation PR-AUC (**0.4250**) and was selected as the final model.

### 9. Final test results

The selected model is evaluated on the unseen, later chronological test period.

| Metric | Gradient Boosting | Amount-only baseline |
|---|---:|---:|
| PR-AUC | **0.4730** | 0.0031 |
| ROC-AUC | **0.9790** | 0.7169 |
| Precision at top 1% | **12.66%** | 0.28% |
| Recall at top 1% | **71.56%** | 1.56% |
| Lift at top 1% | **71.57×** | 1.56× |

The test period contains **1,015,558 transactions**, including **1,797 labelled laundering transactions**. The model ranks the highest-risk 1% (10,155 transactions) for review. Within this set, 1,286 transactions carry the laundering label in the synthetic dataset.

These figures are the outputs saved in the supplied notebook. They should be regenerated and updated if the code, data version or model settings are changed.

### 10. Feature importance and split diagnostic

Permutation importance is calculated on a validation sample using the decrease in PR-AUC after shuffling a feature. The notebook highlights payment format, transaction timing, account-counterparty behaviour and transaction amounts as useful predictive signals.

A random-split comparison is included only as a diagnostic. It is not treated as the main estimate of future performance; the chronological test result is the primary result.

## Key findings

- Gradient Boosting outperformed the Logistic Regression and Random Forest models on validation PR-AUC.
- Class weighting was the best imbalance strategy by validation PR-AUC in the recorded run.
- The final model substantially outperformed the amount-only baseline.
- Ranking the highest-risk 1% of future-period transactions captured 71.56% of the labelled laundering cases in the test set, with 12.66% precision.
- Transaction behaviour and payment characteristics provided useful signals beyond transaction amount alone.

## Limitations

- The dataset is synthetic and does not represent real bank customers or real operational AML conditions.
- A flagged transaction is an alert for further review, not confirmation of criminal activity.
- The class distribution and behaviour patterns may differ in real banking systems.
- Minute-level timestamps limit the ability to establish the exact order of transactions with identical timestamps.
- Performance on a single chronological test period does not establish generalisation to every bank, geography or future time period.
- Model scores and feature importance describe predictive behaviour, not causation.

## How to run the project

1. Clone or download this repository.
2. Install Python and the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `HI-Small_Trans.csv` from one of the dataset sources listed in `data/README.md`.
4. Place the CSV at:
   ```text
   data/HI-Small_Trans.csv
   ```
5. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
6. Open `Detecting_Money_Laundering_Transactions.ipynb` and run the cells from top to bottom.

The notebook creates `outputs/` automatically and saves the evaluation tables, charts, feature-selection decisions, tuning log and ranked alerts there.

**Resource note:** The dataset is large. Feature engineering, model fitting and hyperparameter tuning can take a substantial amount of time and memory. Avoid running multiple copies of the notebook simultaneously.

## Output files

| File | Description |
|---|---|
| `test_metrics.csv` | Final test metrics for the selected model and amount-only baseline |
| `test_results.png` | Test confusion matrix and precision-recall curves |
| `final_feature_importance.png` | Validation permutation-importance chart |
| `alerts.csv` | Highest-risk 1% of test-period transactions |
| `tuning_log.csv` | Validation PR-AUC for tested parameter combinations |
| `tuning_before_after.png` | Validation PR-AUC before and after tuning |
| `imbalance_strategies.png` | Validation comparison of imbalance strategies |
| `feature_selection_decisions.csv` | Feature-selection decisions and reasons |
| `feature_selection_importance.png` | Random Forest feature-importance chart |
| `selected_features.csv` | Final selected feature names |
| `leakage_comparison.csv` | Chronological versus random-split diagnostic metrics |
| `leakage_effect.png` | Plot of the split diagnostic |
| `quarantine.csv` | Rows excluded by data-quality checks and their reasons |
