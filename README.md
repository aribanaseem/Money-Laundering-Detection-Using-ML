# Money Laundering Detection Using Network-Based Features and Machine Learning

## 1. Project Overview

This project focuses on detecting suspicious money-laundering transactions in banking systems using machine learning and transaction-based behavioral features.

Using IBM's HI-Small synthetic Anti-Money Laundering (AML) dataset, we developed a machine learning pipeline to identify potentially suspicious transactions by analyzing transaction amounts, payment methods, sender and receiver behavior, and account activity patterns.

The objective is to compare different machine learning models, evaluate their ability to detect laundering transactions, and generate a risk-ranked list of potentially suspicious transactions.

## 2. Dataset

This project uses the **HI-Small synthetic transaction dataset** from IBM's Anti-Money Laundering (AML) dataset.

- **Original source:** [IBM AML Dataset](https://github.com/IBM/AML-Data)
- **Dataset file:** `HI-Small_Trans.csv`
- **Dataset Link** https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml?select=HI-Small_Trans.csv
- **Alternative download:** [Kaggle – IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
- **Transactions:** Approximately 5.08 million
- **Licence:** CDLA-Sharing-1.0

The dataset is not included in this repository because of its large file size. Download the CSV from one of the sources above and place it inside the `data/` folder before running the notebook.

**Important:** The dataset is synthetic and does not represent actual customer transactions.

## 3. Methodology and Process

The project follows a structured machine learning workflow.

### Step 1: Data Loading and Exploration

- Loaded the HI-Small transaction dataset using Pandas.
- Examined the dataset structure, column types, missing values, and transaction distributions.
- Investigated the distribution of laundering and non-laundering transactions.
- Identified class imbalance in the target variable `Is Laundering`.

### Step 2: Data Preprocessing

- Converted and prepared transaction timestamps.
- Processed categorical and numerical transaction attributes.
- Examined transaction amounts and other relevant variables.
- Applied appropriate transformations to numerical features.
- Preserved the chronological order of transactions for time-based evaluation.

### Step 3: Feature Engineering

Created additional features to capture transaction behavior and account activity.

The engineered features included:

- Sender and receiver transaction counts.
- Number of distinct receivers and senders.
- Time elapsed since previous sender and receiver transactions.
- Transaction amount compared with the sender's average transaction amount.
- Transaction-level and behavioral indicators.

These features help the models identify unusual patterns beyond transaction amount alone.

### Step 4: Data Splitting and Feature Selection

- Used chronological data splitting to separate training, validation, and testing data.
- Performed feature selection using training data to reduce information leakage.
- Used validation data for model comparison and selection.
- Reserved the test dataset for final performance evaluation.

A separate random-split experiment was also conducted for comparison. Chronological evaluation was retained as the primary evaluation approach because it better represents the task of detecting future suspicious transactions.

### Step 5: Handling Class Imbalance

Since laundering transactions represent a small proportion of the dataset, different imbalance-handling strategies were evaluated:

1. No handling.
2. Class weighting.
3. Undersampling combined with bootstrap sampling.

Class weighting was selected based on validation Precision-Recall AUC (PR-AUC).

### Step 6: Model Development

Three machine learning algorithms were implemented and compared:

- **Logistic Regression:** Used as a linear classification model.
- **Random Forest:** Used to capture nonlinear relationships and interactions between features.
- **Gradient Boosting:** Used to identify complex patterns through sequential tree-based learning.

The models were evaluated using validation data, and hyperparameter tuning was performed to improve their performance.

Gradient Boosting was selected as the final model based on its validation performance.

### Step 7: Model Evaluation

The following evaluation metrics were used:

- **PR-AUC:** Measures precision-recall performance, particularly useful for imbalanced datasets.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.
- **Precision at Top 1%:** Measures the proportion of labelled laundering transactions among the highest-risk 1% of transactions.
- **Recall at Top 1%:** Measures the proportion of all labelled laundering transactions captured within the highest-risk 1%.
- **Lift at Top 1%:** Measures how much better the selected transactions perform compared with random selection.

An amount-only baseline was also evaluated to determine whether behavioral and engineered features provide value beyond transaction amount.

### Step 8: Risk-Based Alert Generation

The selected Gradient Boosting model generated risk scores for test transactions.

Transactions were ranked according to their predicted risk scores, and the highest-risk 1% were selected as potential alerts.

The alert output includes:

- Transaction timestamp
- Sender account
- Receiver account
- Payment format
- Transaction amount
- Predicted risk score
- Actual synthetic dataset label (for evaluation)

The predicted risk score represents the model's assessment of transaction risk and does not establish that a transaction is genuinely associated with money laundering.

## 4. Results and Performance

### Model Comparison

The following results were obtained after model development and hyperparameter tuning.

| Model | Validation PR-AUC |
|---|---:|
| Logistic Regression | 0.0359 |
| Random Forest | 0.3970 |
| Gradient Boosting | **0.4281** |

Gradient Boosting achieved the highest validation PR-AUC and was selected as the final model.

### Final Test Results

The selected Gradient Boosting model was evaluated against an amount-only baseline on the chronological test dataset.

| Evaluation Metric | Gradient Boosting | Amount-Only Baseline |
|---|---:|---:|
| PR-AUC | **0.4709** | 0.0031 |
| ROC-AUC | **0.9791** | 0.7169 |
| Precision at Top 1% | **12.71%** | 0.28% |
| Recall at Top 1% | **71.84%** | 1.56% |
| Lift at Top 1% | **71.85x** | 1.56x |

The results demonstrate that the feature-based Gradient Boosting model substantially outperformed the amount-only baseline.

### Feature Importance

Permutation importance was used to identify features that contributed to the model's predictive performance.

The most influential features included:

1. Payment Format – ACH
2. Sender Hours Since Last Transaction
3. Amount Compared with Sender Average
4. Sender Distinct Receivers
5. Receiver Hours Since Last Transaction
6. Amount Received
7. Amount Paid
8. Receiver Transaction Count
9. Receiver Distinct Senders
10. Payment Currency – Saudi Riyal

These results suggest that transaction behavior and account activity patterns provide useful predictive information.

Feature importance indicates predictive contribution, not causation. The importance of individual features may also be influenced by correlations and patterns within the synthetic dataset.

## 5. Key Findings

- Behavioral and transaction-level features significantly improved detection performance compared with using transaction amount alone.
- Gradient Boosting achieved the best validation PR-AUC of **0.4281**.
- The final model achieved a test PR-AUC of **0.4709** and ROC-AUC of **0.9791**.
- By reviewing only the highest-risk 1% of test transactions, the model captured **71.84% of labelled laundering cases**, with a precision of **12.71%**.
- Sender and receiver activity, transaction timing, payment format, and transaction amounts were important predictive features.

## 6. Limitations

- The dataset is synthetic and may not fully represent real-world banking transactions.
- Model performance on synthetic data does not guarantee similar performance on actual financial transactions.
- Predicted risk scores are indicators for prioritizing further investigation, not proof of financial crime.
- The model should be validated on real-world data and reviewed for operational suitability before deployment.

## 7. Repository Contents

```text
Money-Laundering-Detection-Using-ML/
│
├── README.md
├── DTT_Project_Edited.ipynb
├── requirements.txt
│
├── data/
│   └── README.md
│
└── outputs/
    ├── test_metrics.csv
    ├── test_results.png
    ├── final_feature_importance.png
    └── alerts.csv
```

## 8. How to Run the Project

1. Clone or download this repository.
2. Download `HI-Small_Trans.csv` from the dataset source.
3. Place the dataset inside the `data/` folder.
4. Install the required Python libraries:

```bash
pip install -r requirements.txt
```

5. Open `DTT_Project_Edited.ipynb` in Jupyter Notebook.
6. Run the notebook cells sequentially.

## 9. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## 10. Project Objective

The project demonstrates how machine learning and behavioral transaction features can support risk-based identification of potentially suspicious financial transactions. It provides an experimental framework for prioritizing transactions for further review in anti-money-laundering systems.
