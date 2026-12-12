# Home Credit Default Risk Classification

A Data Science project that predicts payment difficulties (`TARGET = 1`) using Home Credit application data.

## Repository Contents

| Path | Description |
|------|-------------|
| `notebooks/Final_Project.ipynb` | Data analysis, preprocessing, feature engineering, model comparison, and evaluation |
| `src/notebook_dashboard.py` | Dashboard for viewing saved notebook content |
| `reports/Home_Credit_Default_Risk_Report.pdf` | Consolidated project report |
| `requirements.txt` | Project dependencies |

## Dataset Setup

1. Download the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset from Kaggle.
2. Extract the CSV files required by the notebook into the repository's `data/` folder.
3. Install the project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Open `notebooks/Final_Project.ipynb` in Jupyter and run its cells.

> **Note:** The dataset files are not stored in this repository. The cleaned training, validation, and held-out test CSVs are separate submission files.

## Dashboard

The Streamlit dashboard accepts an executed Jupyter notebook (`.ipynb`) and displays its saved text, tables, and charts. It does not execute uploaded notebook code.

From the repository root, run:

```bash
python -m streamlit run src/notebook_dashboard.py
```

When the dashboard opens in your browser, upload the executed `notebooks/Final_Project.ipynb` file.

## Model Results

The labeled dataset was split into stratified training, validation, and held-out test sets. Five-fold stratified cross-validation was performed using the training split. The held-out test set was reserved for final evaluation after model and threshold selection.

| Model | Mean CV ROC-AUC | CV Standard Deviation | Held-out Test ROC-AUC |
|-------|:---------------:|:---------------------:|:---------------------:|
| Weak L2 Logistic Regression (C=10) | 0.7400 | 0.0073 | 0.7456 |
| L2 Logistic Regression (C=0.1) | 0.7398 | 0.0071 | 0.7453 |
| **L2 Logistic Regression (C=1.0)** (selected) | **0.7400** | **0.0075** | **0.7450** |
| L1 Logistic Regression (C=0.1) | 0.7400 | 0.0073 | 0.7455 |
| L1 Logistic Regression (C=1.0) | 0.7399 | 0.0078 | 0.7455 |
| Random Forest (100 trees) | 0.7394 | 0.0067 | 0.7440 |
| Decision Tree (depth 6) | 0.7100 | 0.0064 | 0.7154 |

### Selected Model

The selected model was **L2 Logistic Regression (C=1.0)**. Its classification threshold of **0.7857** was selected using validation data by maximizing validation F1.

Held-out test performance at that threshold:

| ROC-AUC | Precision | Recall | F1 |
|:-------:|:---------:|:------:|:--:|
| 0.7450 | 0.2148 | 0.4592 | 0.2927 |

## Limitations

- Exploratory analysis and feature decisions included full-dataset checks before splitting; this limitation is documented in the report.
- Default cases are a minority class, so accuracy alone does not adequately describe model performance.
- Formal probability calibration was not independently assessed. Log-loss and Brier score were used to measure probabilistic prediction quality.
- Model associations and coefficients should not be interpreted as causal effects.

## Contributors

- Raja Sharjeel Ashraf
- Fatima Nadeem

Approximate contribution split: Raja Sharjeel Ashraf 52%, Fatima Nadeem 48%. Responsibilities varied by project stage.
