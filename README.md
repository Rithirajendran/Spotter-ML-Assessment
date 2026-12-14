# Spotter Freight Rate Prediction — ML Engineering Assessment

End-to-end, reproducible machine learning pipeline to predict spot freight `posted_rate` ($) across 12,000 future loads (`data/validation.csv`) and 31 fixed-lane December 2025 inputs (`data/december-chart-inputs.csv`), developed from 48,000 historical loads (`data/train-test.csv`).

## Key Findings & Engineering Highlights

1. **`quote_signal` Leakage Trap**: Monthly correlation analysis shows `quote_signal` tracks `posted_rate / distance` (`r = +0.98..+0.997`) in Jan–Mar, Jun, and Sep, flips sign (`r = -0.99`) in Apr–May, Jul, and Oct, and collapses to pure uncorrelated noise in Aug (`r = -0.02`) and in Nov–Dec validation (`corr(quote_signal, distance) = +0.017 / +0.006`). Dropping `quote_signal` prevents out-of-time generalization failure.
2. **Data-Quality Repairs**:
   - **Negative Weights**: 292 training rows and 145 validation rows contain sign-flipped weights (`[-47,500, -5,000]`). Repaired via `abs(weight)` with a binary anomaly flag; missing weights are imputed using the training-set median.
   - **Target Corruptions**: 674 training rows (1.40%) exhibit extreme rate-per-mile outliers (`<$1.25` or `>$4.30/mi`). Excluded strictly during model training while evaluating on unmodified chronological validation folds.
   - **Unseen Validation Cities & Circuity Cap**: 8 cities appear only in validation (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`). Continuous coordinates, Haversine distance, bearing, and expanding-window strictly past-only Bayesian-smoothed target priors (`m=40`, `min_history_rows=300`) generalize smoothly, with circuity clipped to `[1.0, 3.0]`.
   - **Leakage-Free `market_index` Imputation**: A Fourier Ridge predictor (annual + weekly harmonics) fit strictly on training data imputes missing `market_index` values—including all 31 December chart inputs (`R² = 0.803`, `MAE = 0.0266` on Nov–Dec dates).
3. **Model Selection**: Across 3 expanding-window chronological folds (May–Jun, Jul–Aug, Sep–Oct), **`HistGradientBoosting (L2, RPM)`** trained on `posted_rate / distance` achieved the best 3-fold mean **MAE = $111.74**, **RMSE = $630.20**, and **R² = 0.82835** (clean-band **MAE = $58.40**, **RMSE = $97.79**).

## Technology Stack

- Python 3.11+
- `pandas`, `numpy`
- `scikit-learn` (`HistGradientBoostingRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor`, `Ridge`)
- `matplotlib`, `joblib`, `pytest`

## Folder Structure

```text
Spotter_ML_Assessment/
├── data/
│   ├── train-test.csv
│   ├── validation.csv
│   ├── validation-predictions-template.csv
│   └── december-chart-inputs.csv
├── models/
│   ├── freight_model.joblib
│   ├── model_comparison.csv
│   ├── cv_fold_metrics.csv
│   └── validation_metrics.json
├── notebooks/
│   └── exploratory_analysis.ipynb
├── outputs/
│   ├── validation_predictions.csv
│   ├── december-chart-inputs.csv
│   └── candidate_december.png
├── reports/
│   ├── assessment_report.pdf
│   ├── eda_summary.json
│   └── figures/
├── scorer_results/
│   └── candidate_december.png
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── model_wrappers.py
│   ├── run_eda.py
│   ├── train.py
│   ├── predict.py
│   └── generate_report.py
├── tests/
│   └── test_pipeline.py
├── score.py
├── validation_predictions.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Reproducing the Pipeline

1. **Run Exploratory Data Analysis & Generate Plots**:
   ```bash
   python -m src.run_eda
   ```
2. **Evaluate Chronological Models & Train Final Model**:
   ```bash
   python -m src.train
   ```
3. **Generate Validation & December Predictions**:
   ```bash
   python -m src.predict
   ```
4. **Run Official Scorer Validation**:
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
   ```
5. **Generate Assessment Report PDF**:
   ```bash
   python -m src.generate_report
   ```
6. **Run Automated Tests**:
   ```bash
   pytest -v
   ```
