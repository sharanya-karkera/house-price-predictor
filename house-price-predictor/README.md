# House Price Predictor

End-to-end regression pipeline that loads a housing dataset, cleans it, trains three models,
compares them with 5-fold cross-validation, and digs into the winner's feature importances and residuals.

## Dataset

Kaggle's House Prices dataset needs an API key/login. As a no-setup-required fallback, `house_price_predictor.ipynb`
generates a **synthetic-but-realistic housing dataset** (income, age, rooms, occupancy, lat/long → price), with
injected missing values and outliers so the cleaning steps are meaningful. To use the real Kaggle data instead, drop
`train.csv` into this folder and swap the one loading cell — the rest of the pipeline (EDA → models → CV → plots)
is unchanged.

## What's inside

- `house_price_predictor.ipynb` — full notebook: EDA, cleaning, 3 models, train/test split + 5-fold CV, winner analysis
- `model_comparison.csv` — raw metrics table (also rendered in the notebook)
- `model_comparison.png` — bar chart of CV RMSE per model
- `feature_importance.png` — feature importances for the winning model
- `residuals.png` — residuals-vs-predicted and residual distribution for the winning model

## Model comparison

| Model | Holdout RMSE | Holdout R² | 5-Fold CV RMSE (mean) | 5-Fold CV RMSE (std) |
|---|---|---|---|---|
| **Gradient Boosting** 🏆 | 0.509 | 0.874 | **0.521** | 0.026 |
| Random Forest | 0.531 | 0.863 | 0.535 | 0.027 |
| Linear Regression | 0.704 | 0.758 | 0.688 | 0.017 |

*(Lower RMSE is better. Run the notebook end-to-end to regenerate these numbers — they'll vary slightly with the
synthetic data's random seed if you change it.)*

## Why Gradient Boosting won

Gradient Boosting edged out Random Forest and clearly beat Linear Regression on both holdout and cross-validated
RMSE. The target depends on income and location in non-linear, interacting ways (e.g. the value of extra rooms
scales with neighborhood income, not additively) — exactly the kind of structure tree ensembles capture well and
linear models can't without manual feature engineering. The top three features by importance were median income,
latitude, and house age, matching the intuition that earning power and location dominate home pricing.

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter nbformat
jupyter notebook house_price_predictor.ipynb
```

## Tech used

Python · Pandas · Scikit-learn · Regression (Linear Regression, Random Forest, Gradient Boosting)
