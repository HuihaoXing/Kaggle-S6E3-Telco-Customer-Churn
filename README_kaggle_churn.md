# Kaggle Playground S6E3 — Telco Customer Churn

**Leaderboard: 123 / 4,143 · Top 3%**

Binary classification task predicting customer churn on a synthetic Telco dataset derived from the IBM Watson Telco Churn dataset.

## Approach

### Feature Engineering
- **Frequency encoding** on all numeric features
- **Arithmetic charge features**: `charges_deviation` (TotalCharges − tenure × MonthlyCharges), `monthly_to_total_ratio`, `avg_monthly_charges` — customers whose actual spend diverges from expected tenure trajectory are higher churn risk
- **N-gram category interactions**: bigram and trigram combinations across top categorical features (Contract, InternetService, PaymentMethod, etc.) to capture compound service bundle effects
- **Percentile rank and z-score normalization** computed against the original IBM dataset distribution

### Modeling
Three gradient boosting models trained independently with 10-fold stratified CV:

| Model | Key Params |
|-------|-----------|
| XGBoost | lr=0.0063, max_depth=5, early_stopping=500 |
| CatBoost | lr=0.05, auto_class_weights=Balanced |
| LightGBM | lr=0.005, num_leaves=127 |

### Target Encoding (Leakage Prevention)
Inner 5-fold CV used within each outer training fold to compute target encoding for categorical and N-gram features. Validation and test sets encoded using full outer-fold statistics. This prevents the common leakage mistake of encoding on the full training set before splitting.

### Ensemble
Three methods compared on OOF predictions; best selected automatically:
1. Simple average
2. **Rank averaging** — consistently strongest; normalizes score distributions across models before blending
3. Scipy-optimized weights (COBYLA) on raw OOF predictions

## Results

| Method | OOF AUC |
|--------|---------|
| Simple avg | ~0.899 |
| Rank avg | best |
| Optimized weights | competitive |

**Public LB: top 3% (123/4143)**

## Requirements

```
xgboost
catboost
lightgbm
scikit-learn
scipy
pandas
numpy
```

GPU recommended (CUDA for XGBoost/LightGBM, GPU task_type for CatBoost). To run on CPU, change `device: 'cuda'` → `'cpu'` and `task_type: 'GPU'` → `'CPU'` in the config section.

## Data

Download from [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s6e3) and place in `/kaggle/input/competitions/playground-series-s6e3/`. Original IBM dataset available at `/kaggle/input/datasets/blastchar/telco-customer-churn/`.
