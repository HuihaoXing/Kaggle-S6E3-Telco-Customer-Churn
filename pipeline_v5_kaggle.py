# -*- coding: utf-8 -*-
"""
Kaggle S6E3 - Pipeline v4
Added: LightGBM as 3rd model + Rank Averaging ensemble
"""

import json
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize, Bounds
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

# --- Config ---
DATA_DIR = Path("/kaggle/input/playground-series-s6e3")
OUTPUT_DIR = Path("/kaggle/working")
OOF_DIR = Path("/kaggle/working/oof_preds")
TEST_DIR = Path("/kaggle/working/test_preds")
for d in [OUTPUT_DIR, OOF_DIR, TEST_DIR]:
    d.mkdir(exist_ok=True)

RANDOM_SEED = 42
N_FOLDS = 10
INNER_FOLDS = 5
TARGET = "Churn"
ID_COL = "id"

CATS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaperlessBilling', 'PaymentMethod'
]
NUMS = ['tenure', 'MonthlyCharges', 'TotalCharges']

TOP_CATS_FOR_NGRAM = [
    'Contract', 'InternetService', 'PaymentMethod',
    'OnlineSecurity', 'TechSupport', 'PaperlessBilling'
]

XGB_PARAMS = {
    'n_estimators': 50000,
    'learning_rate': 0.0063,
    'max_depth': 5,
    'subsample': 0.81,
    'colsample_bytree': 0.32,
    'min_child_weight': 6,
    'reg_alpha': 3.5017,
    'reg_lambda': 1.2925,
    'gamma': 0.790,
    'random_state': RANDOM_SEED,
    'early_stopping_rounds': 500,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'enable_categorical': True,
    'device': 'cuda',
    'verbosity': 0,
}

CB_PARAMS = {
    'iterations': 50000,
    'learning_rate': 0.05,
    'eval_metric': 'AUC',
    'max_depth': 5,
    'auto_class_weights': 'Balanced',
    'random_state': RANDOM_SEED,
    'early_stopping_rounds': 100,
    'verbose': False,
    'task_type': 'GPU',
}

LGBM_PARAMS = {
    'n_estimators': 10000,
    'learning_rate': 0.005,
    'num_leaves': 127,
    'max_depth': -1,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'random_state': RANDOM_SEED,
    'n_jobs': -1,
    'verbose': -1,
    'device': 'gpu',
}

# --- Data Loading ---

def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    orig = pd.read_csv("/kaggle/input/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    train[TARGET] = train[TARGET].map({'No': 0, 'Yes': 1}).astype(int)
    orig[TARGET] = orig[TARGET].map({'No': 0, 'Yes': 1}).astype(int)

    orig['TotalCharges'] = pd.to_numeric(orig['TotalCharges'], errors='coerce')
    orig['TotalCharges'].fillna(orig['TotalCharges'].median(), inplace=True)

    if 'customerID' in orig.columns:
        orig.drop(columns=['customerID'], inplace=True)

    train_ids = train[ID_COL].copy()
    test_ids = test[ID_COL].copy()

    print(f"Train: {train.shape} | Test: {test.shape} | Original: {orig.shape}")
    print(f"Churn rate - Train: {train[TARGET].mean():.3f} | Orig: {orig[TARGET].mean():.3f}")
    return train, test, orig, train_ids, test_ids

# --- Feature Engineering ---

def pctrank_against(values, reference):
    ref_sorted = np.sort(reference)
    return (np.searchsorted(ref_sorted, values) / len(ref_sorted)).astype('float32')

def zscore_against(values, reference):
    mu, sigma = np.mean(reference), np.std(reference)
    if sigma == 0:
        return np.zeros(len(values), dtype='float32')
    return ((values - mu) / sigma).astype('float32')

def engineer_features(train, test, orig):
    NEW_NUMS = []
    NUM_AS_CAT = []

    print("\n[FE] Starting feature engineering...")

    # 1. Frequency Encoding
    for col in NUMS:
        freq = pd.concat([train[col], orig[col], test[col]]).value_counts(normalize=True)
        for df in [train, test, orig]:
            df[f'FREQ_{col}'] = df[col].map(freq).fillna(0).astype('float32')
        NEW_NUMS.append(f'FREQ_{col}')
    print(f"  [1/7] Frequency encoding: {len(NUMS)} features")

    # 2. Arithmetic Interactions
    for df in [train, test, orig]:
        df['charges_deviation'] = (df['TotalCharges'] - df['tenure'] * df['MonthlyCharges']).astype('float32')
        df['monthly_to_total_ratio'] = (df['MonthlyCharges'] / (df['TotalCharges'] + 1)).astype('float32')
        df['avg_monthly_charges'] = (df['TotalCharges'] / (df['tenure'] + 1)).astype('float32')
    NEW_NUMS += ['charges_deviation', 'monthly_to_total_ratio', 'avg_monthly_charges']
    print(f"  [2/7] Arithmetic interactions: 3 features")

    # 3. Service Counts
    SERVICE_COLS = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    for df in [train, test, orig]:
        df['service_count'] = (df[SERVICE_COLS] == 'Yes').sum(axis=1).astype('float32')
        df['has_internet'] = (df['InternetService'] != 'No').astype('float32')
        df['has_phone'] = (df['PhoneService'] == 'Yes').astype('float32')
    NEW_NUMS += ['service_count', 'has_internet', 'has_phone']
    print(f"  [3/7] Service counts: 3 features")

    # 4. ORIG_proba Mapping
    for col in CATS + NUMS:
        tmp = orig.groupby(col)[TARGET].mean()
        _name = f"ORIG_proba_{col}"
        train[_name] = train[col].map(tmp).fillna(0.5).astype('float32')
        test[_name] = test[col].map(tmp).fillna(0.5).astype('float32')
        NEW_NUMS.append(_name)
    print(f"  [4/7] ORIG_proba features: {len(CATS + NUMS)} features")

    # 5. Distribution Features
    orig_churner_tc = orig.loc[orig[TARGET] == 1, 'TotalCharges'].values
    orig_nonchurner_tc = orig.loc[orig[TARGET] == 0, 'TotalCharges'].values
    orig_tc = orig['TotalCharges'].values
    orig_is_mc_mean = orig.groupby('InternetService')['MonthlyCharges'].mean()

    for df in [train, test]:
        tc = df['TotalCharges'].values
        df['pctrank_nonchurner_TC'] = pctrank_against(tc, orig_nonchurner_tc)
        df['pctrank_churner_TC'] = pctrank_against(tc, orig_churner_tc)
        df['pctrank_orig_TC'] = pctrank_against(tc, orig_tc)
        df['zscore_churn_gap_TC'] = (np.abs(zscore_against(tc, orig_churner_tc)) -
                                      np.abs(zscore_against(tc, orig_nonchurner_tc))).astype('float32')
        df['zscore_nonchurner_TC'] = zscore_against(tc, orig_nonchurner_tc)
        df['pctrank_churn_gap_TC'] = (pctrank_against(tc, orig_churner_tc) -
                                       pctrank_against(tc, orig_nonchurner_tc)).astype('float32')
        df['resid_IS_MC'] = (df['MonthlyCharges'] - df['InternetService'].map(orig_is_mc_mean).fillna(0)).astype('float32')

        vals = np.zeros(len(df), dtype='float32')
        for cat_val in orig['InternetService'].unique():
            mask = df['InternetService'] == cat_val
            ref = orig.loc[orig['InternetService'] == cat_val, 'TotalCharges'].values
            if len(ref) > 0 and mask.sum() > 0:
                vals[mask] = pctrank_against(df.loc[mask, 'TotalCharges'].values, ref)
        df['cond_pctrank_IS_TC'] = vals

        vals = np.zeros(len(df), dtype='float32')
        for cat_val in orig['Contract'].unique():
            mask = df['Contract'] == cat_val
            ref = orig.loc[orig['Contract'] == cat_val, 'TotalCharges'].values
            if len(ref) > 0 and mask.sum() > 0:
                vals[mask] = pctrank_against(df.loc[mask, 'TotalCharges'].values, ref)
        df['cond_pctrank_C_TC'] = vals

    DIST_FEATURES = [
        'pctrank_nonchurner_TC', 'zscore_churn_gap_TC', 'pctrank_churn_gap_TC',
        'resid_IS_MC', 'cond_pctrank_IS_TC', 'zscore_nonchurner_TC',
        'pctrank_orig_TC', 'pctrank_churner_TC', 'cond_pctrank_C_TC'
    ]
    NEW_NUMS += DIST_FEATURES
    print(f"  [5/7] Distribution features: {len(DIST_FEATURES)} features")

    # 6. Quantile Distance Features
    for q_label, q_val in [('q25', 0.25), ('q50', 0.50), ('q75', 0.75)]:
        ch_q = np.quantile(orig_churner_tc, q_val)
        nc_q = np.quantile(orig_nonchurner_tc, q_val)
        for df in [train, test]:
            df[f'dist_To_ch_{q_label}'] = np.abs(df['TotalCharges'] - ch_q).astype('float32')
            df[f'dist_To_nc_{q_label}'] = np.abs(df['TotalCharges'] - nc_q).astype('float32')
            df[f'qdist_gap_To_{q_label}'] = (df[f'dist_To_nc_{q_label}'] - df[f'dist_To_ch_{q_label}']).astype('float32')

    QDIST_FEATURES = [
        'qdist_gap_To_q50', 'dist_To_ch_q50', 'dist_To_nc_q50',
        'dist_To_nc_q25', 'qdist_gap_To_q25',
        'dist_To_nc_q75', 'dist_To_ch_q75', 'qdist_gap_To_q75'
    ]
    NEW_NUMS += QDIST_FEATURES
    print(f"  [6/7] Quantile distance features: {len(QDIST_FEATURES)} features")

    # 7. Digit Features
    DIGIT_FEATURES = [
        'tenure_first_digit','tenure_last_digit','tenure_second_digit',
        'tenure_mod10','tenure_mod12','tenure_num_digits',
        'tenure_is_multiple_10','tenure_rounded_10','tenure_dev_from_round10',
        'mc_first_digit','mc_last_digit','mc_second_digit',
        'mc_mod10','mc_mod100','mc_num_digits',
        'mc_is_multiple_10','mc_is_multiple_50',
        'mc_rounded_10','mc_fractional','mc_dev_from_round10',
        'tc_first_digit','tc_last_digit','tc_second_digit',
        'tc_mod10','tc_mod100','tc_num_digits',
        'tc_is_multiple_10','tc_is_multiple_100',
        'tc_rounded_100','tc_fractional','tc_dev_from_round100',
        'tenure_years','tenure_months_in_year',
        'mc_per_digit','tc_per_digit'
    ]
    for df in [train, test]:
        t_str = df['tenure'].astype(str)
        df['tenure_first_digit'] = t_str.str[0].astype(int)
        df['tenure_last_digit'] = t_str.str[-1].astype(int)
        df['tenure_second_digit'] = t_str.apply(lambda x: int(x[1]) if len(x) > 1 else 0)
        df['tenure_mod10'] = df['tenure'] % 10
        df['tenure_mod12'] = df['tenure'] % 12
        df['tenure_num_digits'] = t_str.str.len()
        df['tenure_is_multiple_10'] = (df['tenure'] % 10 == 0).astype('float32')
        df['tenure_rounded_10'] = np.round(df['tenure']/10)*10
        df['tenure_dev_from_round10'] = abs(df['tenure'] - df['tenure_rounded_10'])

        mc_str = df['MonthlyCharges'].astype(str).str.replace('.', '', regex=False)
        df['mc_first_digit'] = mc_str.str[0].astype(int)
        df['mc_last_digit'] = mc_str.str[-1].astype(int)
        df['mc_second_digit'] = mc_str.apply(lambda x: int(x[1]) if len(x) > 1 else 0)
        df['mc_mod10'] = np.floor(df['MonthlyCharges']) % 10
        df['mc_mod100'] = np.floor(df['MonthlyCharges']) % 100
        df['mc_num_digits'] = np.floor(df['MonthlyCharges']).astype(int).astype(str).str.len()
        df['mc_is_multiple_10'] = (np.floor(df['MonthlyCharges']) % 10 == 0).astype('float32')
        df['mc_is_multiple_50'] = (np.floor(df['MonthlyCharges']) % 50 == 0).astype('float32')
        df['mc_rounded_10'] = np.round(df['MonthlyCharges']/10)*10
        df['mc_fractional'] = df['MonthlyCharges'] - np.floor(df['MonthlyCharges'])
        df['mc_dev_from_round10'] = abs(df['MonthlyCharges'] - df['mc_rounded_10'])

        tc_str = df['TotalCharges'].astype(str).str.replace('.', '', regex=False)
        df['tc_first_digit'] = tc_str.str[0].astype(int)
        df['tc_last_digit'] = tc_str.str[-1].astype(int)
        df['tc_second_digit'] = tc_str.apply(lambda x: int(x[1]) if len(x) > 1 else 0)
        df['tc_mod10'] = np.floor(df['TotalCharges']) % 10
        df['tc_mod100'] = np.floor(df['TotalCharges']) % 100
        df['tc_num_digits'] = np.floor(df['TotalCharges']).astype(int).astype(str).str.len()
        df['tc_is_multiple_10'] = (np.floor(df['TotalCharges']) % 10 == 0).astype('float32')
        df['tc_is_multiple_100'] = (np.floor(df['TotalCharges']) % 100 == 0).astype('float32')
        df['tc_rounded_100'] = np.round(df['TotalCharges']/100)*100
        df['tc_fractional'] = df['TotalCharges'] - np.floor(df['TotalCharges'])
        df['tc_dev_from_round100'] = abs(df['TotalCharges'] - df['tc_rounded_100'])

        df['tenure_years'] = df['tenure'] // 12
        df['tenure_months_in_year'] = df['tenure'] % 12
        df['mc_per_digit'] = df['MonthlyCharges'] / (df['mc_num_digits'] + 0.001)
        df['tc_per_digit'] = df['TotalCharges'] / (df['tc_num_digits'] + 0.001)

    NEW_NUMS += DIGIT_FEATURES
    print(f"  [7/7] Digit features: {len(DIGIT_FEATURES)} features")

    # 8. Numericals as Categories
    for col in NUMS:
        _new = f'CAT_{col}'
        NUM_AS_CAT.append(_new)
        for df in [train, test]:
            df[_new] = df[col].astype(str).astype('category')
    print(f"  [8/8] Num-as-cat: {len(NUMS)} features")

    # Bigram / Trigram
    BIGRAM_COLS = []
    TRIGRAM_COLS = []
    for c1, c2 in combinations(TOP_CATS_FOR_NGRAM, 2):
        col_name = f"BG_{c1}_{c2}"
        for df in [train, test]:
            df[col_name] = (df[c1].astype(str) + "_" + df[c2].astype(str)).astype('category')
        BIGRAM_COLS.append(col_name)

    TOP4 = TOP_CATS_FOR_NGRAM[:4]
    for c1, c2, c3 in combinations(TOP4, 3):
        col_name = f"TG_{c1}_{c2}_{c3}"
        for df in [train, test]:
            df[col_name] = (df[c1].astype(str) + "_" + df[c2].astype(str) + "_" + df[c3].astype(str)).astype('category')
        TRIGRAM_COLS.append(col_name)

    NGRAM_COLS = BIGRAM_COLS + TRIGRAM_COLS
    print(f"  [+] Bigram: {len(BIGRAM_COLS)} | Trigram: {len(TRIGRAM_COLS)} features")

    FEATURES = NUMS + CATS + NEW_NUMS + NUM_AS_CAT + NGRAM_COLS
    TE_COLUMNS = NUM_AS_CAT + CATS
    TE_NGRAM_COLUMNS = NGRAM_COLS
    STATS = ['std', 'min', 'max']

    print(f"\n  Total features: {len(FEATURES)}")
    return train, test, FEATURES, TE_COLUMNS, TE_NGRAM_COLUMNS, STATS

# --- Training ---

def train_models(train, test, FEATURES, TE_COLUMNS, TE_NGRAM_COLUMNS, STATS):
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation

    models = {
        'XGB':  lambda: XGBClassifier(**XGB_PARAMS),
        'CB':   lambda: CatBoostClassifier(**CB_PARAMS),
        'LGBM': lambda: LGBMClassifier(**LGBM_PARAMS),
    }

    skf_outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    skf_inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    oof = {name: np.zeros(len(train)) for name in models}
    pred = {name: np.zeros(len(test)) for name in models}
    fold_scores = {name: [] for name in models}

    print(f"\n{'='*60}")
    print(f"TRAINING {N_FOLDS}-FOLD CV | {len(FEATURES)} features | 3 models")
    print(f"{'='*60}")
    t0 = time.time()

    for i, (train_idx, val_idx) in enumerate(skf_outer.split(train, train[TARGET])):
        print(f"\n--- Fold {i+1}/{N_FOLDS} ---")

        X_tr = train.loc[train_idx, FEATURES + [TARGET]].reset_index(drop=True).copy()
        y_tr = train.loc[train_idx, TARGET].values
        X_val = train.loc[val_idx, FEATURES].reset_index(drop=True).copy()
        y_val = train.loc[val_idx, TARGET].values
        X_te = test[FEATURES].reset_index(drop=True).copy()

        # Inner KFold TE for original categoricals
        for j, (in_tr, in_va) in enumerate(skf_inner.split(X_tr, y_tr)):
            X_tr2 = X_tr.loc[in_tr, FEATURES + [TARGET]].copy()
            for col in TE_COLUMNS:
                tmp = X_tr2.groupby(col, observed=False)[TARGET].agg(STATS)
                tmp.columns = [f"TE1_{col}_{s}" for s in STATS]
                X_va2 = X_tr.loc[in_va, [col]].copy()
                X_va2 = X_va2.merge(tmp, on=col, how="left")
                for c in tmp.columns:
                    X_tr.loc[in_va, c] = X_va2[c].values.astype("float32")

        # Full-fold TE for val/test
        for col in TE_COLUMNS:
            tmp = X_tr.groupby(col, observed=False)[TARGET].agg(STATS)
            tmp.columns = [f"TE1_{col}_{s}" for s in STATS]
            tmp = tmp.astype("float32")
            X_val = X_val.merge(tmp, on=col, how="left")
            X_te = X_te.merge(tmp, on=col, how="left")
            for c in tmp.columns:
                for df in [X_tr, X_val, X_te]:
                    df[c] = df[c].fillna(0)

        # Inner KFold TE for N-gram categoricals
        for j, (in_tr, in_va) in enumerate(skf_inner.split(X_tr, y_tr)):
            X_tr2 = X_tr.loc[in_tr].copy()
            for col in TE_NGRAM_COLUMNS:
                ng_te = X_tr2.groupby(col, observed=False)[TARGET].mean()
                ng_name = f"TE_ng_{col}"
                mapped = X_tr.loc[in_va, col].astype(str).map(ng_te)
                X_tr.loc[in_va, ng_name] = pd.to_numeric(mapped, errors='coerce').fillna(0.5).astype('float32').values

        # Full-fold TE for n-grams on val/test
        for col in TE_NGRAM_COLUMNS:
            ng_te = X_tr.groupby(col, observed=False)[TARGET].mean()
            ng_name = f"TE_ng_{col}"
            X_val[ng_name] = pd.to_numeric(X_val[col].astype(str).map(ng_te), errors='coerce').fillna(0.5).astype('float32')
            X_te[ng_name] = pd.to_numeric(X_te[col].astype(str).map(ng_te), errors='coerce').fillna(0.5).astype('float32')
            X_tr[ng_name] = X_tr.get(ng_name, pd.Series(0.5, index=X_tr.index)).fillna(0.5).astype('float32')

        # Drop raw cat cols
        TO_REMOVE = TE_COLUMNS + TE_NGRAM_COLUMNS
        fit_cols = [c for c in X_tr.columns if c not in TO_REMOVE + [TARGET]]
        X_tr_fit = X_tr[fit_cols]
        X_val_fit = X_val.reindex(columns=fit_cols, fill_value=0)
        X_te_fit = X_te.reindex(columns=fit_cols, fill_value=0)

        for model_name, model_fn in models.items():
            model = model_fn()
            try:
                if model_name == 'LGBM':
                    model.fit(X_tr_fit, y_tr,
                              eval_set=[(X_val_fit, y_val)],
                              callbacks=[early_stopping(100, verbose=False),
                                         log_evaluation(0)])
                else:
                    model.fit(X_tr_fit, y_tr,
                              eval_set=[(X_val_fit, y_val)],
                              verbose=False)
            except Exception:
                model.fit(X_tr_fit, y_tr)

            val_pred = model.predict_proba(X_val_fit)[:, 1]
            oof[model_name][val_idx] = val_pred
            pred[model_name] += model.predict_proba(X_te_fit)[:, 1] / N_FOLDS

            score = roc_auc_score(y_val, val_pred)
            fold_scores[model_name].append(score)
            print(f"  [{model_name}] Fold {i+1} AUC: {score:.5f}")

    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed/60:.1f} min")
    for name in models:
        overall = roc_auc_score(train[TARGET], oof[name])
        print(f"  [{name}] OOF AUC: {overall:.5f} | Mean: {np.mean(fold_scores[name]):.5f}")
        np.save(OOF_DIR / f"{name}_oof.npy", oof[name])
        np.save(TEST_DIR / f"{name}_test.npy", pred[name])

    return oof, pred

# --- Ensemble: both simple blend and rank averaging ---

def ensemble(oof, pred, y_true, test_ids):
    model_names = list(oof.keys())
    preds_oof = np.array([oof[m] for m in model_names])
    preds_test = np.array([pred[m] for m in model_names])
    n = preds_oof.shape[1]

    # 1. Simple average
    simple_oof = preds_oof.mean(axis=0)
    simple_auc = roc_auc_score(y_true, simple_oof)
    print(f"\n[Simple avg]  OOF AUC: {simple_auc:.5f}")

    # 2. Rank averaging
    ranked_oof = np.array([rankdata(preds_oof[i]) / n for i in range(len(model_names))])
    ranked_test = np.array([rankdata(preds_test[i]) / len(preds_test[i]) for i in range(len(model_names))])
    rank_oof = ranked_oof.mean(axis=0)
    rank_auc = roc_auc_score(y_true, rank_oof)
    print(f"[Rank avg]    OOF AUC: {rank_auc:.5f}")

    # 3. Optimized weights on raw preds
    def objective(w):
        return -roc_auc_score(y_true, np.average(preds_oof, axis=0, weights=w))
    constraints = [
        {'type': 'ineq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'ineq', 'fun': lambda w: 1 - np.sum(w)},
    ]
    w0 = np.ones(len(model_names)) / len(model_names)
    result = minimize(objective, w0, method='COBYLA',
                      bounds=Bounds(0, 1), constraints=constraints)
    opt_w = result.x
    opt_oof = np.average(preds_oof, axis=0, weights=opt_w)
    opt_auc = roc_auc_score(y_true, opt_oof)
    print(f"[Opt weights] OOF AUC: {opt_auc:.5f}")
    for name, w in zip(model_names, opt_w):
        print(f"  {name}: {w:.4f}")

    # Pick best method
    best_auc = max(simple_auc, rank_auc, opt_auc)
    if best_auc == rank_auc:
        final_test = ranked_test.mean(axis=0)
        method = "rank_avg"
    elif best_auc == opt_auc:
        final_test = np.average(preds_test, axis=0, weights=opt_w)
        method = "opt_weights"
    else:
        final_test = preds_test.mean(axis=0)
        method = "simple_avg"

    print(f"\nBest method: {method} | AUC: {best_auc:.5f}")

    sub = pd.DataFrame({ID_COL: test_ids, TARGET: final_test})
    out_path = OUTPUT_DIR / f"submission_v4_{method}_auc{best_auc:.4f}.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission saved: {out_path}")

    return best_auc

# --- Main ---

def run():
    print("=" * 60)
    print("PIPELINE V5 - XGB + CB + LGBM + Digit Features + Rank Averaging")
    print("=" * 60)

    train, test, orig, train_ids, test_ids = load_data()
    train, test, FEATURES, TE_COLUMNS, TE_NGRAM_COLUMNS, STATS = engineer_features(train, test, orig)
    oof, pred = train_models(train, test, FEATURES, TE_COLUMNS, TE_NGRAM_COLUMNS, STATS)
    best_auc = ensemble(oof, pred, train[TARGET], test_ids)

    print(f"\nFinal best CV AUC: {best_auc:.5f}")
    print("Done!")


if __name__ == "__main__":
    run()
