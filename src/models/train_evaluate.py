import json, logging, time, warnings
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

logger = logging.getLogger(__name__)

def nasa_score(y_true, y_pred):
    d = y_pred - y_true
    return float(np.sum(np.where(d<0, np.exp(-d/13)-1, np.exp(d/10)-1)))

def get_model(model_name="lightgbm", params=None, seed=42):
    if model_name == "lightgbm":
        try:
            import lightgbm as lgb
            cfg = dict(n_estimators=1000, learning_rate=0.05, max_depth=7, num_leaves=63,
                       subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
                       random_state=seed, n_jobs=-1, verbose=-1)
            if params: cfg.update(params)
            return lgb.LGBMRegressor(**cfg)
        except ImportError:
            pass
    if model_name == "xgboost":
        try:
            import xgboost as xgb
            cfg = dict(n_estimators=1000, learning_rate=0.05, max_depth=6,
                       subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbosity=0)
            if params: cfg.update(params)
            return xgb.XGBRegressor(**cfg)
        except ImportError:
            pass
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=seed)

def train_model(X_train, y_train, model_name="lightgbm", params=None, seed=42, X_val=None, y_val=None):
    model = get_model(model_name, params, seed)
    t0 = time.perf_counter()
    fit_kwargs = {}
    if X_val is not None and model_name == "lightgbm":
        import lightgbm as lgb
        fit_kwargs["eval_set"] = [(X_val.values if hasattr(X_val,"values") else X_val,
                                   y_val.values if hasattr(y_val,"values") else y_val)]
        fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
    Xtr = X_train.values if hasattr(X_train,"values") else X_train
    ytr = y_train.values if hasattr(y_train,"values") else y_train
    model.fit(Xtr, ytr, **fit_kwargs)
    elapsed = time.perf_counter()-t0
    logger.info("Trained %s in %.2fs", model_name, elapsed)
    return model, elapsed

def evaluate_model(model, X, y_true, model_name="model"):
    Xa = X.values if hasattr(X,"values") else X
    ya = y_true.values if hasattr(y_true,"values") else np.asarray(y_true)
    y_pred = np.clip(model.predict(Xa), 0, None)
    metrics = {"RMSE": float(np.sqrt(mean_squared_error(ya, y_pred))),
               "MAE":  float(mean_absolute_error(ya, y_pred)),
               "R2":   float(r2_score(ya, y_pred)),
               "NASA_score": nasa_score(ya, y_pred)}
    logger.info("[%s] RMSE=%.4f MAE=%.4f R2=%.4f NASA=%.1f",
                model_name, metrics["RMSE"], metrics["MAE"], metrics["R2"], metrics["NASA_score"])
    return metrics, y_pred

def cross_validate_model(model, X, y, cv=5, seed=42):
    kf = KFold(n_splits=cv, shuffle=True, random_state=seed)
    Xa = X.values if hasattr(X,"values") else X
    ya = y.values if hasattr(y,"values") else np.asarray(y)
    rmse = -cross_val_score(model, Xa, ya, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
    r2   =  cross_val_score(model, Xa, ya, cv=kf, scoring="r2", n_jobs=-1)
    return {"cv_RMSE_mean": float(rmse.mean()), "cv_RMSE_std": float(rmse.std()), "cv_R2_mean": float(r2.mean())}

def predict_test_rul(model, test_features, rul_true):
    Xa = test_features.values if hasattr(test_features,"values") else test_features
    y_pred = np.clip(model.predict(Xa), 0, None)
    ya = rul_true.values if hasattr(rul_true,"values") else np.asarray(rul_true)
    metrics = {"test_RMSE": float(np.sqrt(mean_squared_error(ya, y_pred))),
               "test_MAE":  float(mean_absolute_error(ya, y_pred)),
               "test_R2":   float(r2_score(ya, y_pred)),
               "test_NASA_score": nasa_score(ya, y_pred)}
    logger.info("Test RMSE=%.4f MAE=%.4f R2=%.4f NASA=%.1f",
                metrics["test_RMSE"], metrics["test_MAE"], metrics["test_R2"], metrics["test_NASA_score"])
    preds_df = pd.DataFrame({"y_true": ya, "y_pred": y_pred, "error": y_pred-ya})
    return metrics, preds_df
