import logging, time
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_regression

logger = logging.getLogger(__name__)

def variance_filter(features, threshold=0.01):
    t0 = time.perf_counter()
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(features)
    kept = features.columns[selector.get_support()].tolist()
    dropped = features.columns[~selector.get_support()].tolist()
    logger.info("Variance filter: %d -> %d features in %.2fs", features.shape[1], len(kept), time.perf_counter()-t0)
    return features[kept], dropped

def correlation_filter(features, threshold=0.95):
    t0 = time.perf_counter()
    corr = features.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    kept = [c for c in features.columns if c not in to_drop]
    logger.info("Correlation filter: %d -> %d features in %.2fs", features.shape[1], len(kept), time.perf_counter()-t0)
    return features[kept], to_drop

def mutual_information_filter(features, target, top_k=None, threshold=None, random_state=42):
    t0 = time.perf_counter()
    common = features.index.intersection(target.index)
    X, y = features.loc[common], target.loc[common]
    mi = mutual_info_regression(X, y, random_state=random_state, n_jobs=-1)
    mi_series = pd.Series(mi, index=features.columns).sort_values(ascending=False)
    if top_k is not None:
        selected = mi_series.head(top_k).index.tolist()
    elif threshold is not None:
        selected = mi_series[mi_series >= threshold].index.tolist()
    else:
        selected = mi_series.index.tolist()
    logger.info("MI filter: %d -> %d features in %.2fs", features.shape[1], len(selected), time.perf_counter()-t0)
    return features[selected], mi_series

def run_filter_pipeline(features, target, var_threshold=0.01, corr_threshold=0.95, mi_top_k=200):
    t0 = time.perf_counter()
    report = {"initial_features": features.shape[1]}
    features, _ = variance_filter(features, var_threshold)
    report["after_variance"] = features.shape[1]
    features, _ = correlation_filter(features, corr_threshold)
    report["after_correlation"] = features.shape[1]
    common = features.index.intersection(target.index)
    if mi_top_k and len(common) > 0:
        features, _ = mutual_information_filter(features.loc[common], target.loc[common],
                                                 top_k=min(mi_top_k, features.shape[1]))
    report["final_features"] = features.shape[1]
    report["total_time_s"] = round(time.perf_counter()-t0, 2)
    logger.info("Filter pipeline: %d -> %d features in %.2fs",
                report["initial_features"], report["final_features"], report["total_time_s"])
    return features, report
