import os, time, logging, hashlib, pickle
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SENSOR_COLS = ["sensor_2","sensor_3","sensor_4","sensor_6","sensor_7",
               "sensor_8","sensor_9","sensor_11","sensor_12","sensor_13",
               "sensor_14","sensor_15","sensor_17","sensor_20","sensor_21"]

def build_tsfresh_dataframe(df, sensor_cols=None, window_size=30, step_size=1, use_last_window_only=False):
    if sensor_cols is None:
        sensor_cols = [c for c in SENSOR_COLS if c in df.columns]
    records = []
    for engine_id, grp in df.groupby("engine_id", sort=False):
        grp = grp.sort_values("cycle").reset_index(drop=True)
        n = len(grp)
        if use_last_window_only:
            start = max(0, n - window_size)
            window = grp.iloc[start:]
            sub = window[sensor_cols].copy()
            sub["id"] = f"{engine_id}_end"
            sub["time"] = range(len(sub))
            records.append(sub)
        else:
            for end in range(window_size, n+1, step_size):
                window = grp.iloc[end-window_size:end]
                sub = window[sensor_cols].copy()
                sub["id"] = f"{engine_id}_{end}"
                sub["time"] = range(window_size)
                records.append(sub)
    result = pd.concat(records, ignore_index=True)
    return result[["id","time"] + sensor_cols]

def build_rul_labels(df, window_size=30, step_size=1):
    labels = {}
    for engine_id, grp in df.groupby("engine_id", sort=False):
        grp = grp.sort_values("cycle").reset_index(drop=True)
        n = len(grp)
        for end in range(window_size, n+1, step_size):
            labels[f"{engine_id}_{end}"] = grp.iloc[end-1]["RUL"]
    return pd.Series(labels)

def extract_tsfresh_features(df, sensor_cols=None, window_size=30, step_size=1,
                              fc_params="efficient", n_jobs=-1, cache_dir=None,
                              use_last_window_only=False, disable_progressbar=False):
    from tsfresh import extract_features
    from tsfresh.utilities.dataframe_functions import impute
    from tsfresh.feature_extraction import EfficientFCParameters, MinimalFCParameters, ComprehensiveFCParameters

    if sensor_cols is None:
        sensor_cols = [c for c in SENSOR_COLS if c in df.columns]

    params_map = {"minimal": MinimalFCParameters(),
                  "efficient": EfficientFCParameters(),
                  "comprehensive": ComprehensiveFCParameters()}
    settings = params_map.get(fc_params, EfficientFCParameters())

    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        data_hash = hashlib.md5(pd.util.hash_pandas_object(df).values).hexdigest()[:12]
        cache_file = cache_dir / f"features_{fc_params}_w{window_size}_{data_hash}.pkl"
        if cache_file.exists():
            logger.info("Loading cached features from %s", cache_file)
            with open(cache_file, "rb") as f:
                return pickle.load(f)

    t0 = time.perf_counter()
    ts_df = build_tsfresh_dataframe(df, sensor_cols, window_size, step_size, use_last_window_only)
    logger.info("tsfresh input shape: %s", ts_df.shape)

    rul_series = None
    if "RUL" in df.columns and not use_last_window_only:
        rul_series = build_rul_labels(df, window_size, step_size)

    features = extract_features(ts_df, column_id="id", column_sort="time",
                                 default_fc_parameters=settings, n_jobs=n_jobs,
                                 disable_progressbar=disable_progressbar,
                                 impute_function=impute)

    logger.info("Extracted %d features in %.2fs", features.shape[1], time.perf_counter()-t0)
    result = (features, rul_series)

    if cache_dir:
        with open(cache_file, "wb") as f:
            pickle.dump(result, f)

    return result

def align_features_labels(features, rul_series):
    common = features.index.intersection(rul_series.index)
    return features.loc[common], rul_series.loc[common]
