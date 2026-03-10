import os, time, logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

COLUMN_NAMES = (
    ["engine_id", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
CONSTANT_SENSORS = ["sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]

def load_cmapss(data_dir="data/raw", subset="FD001", max_rul=125):
    data_dir = Path(data_dir)
    def _read(fname):
        return pd.read_csv(data_dir / fname, sep=r"\s+", header=None, names=COLUMN_NAMES)
    train_df = _read(f"train_{subset}.txt")
    test_df  = _read(f"test_{subset}.txt")
    rul_true = pd.read_csv(data_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None, names=["RUL"]).squeeze()
    logger.info("Loaded %s — train: %s rows, test: %s rows", subset, train_df.shape, test_df.shape)
    return train_df, test_df, rul_true

def compute_rul(df, max_rul=125):
    df = df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycle, on="engine_id")
    df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=max_rul)
    df.drop(columns="max_cycle", inplace=True)
    return df

def drop_constant_sensors(df, sensors=CONSTANT_SENSORS):
    to_drop = [c for c in sensors if c in df.columns]
    logger.info("Dropping constant sensors: %s", to_drop)
    return df.drop(columns=to_drop)

def normalize_sensors(train_df, test_df, sensor_cols=None):
    if sensor_cols is None:
        sensor_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    mins = train_df[sensor_cols].min()
    maxs = train_df[sensor_cols].max()
    rng  = (maxs - mins).replace(0, 1)
    train_df = train_df.copy()
    test_df  = test_df.copy()
    train_df[sensor_cols] = (train_df[sensor_cols] - mins) / rng
    test_df[sensor_cols]  = (test_df[sensor_cols]  - mins) / rng
    logger.info("Normalized %d sensor columns.", len(sensor_cols))
    return train_df, test_df

def preprocess_pipeline(data_dir="data/raw", subset="FD001", max_rul=125, output_dir="data/processed"):
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df, rul_true = load_cmapss(data_dir, subset, max_rul)
    train_df = compute_rul(train_df, max_rul)
    train_df = drop_constant_sensors(train_df)
    test_df  = drop_constant_sensors(test_df)
    sensor_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    train_df, test_df = normalize_sensors(train_df, test_df, sensor_cols)
    train_df.to_parquet(output_dir / f"train_{subset}.parquet", index=False)
    test_df.to_parquet(output_dir  / f"test_{subset}.parquet",  index=False)
    rul_true.to_csv(output_dir     / f"RUL_{subset}.csv",       index=False)
    logger.info("Preprocessing done in %.2fs", time.perf_counter() - t0)
    return train_df, test_df, rul_true

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",   default="data/raw")
    parser.add_argument("--subset",     default="FD001")
    parser.add_argument("--max-rul",    type=int, default=125)
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    preprocess_pipeline(args.data_dir, args.subset, args.max_rul, args.output_dir)
