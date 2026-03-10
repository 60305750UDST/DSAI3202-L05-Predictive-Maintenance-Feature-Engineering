import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

logger = logging.getLogger(__name__)

SENSOR_COLS = ["sensor_2","sensor_3","sensor_4","sensor_6","sensor_7",
               "sensor_8","sensor_9","sensor_11","sensor_12","sensor_13",
               "sensor_14","sensor_15","sensor_17","sensor_20","sensor_21"]

def dataset_summary(df):
    print("="*60)
    print(f"Shape: {df.shape}")
    print(f"Engines: {df['engine_id'].nunique()}")
    print(f"Cycle range: {df['cycle'].min()} to {df['cycle'].max()}")
    print(f"Nulls: {df.isnull().sum().sum()}")
    print("="*60)
    return df.describe().T

def plot_rul_distribution(df, output_path=None):
    lifetimes = df.groupby("engine_id")["cycle"].max()
    fig, ax = plt.subplots(figsize=(8,4))
    ax.hist(lifetimes, bins=20, color="steelblue", edgecolor="white")
    ax.axvline(lifetimes.mean(), color="tomato", linestyle="--", label=f"Mean={lifetimes.mean():.0f}")
    ax.set_xlabel("Engine Lifetime (cycles)")
    ax.set_ylabel("Count")
    ax.set_title("Engine Lifetime Distribution - FD001")
    ax.legend()
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    plt.close(fig)

def plot_sensor_trajectories(df, engine_ids=None, sensors=None, output_path=None):
    if engine_ids is None:
        engine_ids = sorted(df["engine_id"].unique())[:5]
    if sensors is None:
        sensors = SENSOR_COLS[:6]
    fig, axes = plt.subplots(len(sensors), 1, figsize=(14, 2.5*len(sensors)))
    if len(sensors) == 1:
        axes = [axes]
    palette = plt.cm.tab10.colors
    for idx, sensor in enumerate(sensors):
        for eidx, eid in enumerate(engine_ids):
            d = df[df["engine_id"]==eid]
            axes[idx].plot(d["cycle"], d[sensor], color=palette[eidx%10], linewidth=0.9, alpha=0.8)
        axes[idx].set_ylabel(sensor, fontsize=9)
        axes[idx].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Cycle")
    fig.suptitle("Sensor Trajectories - FD001", fontsize=13)
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_sensor_vs_rul(df, sensors=None, output_path=None):
    if sensors is None:
        sensors = SENSOR_COLS[:8]
    if "RUL" not in df.columns:
        return
    sample = df.sample(min(5000, len(df)), random_state=42)
    cols = 4
    rows = (len(sensors) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5*rows))
    axes = axes.flatten()
    for i, sensor in enumerate(sensors):
        axes[i].scatter(sample[sensor], sample["RUL"], alpha=0.3, s=5, color="steelblue")
        axes[i].set_xlabel(sensor, fontsize=9)
        axes[i].set_ylabel("RUL", fontsize=9)
        axes[i].grid(True, alpha=0.3)
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Sensor Values vs RUL", fontsize=13)
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run_eda(df, output_dir="outputs/eda"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dataset_summary(df)
    pd.DataFrame(summary).to_csv(output_dir / "dataset_summary.csv")
    plot_rul_distribution(df, str(output_dir / "rul_distribution.png"))
    plot_sensor_trajectories(df, output_path=str(output_dir / "sensor_trajectories.png"))
    plot_sensor_vs_rul(df, output_path=str(output_dir / "sensor_vs_rul.png"))
    logger.info("EDA complete. Saved to %s", output_dir)
    return summary
