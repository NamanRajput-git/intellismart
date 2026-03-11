"""
preprocess.py — Data Preprocessing for REDD / UK-DALE / REFIT
Outputs: data/train.npz, data/val.npz, data/test.npz

Expected raw directory layout:
  raw_data/
  ├── house_1/ (or h1/, building1/, etc.)
  │   ├── channel_1.dat   (aggregate)
  │   ├── channel_2.dat   (fridge)
  │   └── ...
  └── house_6/
      └── ...

Adapt _load_house() below to your actual dataset format.

Usage:
  python preprocess.py --raw_dir ./raw_data --out_dir ./data

This script:
1. Resamples all signals to 1 Hz
2. Clips aggregate at 99th percentile (removes spikes)
3. Z-score normalizes aggregate (fit on train only)
4. Min-max normalizes appliances per appliance (fit on train only)
5. Computes cyclical time features
6. Builds ON/OFF labels (threshold-based)
7. Splits by HOUSE (prevents data leakage)
8. Saves .npz files with keys: aggregate, appliances, states, time_feats
"""

import argparse
import os
from pathlib import Path

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

APPLIANCE_NAMES = ["fridge", "washing_machine", "dishwasher", "microwave", "kettle", "tv"]
N_APPLIANCES    = len(APPLIANCE_NAMES)
WINDOW_SIZE     = 599
STRIDE          = 60         # 1-minute stride → reasonable coverage
SAMPLE_RATE_HZ  = 1          # target 1 Hz

# ON/OFF threshold per appliance (Watts)
ON_THRESHOLD = {
    "fridge":          10.0,
    "washing_machine": 20.0,
    "dishwasher":      10.0,
    "microwave":       50.0,
    "kettle":          200.0,
    "tv":              10.0,
}

# House split (adapt indices to your dataset)
TRAIN_HOUSES = [1, 2, 3, 4]
VAL_HOUSES   = [5]
TEST_HOUSES  = [6]


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading — ADAPT THIS FUNCTION TO YOUR DATASET FORMAT
# ─────────────────────────────────────────────────────────────────────────────

def _load_house(raw_dir: str, house_id: int):
    """
    Load and resample a single house's data to 1 Hz.

    Returns:
      aggregate:  np.ndarray (T,)  — aggregate power in Watts
      appliances: dict { name: np.ndarray (T,) }  — per-appliance power
      timestamps: np.ndarray (T,)  — unix timestamps (int64)

    ── Adapt this function to your actual dataset format ──
    The implementation below is a skeleton that generates synthetic data
    so the pipeline can be tested end-to-end without real data.
    """

    # ── Replace below with real loading code ──────────────────────────────────
    # Example for REDD (CSV format):
    #   import pandas as pd
    #   path = Path(raw_dir) / f"house_{house_id}"
    #   agg = pd.read_csv(path / "channel_1.dat", sep=" ", header=None,
    #                     names=["ts","watts"], index_col="ts")
    #   agg = agg.resample("1s").mean().ffill()
    #   ...
    # ─────────────────────────────────────────────────────────────────────────

    print(f"  [preprocess] House {house_id}: generating synthetic 30-day data")
    T = 30 * 24 * 3600   # 30 days at 1 Hz
    rng = np.random.default_rng(house_id)
    ts  = np.arange(T, dtype=np.int64)

    # Synthetic aggregate: base load + appliance cycles
    aggregate = rng.normal(500, 150, T).astype(np.float32).clip(0)

    apps = {}
    for name in APPLIANCE_NAMES:
        app_signal = np.zeros(T, dtype=np.float32)
        thresh = ON_THRESHOLD[name]
        # Sprinkle random ON cycles
        n_cycles = int(T / 3600 * {"fridge":12,"washing_machine":1,"dishwasher":1,
                                    "microwave":3,"kettle":5,"tv":4}[name])
        for _ in range(n_cycles):
            start = rng.integers(0, T - 3600)
            dur   = rng.integers(60, 3600)
            power = rng.normal(ON_THRESHOLD[name]*10, ON_THRESHOLD[name]*2)
            app_signal[start:start+dur] = max(thresh+1, power)
        aggregate += app_signal
        apps[name] = app_signal

    return aggregate, apps, ts


# ─────────────────────────────────────────────────────────────────────────────
# Window Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_windows(
    aggregate: np.ndarray,
    appliances: dict,
    timestamps: np.ndarray,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
):
    """
    Slide window across the time series.

    Returns:
      X_agg:  (N, window_size)      — aggregate windows
      X_apps: (N, N_APPLIANCES, window_size)  — appliance windows
      Y_state:(N, N_APPLIANCES)     — ON/OFF label (majority vote in window)
      TF:     (N, 6)                — cyclical time features from window start
    """
    n_wins = (len(aggregate) - window_size) // stride + 1
    X_agg   = np.zeros((n_wins, window_size), dtype=np.float32)
    X_apps  = np.zeros((n_wins, N_APPLIANCES, window_size), dtype=np.float32)
    Y_state = np.zeros((n_wins, N_APPLIANCES), dtype=np.float32)
    TF      = np.zeros((n_wins, 6), dtype=np.float32)

    for i in range(n_wins):
        s = i * stride
        e = s + window_size
        X_agg[i] = aggregate[s:e]

        # Time features from window midpoint
        ts_mid = int(timestamps[s + window_size // 2])
        import datetime
        dt     = datetime.datetime.utcfromtimestamp(ts_mid)
        hour, dow, month = dt.hour, dt.weekday(), dt.month
        TF[i] = [
            np.sin(2*np.pi*hour/24),  np.cos(2*np.pi*hour/24),
            np.sin(2*np.pi*dow/7),    np.cos(2*np.pi*dow/7),
            np.sin(2*np.pi*month/12), np.cos(2*np.pi*month/12),
        ]

        for j, name in enumerate(APPLIANCE_NAMES):
            app_window = appliances[name][s:e]
            X_apps[i, j] = app_window
            Y_state[i, j] = float((app_window > ON_THRESHOLD[name]).mean() > 0.3)

    return X_agg, X_apps, Y_state, TF


# ─────────────────────────────────────────────────────────────────────────────
# Normalization
# ─────────────────────────────────────────────────────────────────────────────

def fit_normalization(X_agg: np.ndarray, X_apps: np.ndarray):
    """Fit stats on training data only."""
    # Clip aggregate at 99th percentile
    p99      = float(np.percentile(X_agg, 99))
    X_agg_cl = np.clip(X_agg, None, p99)
    mean_agg = float(X_agg_cl.mean())
    std_agg  = float(X_agg_cl.std())

    # Per-appliance min/max across all train windows
    # X_apps: (N, n_appliances, window_size)
    flat     = X_apps.transpose(0,2,1).reshape(-1, N_APPLIANCES)   # (N*T, n_app)
    app_max  = flat.max(axis=0).tolist()
    app_min  = flat.min(axis=0).tolist()

    return {"mean": mean_agg, "std": std_agg, "p99_clip": p99,
            "appliance_max": app_max, "appliance_min": app_min}


def apply_normalization(X_agg, X_apps, stats):
    """Apply fitted normalization to a split."""
    X_agg_n = np.clip(X_agg, None, stats["p99_clip"])
    X_agg_n = (X_agg_n - stats["mean"]) / max(stats["std"], 1e-6)

    amax = np.array(stats["appliance_max"])
    amin = np.array(stats["appliance_min"])
    # X_apps: (N, n_appliances, window_size)
    denom = (amax - amin).clip(min=1e-6)
    X_apps_n = (X_apps - amin[None,:,None]) / denom[None,:,None]

    return X_agg_n.astype(np.float32), X_apps_n.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Main Preprocessing Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def process_split(raw_dir, house_ids, window_size=WINDOW_SIZE, stride=STRIDE):
    all_agg, all_apps, all_states, all_tf = [], [], [], []
    for hid in house_ids:
        agg, apps, ts = _load_house(raw_dir, hid)
        wa, xa, ys, tf = extract_windows(agg, apps, ts, window_size, stride)
        all_agg.append(wa); all_apps.append(xa)
        all_states.append(ys); all_tf.append(tf)
    return (np.concatenate(all_agg), np.concatenate(all_apps),
            np.concatenate(all_states), np.concatenate(all_tf))


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    print("[Preprocess] Processing splits...")

    print("[Preprocess] → train")
    train_agg, train_apps, train_states, train_tf = process_split(args.raw_dir, TRAIN_HOUSES)
    print("[Preprocess] → val")
    val_agg,   val_apps,   val_states,   val_tf   = process_split(args.raw_dir, VAL_HOUSES)
    print("[Preprocess] → test")
    test_agg,  test_apps,  test_states,  test_tf  = process_split(args.raw_dir, TEST_HOUSES)

    print("[Preprocess] Fitting normalization on train split...")
    stats = fit_normalization(train_agg, train_apps)
    import json
    with open(os.path.join(args.out_dir, "norm_stats.json"), "w") as f:
        json.dump({**stats, "appliance_names": APPLIANCE_NAMES}, f, indent=2)
    print(f"  Saved norm_stats.json (mean={stats['mean']:.1f}, std={stats['std']:.1f})")

    for name, agg, apps, states, tf in [
        ("train", train_agg, train_apps, train_states, train_tf),
        ("val",   val_agg,   val_apps,   val_states,   val_tf),
        ("test",  test_agg,  test_apps,  test_states,  test_tf),
    ]:
        agg_n, apps_n = apply_normalization(agg, apps, stats)
        out = os.path.join(args.out_dir, f"{name}.npz")
        np.savez_compressed(out, aggregate=agg_n, appliances=apps_n,
                            states=states, time_feats=tf)
        print(f"  Saved {name}.npz — {len(agg_n)} windows")

    print(f"\n[Preprocess] Done! Data in: {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="./raw_data")
    parser.add_argument("--out_dir", type=str, default="./data")
    args = parser.parse_args()
    main(args)
