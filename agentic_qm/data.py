"""Dataset loaders for the Agentic Quality Management (AQM) framework.

Two public industrial datasets are supported:

* SECOM  (UCI id 179)  - semiconductor manufacturing, 1567 lots x 590 sensors,
  104 failed lots, time-stamped. Primary benchmark.
* AI4I 2020 (UCI id 601) - predictive-maintenance / process-quality data,
  10 000 records x 6 process variables, 339 failures. Generalisation benchmark.

Both are downloaded automatically from the UCI repository when missing.
Records are returned in chronological order so that every experiment respects
time (train on the past, test on the future).
"""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SECOM_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
AI4I_URL = ("https://archive.ics.uci.edu/static/public/601/"
            "ai4i+2020+predictive+maintenance+dataset.zip")


def _download_zip(url: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    print(f"[data] downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        payload = r.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        z.extractall(dest)


def load_secom(root: str = "data/secom"):
    """Return X (DataFrame), y (0/1 array, 1 = fail), timestamps (Series)."""
    data_f = os.path.join(root, "secom.data")
    lab_f = os.path.join(root, "secom_labels.data")
    if not (os.path.exists(data_f) and os.path.exists(lab_f)):
        _download_zip(SECOM_URL, root)
    X = pd.read_csv(data_f, sep=r"\s+", header=None, na_values=["NaN"])
    X.columns = [f"S{i:03d}" for i in range(X.shape[1])]
    lab = pd.read_csv(lab_f, sep=" ", header=None, names=["label", "ts"],
                      quotechar='"')
    ts = pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S")
    order = np.argsort(ts.values, kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    y = (lab["label"].values[order] == 1).astype(int)
    ts = ts.iloc[order].reset_index(drop=True)
    return X, y, ts


def load_ai4i(root: str = "data/ai4i"):
    """Return X (DataFrame), y (0/1 array, 1 = machine/quality failure), index.

    Failure-mode flags (TWF, HDF, PWF, OSF, RNF) are dropped because they
    directly encode the target (label leakage).
    """
    f = os.path.join(root, "ai4i2020.csv")
    if not os.path.exists(f):
        _download_zip(AI4I_URL, root)
    df = pd.read_csv(f, encoding="utf-8-sig").sort_values("UDI")
    y = df["Machine failure"].values.astype(int)
    X = df[["Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]].copy()
    X.columns = ["AirTemp", "ProcTemp", "RotSpeed", "Torque", "ToolWear"]
    # engineered physics-informed features (power and temperature gap)
    X["Power"] = X["Torque"] * X["RotSpeed"] * 2 * np.pi / 60.0
    X["TempGap"] = X["ProcTemp"] - X["AirTemp"]
    for t in ["L", "M", "H"]:
        X[f"Type_{t}"] = (df["Type"].values == t).astype(float)
    return X.reset_index(drop=True), y, pd.Series(df["UDI"].values)


def load_dataset(name: str, data_dir: str = "data"):
    name = name.lower()
    if name == "secom":
        return load_secom(os.path.join(data_dir, "secom"))
    if name == "ai4i":
        return load_ai4i(os.path.join(data_dir, "ai4i"))
    raise ValueError(f"unknown dataset {name}")


def chrono_split(n: int, train_frac: float = 0.7):
    """Indices for a chronological train/test split."""
    cut = int(round(n * train_frac))
    return np.arange(cut), np.arange(cut, n)
