"""Подготовка числовых признаков и воспроизводимое добавление шума."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
FEATURES = ["Age", "YearsEmployed", "Income", "CardDebt", "OtherDebt", "DebtIncomeRatio"]


def load_data(path=None):
    df = pd.read_csv(path or BASE / "customers.csv")
    # Идентификаторы и категориальные поля не участвуют в расчёте расстояний.
    values = df[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Selected features contain missing or infinite values")
    scaler = StandardScaler()
    return df, scaler.fit_transform(values), scaler


def add_noise(X, fraction=0.0, seed=42):
    if not 0 <= fraction <= 1:
        raise ValueError("Noise fraction must be in [0, 1]")
    rng = np.random.default_rng(seed)
    n, d = X.shape
    order = rng.permutation(n)
    columns = rng.integers(d, size=n)
    shifts = rng.choice([-1, 1], size=n) * rng.uniform(2, 4, size=n)
    mask = np.zeros(n, dtype=bool)
    mask[order[:round(n * fraction)]] = True
    noisy = X.copy()
    # Одна координата выбранного объекта смещается на 2–4 стандартных отклонения.
    idx = np.flatnonzero(mask)
    noisy[idx, columns[idx]] += shifts[idx]
    return noisy, mask


def assignments(df, X, scaler, result, noise):
    out = df[["CustomerId"]].copy()
    out[FEATURES] = scaler.inverse_transform(X)
    out["Cluster"] = result.labels
    out["Noisy"] = noise.astype(int)
    return out
