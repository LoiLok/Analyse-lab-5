"""Алгоритмы k-Means и k-Medoids для числовой матрицы."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class Result:
    labels: np.ndarray
    centers: np.ndarray
    error: float
    objective: float
    iterations: int


def _validate(X, k, restarts, max_iter):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError("X must be a finite two-dimensional matrix")
    if not 1 <= k <= len(X) or restarts < 1 or max_iter < 1:
        raise ValueError("Invalid k, restarts or max_iter")
    if len(np.unique(X, axis=0)) < k:
        raise ValueError("k exceeds the number of distinct points")
    return X


def _seed_centers(X, k, rng):
    # Инициализация k-Means++ чаще выбирает удалённые друг от друга точки.
    indices = [int(rng.integers(len(X)))]
    nearest = cdist(X, X[indices], metric="sqeuclidean")[:, 0]
    while len(indices) < k:
        idx = int(rng.choice(len(X), p=nearest / nearest.sum()))
        indices.append(idx)
        nearest = np.minimum(nearest, cdist(X, X[[idx]], metric="sqeuclidean")[:, 0])
    return np.array(indices)


def kmeans(X, k, restarts=5, max_iter=100, seed=42):
    X = _validate(X, k, restarts, max_iter)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        centers = X[_seed_centers(X, k, rng)].copy()
        # Чередуем назначение точек и пересчёт средних.
        for iteration in range(1, max_iter + 1):
            distances = cdist(X, centers, metric="sqeuclidean")
            labels = distances.argmin(axis=1)
            updated = centers.copy()
            farthest = np.argsort(distances.min(axis=1))[::-1]
            used = set()
            for cluster in range(k):
                points = X[labels == cluster]
                if len(points):
                    updated[cluster] = points.mean(axis=0)
                else:
                    idx = next(int(i) for i in farthest if int(i) not in used)
                    used.add(idx)
                    updated[cluster] = X[idx]
            if np.allclose(centers, updated, rtol=0, atol=1e-6):
                centers = updated
                break
            centers = updated
        distances = cdist(X, centers, metric="sqeuclidean")
        labels = distances.argmin(axis=1)
        sse = float(distances[np.arange(len(X)), labels].sum())
        result = Result(labels, centers, sse / len(X), sse, iteration)
        if best is None or result.objective < best.objective:
            best = result
    return best


def kmedoids(X, k, restarts=5, max_iter=100, seed=42, distances=None):
    X = _validate(X, k, restarts, max_iter)
    rng = np.random.default_rng(seed)
    # Матрица расстояний позволяет быстро сравнивать кандидатов в медоиды.
    D = cdist(X, X) if distances is None else np.asarray(distances)
    if D.shape != (len(X), len(X)):
        raise ValueError("Invalid distance matrix shape")
    best = None
    for _ in range(restarts):
        medoids = _seed_centers(X, k, rng)
        for iteration in range(1, max_iter + 1):
            labels = D[:, medoids].argmin(axis=1)
            # При равных расстояниях оставляем медоид в собственном кластере.
            labels[medoids] = np.arange(k)
            updated = medoids.copy()
            for cluster in range(k):
                members = np.flatnonzero(labels == cluster)
                costs = D[np.ix_(members, members)].sum(axis=1)
                updated[cluster] = members[costs.argmin()]
            if np.array_equal(medoids, updated):
                break
            medoids = updated
        labels = D[:, medoids].argmin(axis=1)
        labels[medoids] = np.arange(k)
        nearest = D[np.arange(len(X)), medoids[labels]]
        result = Result(labels, X[medoids].copy(), float(np.mean(nearest ** 2)),
                        float(nearest.sum()), iteration)
        if best is None or result.objective < best.objective:
            best = result
    return best
