"""Сравнение алгоритмов при разных k и долях шума."""
import json
import platform
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from clustering import kmeans, kmedoids
from data import BASE, load_data, add_noise, assignments

OUT = BASE / "results"
KS = list(range(3, 10))
NOISE = [0, .01, .03, .05, .10]
SEED, RESTARTS = 42, 3


def main():
    OUT.mkdir(exist_ok=True)
    df, X, scaler = load_data()
    # Одна проекция чистых данных используется на всех диаграммах.
    pca = PCA(n_components=2).fit(X)
    rows, selected = [], {}
    for fraction in NOISE:
        noisy, mask = add_noise(X, fraction, SEED)
        # Матрица расстояний переиспользуется для всех k у k-Medoids.
        D = cdist(noisy, noisy)
        for k in KS:
            for name in ("kmeans", "kmedoids"):
                start = time.perf_counter()
                if name == "kmeans":
                    result = kmeans(noisy, k, RESTARTS, seed=SEED)
                else:
                    result = kmedoids(noisy, k, RESTARTS, seed=SEED, distances=D)
                rows.append(dict(algorithm=name, k=k, noise=fraction, error=result.error,
                                 objective=result.objective, iterations=result.iterations,
                                 seconds=time.perf_counter()-start))
                if k == 4 and fraction in (0, .10):
                    tag = f"{name}_noise{round(fraction*100)}"
                    assignments(df, noisy, scaler, result, mask).to_csv(
                        OUT / f"{tag}.csv", index=False, encoding="utf-8-sig")
                    selected[(name, fraction)] = (noisy.copy(), mask.copy(), result)
        print(f"Шум {fraction:.0%} завершён", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(dict(n=len(X), seed=SEED,
        restarts=RESTARTS, features=X.shape[1], python=platform.python_version(),
        rows=rows), ensure_ascii=False, indent=2), encoding="utf8")
    # Общая ошибка позволяет сравнивать оба алгоритма на одной шкале.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, name in zip(axes, ("kmeans", "kmedoids")):
        for fraction in NOISE:
            subset = [r for r in rows if r["algorithm"] == name and r["noise"] == fraction]
            ax.plot(KS, [r["error"] for r in subset], "o-", label=f"{fraction:.0%}")
        ax.set(title=name, xlabel="Число кластеров k", ylabel="Средняя квадратичная ошибка", xticks=KS)
        ax.grid(alpha=.25)
        ax.legend(title="Шум", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "error.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, ((name, fraction), (points, mask, result)) in zip(axes.flat, selected.items()):
        xy = pca.transform(points)
        ax.scatter(xy[:, 0], xy[:, 1], c=result.labels, cmap="tab10", s=13, alpha=.7, vmin=0, vmax=9)
        ax.scatter(xy[mask, 0], xy[mask, 1], marker="x", c="black", s=30, label="Шум")
        centers = pca.transform(result.centers)
        ax.scatter(centers[:, 0], centers[:, 1], marker="P", c="white", edgecolors="black", s=85)
        ax.set(title=f"{name}, k=4, шум {fraction:.0%}", xlabel="PC1", ylabel="PC2")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "scatter.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
