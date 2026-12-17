"""Запуск кластеризации и сохранение координат с номерами кластеров."""
import argparse
from pathlib import Path
from clustering import kmeans, kmedoids
from data import load_data, add_noise, assignments


def main():
    p = argparse.ArgumentParser(description="Кластеризация клиентов банка")
    p.add_argument("--data", default=None)
    p.add_argument("--algorithm", choices=["kmeans", "kmedoids"], default="kmeans")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--noise", type=float, default=0, help="Доля шума от 0 до 1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--restarts", type=int, default=3)
    p.add_argument("--output", default="clusters.csv")
    args = p.parse_args()
    df, X, scaler = load_data(args.data)
    X, mask = add_noise(X, args.noise, args.seed)
    # Ошибка считается в стандартизованном пространстве.
    algorithm = kmeans if args.algorithm == "kmeans" else kmedoids
    result = algorithm(X, args.k, restarts=args.restarts, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    assignments(df, X, scaler, result, mask).to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Средняя квадратичная ошибка: {result.error:.6f}")
    print(f"Целевая функция: {result.objective:.6f}; файл: {output}")


if __name__ == "__main__":
    main()
