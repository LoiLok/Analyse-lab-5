# Лабораторная работа 5. Разделительная кластеризация

## Файлы

- clustering.py — k-Means и итерационный k-Medoids.
- data.py — стандартизация, добавление шума и сохранение координат.
- main.py — запуск кластеризации из командной строки.
- experiments.py — эксперименты по k и доле шума, графики.
- customers.csv, custmers.txt — данные и описание из задания.
- results/ — метрики, диаграммы и примеры назначений.
- report.py, Отчёт 5.pdf — создание и готовая версия отчёта.

## Запуск

Из папки работы, Python 3.10 или новее.

    python -m pip install -r requirements.txt
    python main.py --algorithm kmeans --k 4
    python main.py --algorithm kmedoids --k 5 --noise 0.10 --output results/custom.csv
    python experiments.py
    python -m unittest test_clustering.py
    python report.py

Параметр --noise задаёт долю объектов от 0 до 1. По умолчанию результат записывается в clusters.csv. Координаты в CSV возвращены к исходным единицам, ошибка вычисляется в стандартизованном пространстве.

В экспериментах проверены k от 3 до 9 и доли шума 0%, 1%, 3%, 5%, 10%. Для report.py нужны шрифты Times New Roman из C:/Windows/Fonts.
