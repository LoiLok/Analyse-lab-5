"""Формирование PDF по сохранённым результатам экспериментов."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak, Table, TableStyle

BASE = Path(__file__).resolve().parent
R = BASE / "results"
d = json.loads((R / "summary.json").read_text(encoding="utf8"))
for name, filename in [("TimesRU", "times.ttf"), ("TimesRU-Bold", "timesbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/" + filename))
pdfmetrics.registerFontFamily("TimesRU", normal="TimesRU", bold="TimesRU-Bold")
body = ParagraphStyle("body", fontName="TimesRU", fontSize=12, leading=16, spaceAfter=9)
head = ParagraphStyle("head", parent=body, fontName="TimesRU-Bold", fontSize=15, leading=19)
title = ParagraphStyle("title", parent=head, fontSize=17, leading=21, alignment=TA_CENTER)
caption = ParagraphStyle("caption", parent=body, fontSize=10, leading=12, alignment=TA_CENTER)


def p(text, style=body):
    return Paragraph(text, style)


def footer(c, doc):
    c.setFont("TimesRU", 10)
    c.drawCentredString(A4[0] / 2, 1.1 * cm, str(doc.page))


def main():
    story = [
        p("Лабораторная работа 5", title), p("Разделительная кластеризация", title),
        p("Основы интеллектуального анализа данных", caption),
        p("Формулировка задания", head),
        p("Реализовать k-Means и k-Medoids для заданного числа кластеров. Вывести координаты объектов, номера кластеров и ошибку. Провести эксперименты на customers при k от 3 до 9 и долях шума 1%, 3%, 5% и 10%. Построить диаграммы кластеров и зависимости ошибки от k."),
        p("Данные", head),
        p('Использовано 850 записей о клиентах банка. В <link href="./" color="#205680">каталоге работы</link> находятся <link href="customers.csv" color="#205680">данные</link>, <link href="clustering.py" color="#205680">алгоритмы</link> и <link href="experiments.py" color="#205680">эксперименты</link>. Описание полей приведено в custmers.txt.'),
        p("Для расстояний взяты Age, YearsEmployed, Income, CardDebt, OtherDebt и DebtIncomeRatio. Каждый признак стандартизован по среднему и стандартному отклонению чистых данных. Row и CustomerId служат идентификаторами. Education и Defaulted исключены как категориальные поля, у Defaulted также есть пропуски."),
        p("Метод", head),
        p("k-Means чередует назначение точек ближайшему центру и пересчёт средних. Итерационный k-Medoids выбирает в каждом кластере наблюдение с минимальной суммой евклидовых расстояний до остальных. Для обоих методов выполнено три запуска с инициализацией k-Means++ и seed 42."),
        p("Общая ошибка E равна среднему квадрату расстояния точки до назначенного центра в стандартизованном пространстве. k-Means минимизирует сумму квадратов, k-Medoids — сумму расстояний. Для шума выбранным объектам изменяется одна случайная координата на 2–4 стандартных отклонения со случайным знаком."),
        PageBreak(),
        p("Зависимость ошибки от k", head),
        p("Для каждого k проверены чистые данные и четыре уровня шума. При одном seed зашумлённые подмножества вложены друг в друга. Оба алгоритма получают одинаковые данные."),
        Image(str(R / "error.png"), width=16*cm, height=16*cm*4.5/11),
        p("Рисунок 1. Средняя квадратичная ошибка при разных k и долях шума.", caption),
    ]
    # Таблица показывает значения при k=4 для обоих методов.
    rows = {(r["algorithm"], r["noise"], r["k"]): r for r in d["rows"]}
    table_rows = [["Шум", "k-Means", "k-Medoids"]]
    for noise in [0, .01, .03, .05, .10]:
        values = [rows[(a, noise, 4)]["error"] for a in ("kmeans", "kmedoids")]
        table_rows.append([f"{noise:.0%}"] + [f"{v:.3f}".replace(".", ",") for v in values])
    table = Table(table_rows, colWidths=[4*cm, 5*cm, 5*cm], hAlign="LEFT")
    table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"TimesRU"),
        ("FONTSIZE",(0,0),(-1,-1),11),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e6eef7")),
        ("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor("#205680")),
        ("BOTTOMPADDING",(0,0),(-1,-1),5)]))
    story += [p("Ошибка при k=4", head), table,
        p("При росте k ошибка в целом снижается. Шум повышает ошибку при k=4 у обоих методов. Небольшие отклонения от монотонности возможны из-за локального решения и различия целевых функций."),
        PageBreak(),
        p("Визуализация кластеров", head),
        p("Для отображения шести признаков использована проекция PCA на две компоненты, обученная на чистых данных. Кластеризация выполнялась в полном пространстве признаков."),
        Image(str(R / "scatter.png"), width=16*cm, height=12.8*cm),
        p("Рисунок 2. Кластеры при k=4. Цвет обозначает кластер, крестики — зашумлённые объекты, белые метки — центры.", caption),
        p("После добавления шума границы групп и положения центров меняются. Номера кластеров назначаются независимо для каждого запуска, поэтому одинаковый цвет на разных панелях не гарантирует совпадения групп."),
        p("Вывод", head),
        p("Оба метода разделили данные на заданное число групп. k-Means дал меньшую квадратичную ошибку при k=4 на всех проверенных уровнях шума. Для оценки устойчивости к другим реализациям шума нужны повторные эксперименты.")]
    doc = SimpleDocTemplate(str(BASE / "Отчёт 5.pdf"), pagesize=A4,
        leftMargin=2.2*cm, rightMargin=2.2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    main()
