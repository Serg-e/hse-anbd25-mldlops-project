from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

EXAMPLES = Path(__file__).parent / "examples" / "streamlit"
BASELINE = "Базовая"
CURRENT = "Новая"
COLORS = alt.Color(
    "Выборка:N",
    scale=alt.Scale(domain=[BASELINE, CURRENT], range=["#3a8cba", "#dc8743"]),
    legend=alt.Legend(orient="bottom", title=None),
)
PRICE_AXIS = alt.Axis(tickCount=5, format="d", labelPadding=5, titlePadding=9)
SHARE_AXIS = alt.Axis(tickCount=5, format=".0%", labelPadding=5, titlePadding=9)


def read_predictions(source):
    try:
        table = pd.read_csv(source)
    except pd.errors.EmptyDataError as error:
        raise ValueError("CSV пуст.") from error
    except (pd.errors.ParserError, UnicodeError) as error:
        raise ValueError("Не удалось прочитать CSV. Проверьте формат и кодировку UTF-8.") from error

    if "prediction" not in table:
        raise ValueError("В CSV нужна колонка prediction.")
    values = pd.to_numeric(table["prediction"], errors="coerce")
    valid = values[np.isfinite(values)]
    if valid.empty:
        raise ValueError("В колонке prediction нет числовых значений.")
    return valid, len(values) - len(valid)


def summarize(samples):
    return pd.DataFrame([
        {
            "Выборка": name,
            "Объектов": len(values),
            "Среднее": values.mean(),
            "Медиана": values.median(),
            "10-й процентиль": values.quantile(0.10),
            "90-й процентиль": values.quantile(0.90),
        }
        for name, values in samples.items()
    ]).round(2)


def histogram(samples):
    edges = np.histogram_bin_edges(np.concatenate(list(samples.values())), bins=24)
    widths = np.diff(edges)
    bins = []
    for position, (name, values) in enumerate(samples.items()):
        counts, _ = np.histogram(values, bins=edges)
        left = edges[:-1] + widths * (0.04 + 0.5 * position)
        bins.append(pd.DataFrame({
            "Выборка": name,
            "От": edges[:-1],
            "До": edges[1:],
            "Левая граница": left,
            "Правая граница": left + widths * 0.43,
            "Доля": counts / len(values),
        }))

    return (
        alt.Chart(pd.concat(bins, ignore_index=True))
        .mark_rect()
        .encode(
            x=alt.X(
                "Левая граница:Q", title="Прогноз цены",
                axis=PRICE_AXIS, scale=alt.Scale(zero=False),
            ),
            x2=alt.X2("Правая граница:Q"),
            y=alt.Y("Доля:Q", title="Доля объектов", axis=SHARE_AXIS, stack=None),
            y2=alt.Y2Datum(0),
            color=COLORS,
            tooltip=[
                alt.Tooltip("Выборка:N"),
                alt.Tooltip("От:Q", format=".2f"),
                alt.Tooltip("До:Q", format=".2f"),
                alt.Tooltip("Доля:Q", format=".1%"),
            ],
        )
        .properties(height=360)
        .configure_view(stroke=None)
    )


def cumulative_distribution(samples):
    curves = []
    for name, values in samples.items():
        prices, counts = np.unique(values, return_counts=True)
        fractions = counts.cumsum() / len(values)
        indices = np.linspace(0, len(prices) - 1, min(len(prices), 500), dtype=int)
        curves.append(pd.DataFrame({
            "Выборка": name,
            "Прогноз": np.r_[prices[0], prices[indices]],
            "Накопленная доля": np.r_[0.0, fractions[indices]],
        }))

    return (
        alt.Chart(pd.concat(curves, ignore_index=True))
        .mark_line(interpolate="step-after", strokeWidth=2.5)
        .encode(
            x=alt.X("Прогноз:Q", title="Прогноз цены", axis=PRICE_AXIS, scale=alt.Scale(zero=False)),
            y=alt.Y(
                "Накопленная доля:Q", title="Доля объектов",
                axis=SHARE_AXIS, scale=alt.Scale(domain=[0, 1]),
            ),
            order=alt.Order("Накопленная доля:Q"),
            color=COLORS,
            strokeDash=alt.StrokeDash(
                "Выборка:N", scale=alt.Scale(domain=[BASELINE, CURRENT], range=[[1, 0], [5, 3]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Выборка:N"),
                alt.Tooltip("Прогноз:Q", format=".2f"),
                alt.Tooltip("Накопленная доля:Q", format=".1%"),
            ],
        )
        .properties(height=360)
        .configure_view(stroke=None)
    )


def main():
    st.set_page_config(page_title="Сравнение прогнозов Airbnb", layout="wide")
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] { max-width: 1150px; padding-top: 3.25rem; }
        </style>
    """)
    st.title("Сравнение прогнозов Airbnb")

    source = st.radio("Источник данных", ("Пример из проекта", "Свои CSV"), horizontal=True)
    if source == "Пример из проекта":
        st.caption("Базовая выборка — снимок от 21 марта 2026 года, новая — от 17 сентября 2026 года.")
        files = {BASELINE: EXAMPLES / "baseline.csv", CURRENT: EXAMPLES / "current.csv"}
    else:
        st.caption("В каждом файле нужна колонка prediction с прогнозом цены.")
        left, right = st.columns(2)
        files = {
            BASELINE: left.file_uploader("Базовая выборка", type="csv", key="baseline"),
            CURRENT: right.file_uploader("Новая выборка", type="csv", key="current"),
        }
        if any(file is None for file in files.values()):
            return

    samples = {}
    for name, file in files.items():
        try:
            values, excluded = read_predictions(file)
        except ValueError as error:
            st.error(f"{name} выборка. {error}")
            return
        samples[name] = values
        if excluded:
            st.warning(f"{name} выборка. Строк с пустым или некорректным прогнозом пропущено: {excluded}.")

    st.subheader("Статистика")
    st.dataframe(summarize(samples), hide_index=True, width="stretch")

    st.subheader("Распределение прогнозов")
    st.altair_chart(histogram(samples), width="stretch")

    st.subheader("Накопленная доля")
    st.altair_chart(cumulative_distribution(samples), width="stretch")


if __name__ == "__main__":
    main()
