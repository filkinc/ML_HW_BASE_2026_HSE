import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Car price prediction", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pickle"
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


# ---------- загрузка модели и данных ----------
@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    return pd.read_csv(TRAIN_URL)


def to_float(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    number = series.astype(str).str.extract(r"(\d+\.?\d*)", expand=False)
    return pd.to_numeric(number, errors="coerce")


def preprocess(df_raw, artifact):
    df = df_raw.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = to_float(df[col])
    df["seats"] = to_float(df["seats"])
    for col, med in artifact["medians"].items():
        df[col] = df[col].fillna(med)
    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)
    return df[artifact["num_features"] + artifact["cat_features"]]


artifact = load_artifact()
model = artifact["model"]

st.title("Предсказание стоимости автомобиля")

tab_eda, tab_predict, tab_weights = st.tabs(["EDA", "Предсказание", "Веса модели"])

# ---------- EDA ----------
with tab_eda:
    df = load_train()
    df_num = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df_num[col] = to_float(df_num[col])

    st.subheader("Данные (train)")
    st.write(f"{df.shape[0]} строк, {df.shape[1]} столбцов")
    st.dataframe(df.head(20))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Распределение цены**")
        log_scale = st.checkbox("Логарифм цены", value=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        values = np.log1p(df["selling_price"]) if log_scale else df["selling_price"]
        sns.histplot(values, bins=50, ax=ax)
        ax.set_xlabel("log(1 + price)" if log_scale else "price")
        st.pyplot(fig)

    with col2:
        st.markdown("**Корреляции Пирсона**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(df_num.corr(numeric_only=True), annot=True, fmt=".2f",
                    cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig)

    st.markdown("**Цена против выбранного признака**")
    num_cols = ["year", "km_driven", "mileage", "engine", "max_power"]
    x_col = st.selectbox("Признак по оси X", num_cols, index=4)
    hue = st.selectbox("Цвет по категории", ["transmission", "fuel", "seller_type", "owner"])
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.scatterplot(data=df_num, x=x_col, y="selling_price", hue=hue, alpha=0.4, s=15, ax=ax)
    st.pyplot(fig)

    st.markdown("**Цена по категориям**")
    cat_col = st.selectbox("Категориальный признак", ["fuel", "seller_type", "transmission", "owner"])
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=df, x=cat_col, y="selling_price", ax=ax)
    ax.set_yscale("log")
    st.pyplot(fig)

# ---------- Предсказание ----------
with tab_predict:
    mode = st.radio("Как ввести данные?", ["Загрузить CSV", "Ввести вручную"], horizontal=True)

    if mode == "Загрузить CSV":
        st.write("CSV в формате исходного датасета (как `cars_test.csv`): "
                 "колонки year, km_driven, fuel, seller_type, transmission, owner, "
                 "mileage, engine, max_power, seats. Лишние колонки (name, torque, selling_price) игнорируются.")
        uploaded = st.file_uploader("CSV-файл", type="csv")
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            try:
                X = preprocess(df_in, artifact)
            except KeyError as e:
                st.error(f"В файле не хватает колонки: {e}")
            else:
                result = df_in.copy()
                result["predicted_price"] = model.predict(X).round(0)
                st.dataframe(result)
                st.download_button("Скачать предсказания", result.to_csv(index=False),
                                   "predictions.csv", "text/csv")
    else:
        cats = artifact["categories"]
        rng = artifact["num_ranges"]
        c1, c2, c3 = st.columns(3)
        with c1:
            year = st.number_input("Год выпуска", 1980, 2025, int(rng["year"]["50%"]))
            km_driven = st.number_input("Пробег, км", 0, 3_000_000, int(rng["km_driven"]["50%"]), step=1000)
            mileage = st.number_input("Расход, km/l", 0.0, 50.0, float(rng["mileage"]["50%"]))
        with c2:
            engine = st.number_input("Объём двигателя, CC", 500, 7000, int(rng["engine"]["50%"]))
            max_power = st.number_input("Мощность, bhp", 0.0, 600.0, float(rng["max_power"]["50%"]))
            seats = st.selectbox("Мест", cats["seats"], index=cats["seats"].index(5))
        with c3:
            fuel = st.selectbox("Топливо", cats["fuel"])
            seller_type = st.selectbox("Продавец", cats["seller_type"])
            transmission = st.selectbox("Коробка", cats["transmission"])
            owner = st.selectbox("Владелец", cats["owner"])

        obj = pd.DataFrame([{
            "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine,
            "max_power": max_power, "seats": seats, "fuel": fuel, "seller_type": seller_type,
            "transmission": transmission, "owner": owner,
        }])
        price = model.predict(preprocess(obj, artifact))[0]
        st.metric("Предсказанная цена", f"{price:,.0f}".replace(",", " "))
        if price < 0:
            st.warning("Линейная модель выдала отрицательную цену — объект далеко от обучающих данных.")

# ---------- Веса ----------
with tab_weights:
    names = model.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    coefs = pd.Series(model.named_steps["model"].coef_, index=names)
    top_n = st.slider("Сколько признаков показать", 5, len(coefs), len(coefs))
    shown = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:top_n].iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    ax.barh(shown.index, shown.values, color=np.where(shown.values > 0, "tab:green", "tab:red"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Вес (изменение цены на +1 std числового признака / при наличии категории)")
    st.pyplot(fig)
    st.caption("Числовые признаки стандартизованы, поэтому их веса сравнимы между собой. "
               "Веса категорий — сдвиг цены относительно базовой (выброшенной) категории.")
    st.dataframe(coefs.sort_values(key=np.abs, ascending=False).to_frame("coef"))
