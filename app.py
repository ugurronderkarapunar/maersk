"""Streamlit tahmin uygulaması: kullanıcı yalnızca girdileri doldurur, model tahmin eder."""
import datetime as dt
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
MODEL_PATH = os.path.join(BASE_DIR, "model", "model_bundle.joblib")

import ml_pipeline as mp  # noqa: E402  (ön işleme fonksiyonları, model dosyasıyla birlikte gerekir)


@st.cache_resource(show_spinner="Model yükleniyor...")
def load_bundle() -> dict:
    """Model dosyasını bir kez yükler ve oturumlar arasında önbellekte tutar."""
    return joblib.load(MODEL_PATH)


def is_date_input(schema: dict) -> bool:
    """Girdi bir tarih kolonu mu?"""
    return isinstance(schema["default"], (pd.Timestamp, dt.datetime, dt.date))


def make_widget(schema: dict):
    """Girdi tipine göre uygun bileşeni çizer ve değeri döndürür."""
    name = schema["name"]
    if schema["allows_missing"]:
        if st.checkbox("Bilinmiyor", key=f"nan_{name}", help=f"{name} boş bırakılacaksa işaretleyin"):
            return np.nan

    if schema["kind"] == "numeric":
        return float(st.number_input(
            name, value=float(schema["default"]),
            help=f"Eğitim verisindeki aralık: {schema['min']:.4g} – {schema['max']:.4g}",
            key=f"in_{name}"))

    if is_date_input(schema):
        picked = st.date_input(name, value=pd.Timestamp(schema["default"]).date(), key=f"in_{name}")
        return pd.Timestamp(picked)

    if schema["categories"]:
        return st.selectbox(name, options=schema["categories"], key=f"in_{name}")

    return st.text_input(name, key=f"in_{name}")


def render_result(result: dict) -> None:
    """Tahmini ve sınıf olasılıklarını gösterir."""
    st.subheader(f"Tahmin: {result['tahmin']}")
    for cls, p in sorted(result["olasiliklar"].items(), key=lambda kv: -kv[1]):
        st.write(f"**{cls}**: %{p * 100:.1f}")
        st.progress(float(p))
    if result.get("pozitif") is not None and result.get("esik") is not None:
        st.info(f"'{result['pozitif']}' olasılığı {result['esik']:.2f} eşiğinin üstündeyse "
                f"'{result['pozitif']}' tahmin edilir.")


def main() -> None:
    """Arayüzü çizer: girdi formu, tahmin ve sonuç."""
    st.set_page_config(page_title="Tahmin Uygulaması", page_icon="📦", layout="centered")
    if not os.path.exists(MODEL_PATH):
        st.error("Model dosyası bulunamadı: model/model_bundle.joblib")
        st.stop()

    bundle = load_bundle()
    meta = bundle["meta"]
    schema = {s["name"]: s for s in bundle["input_schema"]}
    inputs = bundle["required_inputs"]
    sel = meta["selection_metric"]
    test_score = meta["test_metrics"].get(sel, float("nan"))

    st.title(f"{bundle['target_col']} Tahmini")
    st.caption(f"Model: {meta['model_name']} · Test {sel}: {test_score:.3f}")
    st.write("Aşağıdaki bilgileri girin, ardından tahmini görün.")

    values = {}
    with st.form("tahmin_formu"):
        cols = st.columns(2)
        for i, name in enumerate(inputs):
            with cols[i % 2]:
                values[name] = make_widget(schema[name])
        submitted = st.form_submit_button("Tahmin et", type="primary")

    if submitted:
        result = mp.predict_one(bundle, values)
        render_result(result)

    st.divider()
    st.caption("Bu tahmin geçmiş verilere dayalı bir istatistiksel olasılıktır; tek başına karar "
               "vermek için kullanılmamalıdır. Girilen bilgiler kaydedilmez.")


if __name__ == "__main__":
    main()
