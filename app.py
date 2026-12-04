"""Modern ve mobil uyumlu Streamlit tahmin uygulaması."""
import base64
import html
import os
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import ml_pipeline as mp  # noqa: E402  (ön işleme fonksiyonları, model dosyasıyla birlikte gerekir)

MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "model", "model_bundle.joblib"),
    os.path.join(BASE_DIR, "model_bundle.joblib"),
]
BACKGROUND_CANDIDATES = [os.path.join(BASE_DIR, "assets", name)
                         for name in ("background.jpg", "background.webp", "background.png")]
METRIC_LABELS = {
    "accuracy": "Doğruluk",
    "precision": "Precision (isabet)",
    "recall": "Recall (yakalama)",
    "f1": "F1 skoru",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}
RADIO_MAX_OPTIONS = 4  # Bu sayıdan az seçenek varsa yatay düğmeler, fazlaysa açılır liste

STYLE = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.stApp {
  background: __BG__;
  background-size: cover;
  background-position: center;
  background-attachment: fixed;
  color: #e2e8f0;
}
.block-container { max-width: 980px; padding-top: 2rem; }
label, p, h1, h2, h3, h4 { color: #e2e8f0; }
.hero {
  padding: 1.4rem 1.6rem; border-radius: 20px; margin-bottom: 1rem;
  background: rgba(15, 23, 42, 0.55); border: 1px solid rgba(255, 255, 255, 0.12);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
.hero h1 { margin: 0.4rem 0 0.2rem; font-size: 2.2rem; font-weight: 800; color: #ffffff; }
.hero p { margin: 0; color: #cbd5e1; }
.badge {
  display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.05em;
  text-transform: uppercase; color: #0f172a; background: #5eead4;
  padding: 0.25rem 0.6rem; border-radius: 999px;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(15, 23, 42, 0.6); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  border-radius: 18px !important; border: 1px solid rgba(255, 255, 255, 0.1) !important;
}
.result {
  border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 0.8rem; color: #ffffff;
  border: 1px solid rgba(255, 255, 255, 0.15);
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.35), rgba(15, 23, 42, 0.6));
}
.result.risk {
  background: linear-gradient(135deg, rgba(239, 68, 68, 0.45), rgba(15, 23, 42, 0.6));
}
.result .sub { color: #e2e8f0; font-size: 0.9rem; }
.result .label { font-size: 1.8rem; font-weight: 800; margin: 0.2rem 0; }
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
.stTabs [data-baseweb="tab"] {
  background: rgba(15, 23, 42, 0.45); border-radius: 12px 12px 0 0; padding: 0.5rem 1rem;
}
.stButton > button { border-radius: 12px; font-weight: 600; }
.foot { color: #94a3b8; font-size: 0.8rem; text-align: center; margin-top: 2rem; }
@media (max-width: 768px) {
  .stApp { background-attachment: scroll; }
  .block-container { padding: 1rem 0.8rem 3rem; }
  .hero { padding: 1rem; }
  .hero h1 { font-size: 1.6rem; }
  input, textarea { font-size: 16px !important; }
}
"""


def find_model_path():
    """Model dosyasını model/ klasöründe veya repo kökünde arar."""
    return next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)


@st.cache_resource(show_spinner="Model yükleniyor...")
def load_bundle(path: str) -> dict:
    """Model dosyasını bir kez yükler ve önbellekte tutar."""
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def background_css() -> str:
    """Arka plan fotoğrafını gömülü CSS değerine çevirir; fotoğraf yoksa gradyan kullanır."""
    path = next((p for p in BACKGROUND_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        return "linear-gradient(135deg, #0b1d3a 0%, #13315c 55%, #0e7490 100%)"
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = {"jpg": "image/jpeg", "webp": "image/webp", "png": "image/png"}[ext]
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    return (f"linear-gradient(rgba(2, 6, 23, 0.72), rgba(2, 6, 23, 0.9)), "
            f"url('data:{mime};base64,{encoded}')")


def inject_style() -> None:
    """Sayfa stilini uygular."""
    st.markdown(f"<style>{STYLE.replace('__BG__', background_css())}</style>", unsafe_allow_html=True)


def default_of(s: dict):
    """Girdinin varsayılan değerini döndürür; sayısallar aralığın içine sıkıştırılır."""
    if s["kind"] == "numeric":
        lo, hi = float(s["min"]), float(s["max"])
        d = float(s["default"]) if s["default"] is not None else lo
        return min(max(d, lo), hi)
    return s["default"]


def reset_inputs(schema_list: list) -> None:
    """Tüm girdileri eğitim varsayılanlarına döndürür (düğmenin callback'i)."""
    for s in schema_list:
        st.session_state[f"in_{s['name']}"] = default_of(s)
        st.session_state[f"nan_{s['name']}"] = False


def render_input(s: dict):
    """Girdi tipine göre bileşeni çizer ve değeri döndürür. 'Bilinmiyor' seçilirse NaN döner."""
    name = s["name"]
    label = name.replace("_", " ")
    key = f"in_{name}"
    missing = False
    if s["allows_missing"]:
        missing = st.toggle("Bu bilgi bilinmiyor", key=f"nan_{name}")

    st.session_state.setdefault(key, default_of(s))

    if s["kind"] == "numeric":
        lo, hi = float(s["min"]), float(s["max"])
        if hi > lo:
            value = st.slider(label, min_value=lo, max_value=hi, step=(hi - lo) / 200, key=key,
                              disabled=missing, help=f"Eğitim verisindeki aralık: {lo:.4g} – {hi:.4g}")
        else:
            value = st.number_input(label, key=key, disabled=missing)
        return np.nan if missing else float(value)

    cats = s["categories"]
    if not cats:
        value = st.text_input(label, key=key, disabled=missing)
        return np.nan if missing else value
    if len(cats) <= RADIO_MAX_OPTIONS:
        value = st.radio(label, cats, key=key, horizontal=True, disabled=missing)
    else:
        value = st.selectbox(label, cats, key=key, disabled=missing)
    return np.nan if missing else value


def prob_chart(probs: dict):
    """Sınıf olasılıklarını yatay çubuk grafik olarak çizer."""
    df = pd.DataFrame({"sinif": list(probs.keys()),
                       "olasilik": [float(v) for v in probs.values()]})
    return (alt.Chart(df)
            .mark_bar(cornerRadiusEnd=8)
            .encode(
                x=alt.X("olasilik:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format=".0%", title=None)),
                y=alt.Y("sinif:N", sort=None, title=None),
                color=alt.Color("sinif:N", legend=None),
                tooltip=[alt.Tooltip("sinif:N", title="Sınıf"),
                         alt.Tooltip("olasilik:Q", title="Olasılık", format=".1%")],
            )
            .properties(height=110, width="container")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#e2e8f0", gridColor="rgba(255,255,255,0.08)",
                            domainColor="rgba(255,255,255,0.2)", labelFontSize=13)
            .configure(background="transparent"))


def render_result(slot, res: dict) -> None:
    """Tahmin kartını, olasılık çubuğunu ve grafiği gösterir."""
    pos = res["pozitif"]
    at_risk = pos is not None and res["tahmin"] == pos
    box_class = "result risk" if at_risk else "result"
    if pos is None:
        sub = "Model en olası sınıfı seçti."
    elif at_risk:
        sub = "Eşik aşıldı: dikkat edilmesi önerilir."
    else:
        sub = "Eşik altında kaldı."
    with slot:
        st.markdown(
            f"<div class='{box_class}'><div class='sub'>Tahmin</div>"
            f"<div class='label'>{html.escape(str(res['tahmin']))}</div>"
            f"<div class='sub'>{sub}</div></div>",
            unsafe_allow_html=True)
        if pos is not None:
            p = float(res["olasiliklar"][pos])
            st.progress(min(max(p, 0.0), 1.0),
                        text=f"{pos} olasılığı: %{p * 100:.1f} · karar eşiği: %{res['esik'] * 100:.0f}")
        st.altair_chart(prob_chart(res["olasiliklar"]), use_container_width=True)


def main() -> None:
    """Arayüzü çizer: tahmin, model bilgisi ve açıklama sekmeleri."""
    st.set_page_config(page_title="Gecikme Riski Tahmini", page_icon="🚢", layout="centered")
    inject_style()

    path = find_model_path()
    if path is None:
        st.error("Model dosyası bulunamadı. `model_bundle.joblib` dosyasını repo kökünde "
                 "veya `model/` klasöründe arayın.")
        st.stop()

    bundle = load_bundle(path)
    meta = bundle["meta"]
    inputs = bundle["required_inputs"]
    schema = {s["name"]: s for s in bundle["input_schema"]}
    input_schema = [schema[n] for n in inputs]

    st.markdown(
        "<div class='hero'><span class='badge'>Canlı tahmin</span>"
        f"<h1>{html.escape(str(bundle['target_col']))} Tahmini</h1>"
        f"<p>{len(inputs)} bilgi girin, sonuç anında güncellensin.</p></div>",
        unsafe_allow_html=True)

    tab_predict, tab_model, tab_about = st.tabs(["🔮 Tahmin", "📊 Model", "ℹ️ Nasıl çalışır"])

    with tab_predict:
        slot = st.container()
        with st.container(border=True):
            st.subheader("Bilgileri girin")
            st.caption("Değerleri değiştirdikçe tahmin otomatik güncellenir.")
            values = {}
            cols = st.columns(2)
            for i, s in enumerate(input_schema):
                with cols[i % 2]:
                    values[s["name"]] = render_input(s)
            st.button("↺ Varsayılana dön", on_click=reset_inputs, args=(input_schema,))

        try:
            res = mp.predict_one(bundle, values)
        except Exception as exc:  # kullanıcıya göster, uygulama çökmesin
            slot.error(f"Tahmin hesaplanamadı: {exc}")
        else:
            render_result(slot, res)

    with tab_model:
        tm = meta.get("test_metrics", {})
        st.subheader(f"Model: {meta.get('model_name', '-')}")
        cols = st.columns(3)
        for i, (key, label) in enumerate(METRIC_LABELS.items()):
            if key in tm:
                cols[i % 3].metric(label, f"{tm[key]:.2f}")
        cv = meta.get("cv_score")
        cv_text = f"{cv:.3f}" if isinstance(cv, (int, float)) else "-"
        st.write(f"Seçim metriği: **{meta.get('selection_metric', '-')}** · "
                 f"Çapraz doğrulama skoru: **{cv_text}** · "
                 f"Kullanılan bilgi sayısı: **{len(inputs)}**")
        st.caption("Test metrikleri, modelin eğitimde hiç görmediği verilerdeki performansını gösterir.")

    with tab_about:
        st.subheader("Nasıl çalışır?")
        st.markdown(
            "- Girdiğiniz bilgiler, model eğitilirken kullanılan aynı adımlardan geçer.\n"
            "- Model, bu bilgilere göre riskli olma olasılığını hesaplar.\n"
            "- Olasılık, karar eşiğini aşarsa sonuç riskli olarak gösterilir.\n"
            "- Bilinmeyen bir bilgi için 'bilinmiyor' seçeneğini işaretleyebilirsiniz.\n"
            "- Girdiğiniz bilgiler kaydedilmez.")

    st.markdown(
        "<div class='foot'>Bu tahmin geçmiş verilere dayalı istatistiksel bir olasılıktır. "
        "Tek başına karar vermek için kullanılmamalıdır.</div>",
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
