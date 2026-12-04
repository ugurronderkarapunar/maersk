"""Streamlit tahmin uygulaması: tahmin, analiz, toplu senaryo, geçmiş ve model bilgisi."""
import base64
import datetime as dt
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

import ml_pipeline as mp  # noqa: E402

MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "model", "model_bundle.joblib"),
    os.path.join(BASE_DIR, "model_bundle.joblib"),
]
BACKGROUND_CANDIDATES = [os.path.join(BASE_DIR, "assets", name)
                         for name in ("background.jpg", "background.webp", "background.png")]
METRIC_LABELS = {
    "accuracy": "Doğruluk", "precision": "Precision (isabet)", "recall": "Recall (yakalama)",
    "f1": "F1 skoru", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
}
RADIO_MAX_OPTIONS = 4
HISTORY_LIMIT = 10
SENS_POINTS = 25
EFFECT_TOP_N = 6
BATCH_MAX_ROWS = 200
FALLBACK_THRESHOLD = 0.5

STYLE = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.stApp {
  background: __BG__; background-size: cover; background-position: center;
  background-attachment: fixed; color: #e2e8f0;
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
.result.risk { background: linear-gradient(135deg, rgba(239, 68, 68, 0.45), rgba(15, 23, 42, 0.6)); }
.result .sub { color: #e2e8f0; font-size: 0.9rem; }
.result .label { font-size: 1.8rem; font-weight: 800; margin: 0.2rem 0; }
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; overflow-x: auto; }
.stTabs [data-baseweb="tab"] {
  background: rgba(15, 23, 42, 0.45); border-radius: 12px 12px 0 0; padding: 0.5rem 1rem;
}
.stButton > button { border-radius: 12px; font-weight: 600; }
button:focus-visible, [role="tab"]:focus-visible { outline: 3px solid #5eead4 !important; outline-offset: 2px; }
.foot { color: #94a3b8; font-size: 0.8rem; text-align: center; margin-top: 2rem; }
@media (max-width: 768px) {
  .stApp { background-attachment: scroll; }
  .block-container { padding: 1rem 0.8rem 3rem; }
  .hero { padding: 1rem; }
  .hero h1 { font-size: 1.6rem; }
  input, textarea { font-size: 16px !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; }
}
"""


# ---------------------------------------------------------------------
# Yükleme ve stil
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# Girdi yardımcıları
# ---------------------------------------------------------------------
def default_of(s: dict):
    """Girdinin varsayılan değeri; sayısallar aralığın içine sıkıştırılır."""
    if s["kind"] == "numeric":
        lo, hi = float(s["min"]), float(s["max"])
        d = float(s["default"]) if s["default"] is not None else lo
        return min(max(d, lo), hi)
    return s["default"]


def reset_inputs(schema_list: list) -> None:
    """Tüm girdileri eğitim varsayılanlarına döndürür (düğme callback'i)."""
    for s in schema_list:
        st.session_state[f"in_{s['name']}"] = default_of(s)
        st.session_state[f"nan_{s['name']}"] = False


def render_input(s: dict):
    """Girdi tipine göre bileşeni çizer. 'Bilinmiyor' seçilirse NaN döner."""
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


def collect_inputs(required: list[dict]) -> dict:
    """Gerekli tüm girdilerin değerlerini toplar."""
    cols = st.columns(2)
    values = {}
    for i, s in enumerate(required):
        with cols[i % 2]:
            values[s["name"]] = render_input(s)
    return values


def threshold_control(bundle: dict):
    """İkili problemde karar eşiğini gelişmiş bölümde sunar. Çok sınıflıda None döner."""
    if bundle["problem_type"] != "binary":
        return None
    default = float(bundle.get("threshold") or FALLBACK_THRESHOLD)
    st.session_state.setdefault("thr", default)
    with st.expander("Gelişmiş: karar eşiği"):
        st.slider("Karar eşiği", 0.01, 0.99, step=0.01, key="thr",
                  help="Pozitif sınıf olasılığı bu değerin üstündeyse o sınıf tahmin edilir. "
                       "Düşürmek yakalamayı artırır, yanlış alarmı da artırır.")
        st.button("Modelin önerdiği eşiğe dön", key="thr_reset",
                  on_click=lambda: st.session_state.update({"thr": default}))
    return float(st.session_state["thr"])


def fmt_value(v) -> str:
    """Girdi değerini tablolarda okunur biçimde gösterir."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return "bilinmiyor"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def clean_value(v, s: dict):
    """Tablo hücresini model girdisine çevirir: boş → NaN, sayısal → float."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return np.nan
    if s["kind"] == "numeric":
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    return v


# ---------------------------------------------------------------------
# Grafik yardımcıları
# ---------------------------------------------------------------------
def style_chart(chart, height: int):
    """Grafikleri koyu temaya uyarlar ve genişliği kapsayıcıya göre ayarlar."""
    return (chart.properties(width="container", height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#e2e8f0", titleColor="#e2e8f0",
                            gridColor="rgba(255,255,255,0.08)", domainColor="rgba(255,255,255,0.2)",
                            labelFontSize=13, titleFontSize=13)
            .configure_legend(labelColor="#e2e8f0", titleColor="#e2e8f0")
            .configure(background="transparent"))


def prob_chart(probs: dict):
    """Sınıf olasılıklarını yatay çubuk grafik olarak çizer."""
    df = pd.DataFrame({"sinif": list(probs.keys()), "olasilik": [float(v) for v in probs.values()]})
    chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=8)
             .encode(x=alt.X("olasilik:Q", scale=alt.Scale(domain=[0, 1]),
                             axis=alt.Axis(format=".0%", title=None)),
                     y=alt.Y("sinif:N", sort=None, title=None),
                     color=alt.Color("sinif:N", legend=None),
                     tooltip=[alt.Tooltip("sinif:N", title="Sınıf"),
                              alt.Tooltip("olasilik:Q", title="Olasılık", format=".1%")]))
    return style_chart(chart, 110)


def effect_chart(df: pd.DataFrame):
    """Her değişkenin tahmini ne kadar değiştirdiğini gösterir (kırmızı: artırır, yeşil: azaltır)."""
    chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=6)
             .encode(x=alt.X("etki:Q", title="Olasılık değişimi (puan)"),
                     y=alt.Y("degisken:N", sort="-x", title=None),
                     color=alt.condition(alt.datum.etki >= 0, alt.value("#f87171"), alt.value("#5eead4")),
                     tooltip=[alt.Tooltip("degisken:N", title="Değişken"),
                              alt.Tooltip("etki:Q", title="Puan", format=".1f")]))
    return style_chart(chart, 50 + 34 * len(df))


def sens_chart(df: pd.DataFrame, numeric: bool, threshold, x_title: str):
    """Tek değişkenin tahmin üzerindeki etkisini çizer; ikili problemde eşik çizgisi de eklenir."""
    y = alt.Y("skor:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%", title="Olasılık"))
    if numeric:
        base = (alt.Chart(df).mark_line(point=True, color="#5eead4")
                .encode(x=alt.X("x:Q", title=x_title), y=y,
                        tooltip=[alt.Tooltip("x:Q", title=x_title, format=".4g"),
                                 alt.Tooltip("skor:Q", title="Olasılık", format=".1%"),
                                 alt.Tooltip("tahmin:N", title="Tahmin")]))
    else:
        base = (alt.Chart(df).mark_bar(cornerRadiusEnd=6, color="#5eead4")
                .encode(x=alt.X("x:N", title=x_title, sort=None), y=y,
                        tooltip=[alt.Tooltip("x:N", title=x_title),
                                 alt.Tooltip("skor:Q", title="Olasılık", format=".1%"),
                                 alt.Tooltip("tahmin:N", title="Tahmin")]))
    layers = [base]
    if threshold is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [threshold]}))
                      .mark_rule(color="#f87171", strokeDash=[6, 4]).encode(y="y:Q"))
    return style_chart(alt.layer(*layers), 280)


# ---------------------------------------------------------------------
# Sonuç ve geçmiş
# ---------------------------------------------------------------------
def render_result(slot, res: dict, threshold) -> None:
    """Tahmin kartı, olasılık çubuğu ve grafik. Renk tek başına anlam taşımaz: ikon ve metin de var."""
    pos = res["pozitif"]
    at_risk = pos is not None and res["tahmin"] == pos
    if pos is None:
        icon, title, sub, box = "🔎", res["tahmin"], "Model en olası sınıfı seçti.", "result"
    elif at_risk:
        icon, title, sub, box = "⚠️", "Riskli", "Eşik aşıldı: dikkat edilmesi önerilir.", "result risk"
    else:
        icon, title, sub, box = "✅", "Düşük risk", "Eşik altında kaldı.", "result"
    with slot:
        st.markdown(
            f"<div class='{box}' role='status' aria-live='polite'>"
            f"<div class='sub'>{icon} Tahmin · {html.escape(str(res['tahmin']))}</div>"
            f"<div class='label'>{html.escape(title)}</div>"
            f"<div class='sub'>{sub}</div></div>",
            unsafe_allow_html=True)
        if pos is not None:
            p = float(res["skor"])
            st.progress(min(max(p, 0.0), 1.0),
                        text=f"{pos} olasılığı: %{p * 100:.1f} · karar eşiği: %{threshold * 100:.0f}")
        st.altair_chart(prob_chart(res["olasiliklar"]), use_container_width=True)


def add_history(values: dict, res: dict, required: list[dict]) -> None:
    """Tahmini oturum geçmişine ekler; en fazla HISTORY_LIMIT kayıt tutulur."""
    names = {s["name"]: s["name"].replace("_", " ") for s in required}
    entry = {
        "Zaman": dt.datetime.now().strftime("%H:%M:%S"),
        "Tahmin": res["tahmin"],
        "Olasılık (%)": round(res["skor"] * 100, 1) if res["pozitif"] else None,
        "Girdiler": "; ".join(f"{names[k]}={fmt_value(v)}" for k, v in values.items() if k in names),
    }
    hist = st.session_state["history"]
    hist.append(entry)
    del hist[:-HISTORY_LIMIT]


# ---------------------------------------------------------------------
# Sekmeler
# ---------------------------------------------------------------------
def predict_tab(bundle: dict, required: list[dict], thr) -> dict:
    """Tahmin sekmesi: girdiler, doğrulama, sonuç ve geçmişe ekleme. Girdi değerlerini döndürür."""
    slot = st.container()
    with st.container(border=True):
        st.subheader("Bilgileri girin")
        st.caption("Değerleri değiştirdikçe tahmin otomatik güncellenir.")
        values = collect_inputs(required)
        st.button("↺ Varsayılana dön", on_click=reset_inputs, args=(required,), key="reset_in")

    errors, warnings = mp.validate_inputs(bundle, values)
    with slot:
        for e in errors:
            st.error(e)
        if errors:
            return values
        for w_ in warnings:
            st.warning(w_)
        try:
            res = mp.predict_one(bundle, values, thr)
        except Exception as exc:
            st.error(f"Tahmin hesaplanamadı: {exc}")
            return values
        render_result(slot, res, thr if thr is not None else res["esik"] or 0.5)
        if st.button("➕ Geçmişe ekle", key="save_pred"):
            add_history(values, res, required)
            st.toast("Geçmişe eklendi")
    return values


def analysis_tab(bundle: dict, required: list[dict], values: dict, thr) -> None:
    """Analiz sekmesi: etki analizi ve duyarlılık analizi."""
    st.subheader("Etki analizi")
    st.caption("Her değişkeni tek tek eğitim varsayılanına çektiğinizde olasılığın ne kadar değiştiğini gösterir.")
    base_res, eff = effect_table(bundle, values, thr, required)
    st.write(f"Mevcut olasılık: **%{base_res['skor'] * 100:.1f}**")
    top = eff.reindex(eff["etki"].abs().sort_values(ascending=False).index).head(EFFECT_TOP_N)
    st.altair_chart(effect_chart(top), use_container_width=True)
    st.caption("Kırmızı: bu değişken olasılığı artırıyor. Yeşil: azaltıyor. "
               "Bu, tek tek yapılan yaklaşık bir karşılaştırmadır; değişkenler birlikte etkileşebilir.")

    st.subheader("Duyarlılık analizi")
    chosen = st.selectbox("Değişken", [s["name"] for s in required],
                          format_func=lambda n: n.replace("_", " "), key="sens_var")
    s = next(x for x in required if x["name"] == chosen)
    df = sensitivity_frame(bundle, values, s, thr)
    numeric = s["kind"] == "numeric"
    st.altair_chart(sens_chart(df, numeric, thr if bundle["problem_type"] == "binary" else None,
                               chosen.replace("_", " ")), use_container_width=True)
    st.caption("Diğer girdileriniz sabit tutulur; yalnızca seçilen değişken değiştirilir.")


def effect_table(bundle: dict, values: dict, thr, required: list[dict]):
    """Her değişkeni varsayılana çekince skorun değişimini hesaplar (tek seferde, toplu tahmin ile)."""
    rows = [values]
    for s in required:
        alt_values = dict(values)
        alt_values[s["name"]] = default_of(s)
        rows.append(alt_values)
    results = mp.predict_many(bundle, rows, thr)
    base = results[0]
    data = [{"degisken": s["name"].replace("_", " "), "etki": (base["skor"] - r["skor"]) * 100}
            for s, r in zip(required, results[1:])]
    return base, pd.DataFrame(data)


def sensitivity_frame(bundle: dict, values: dict, s: dict, thr) -> pd.DataFrame:
    """Seçilen değişkenin aldığı değerlere göre skor tablosu."""
    if s["kind"] == "numeric":
        grid = np.linspace(float(s["min"]), float(s["max"]), SENS_POINTS)
        xs = [float(g) for g in grid]
    else:
        xs = [str(c) for c in s["categories"]][:50]
    rows = [{**values, s["name"]: x} for x in xs]
    results = mp.predict_many(bundle, rows, thr)
    return pd.DataFrame({"x": xs,
                         "skor": [r["skor"] for r in results],
                         "tahmin": [r["tahmin"] for r in results]})


def run_batch(bundle: dict, required: list[dict], edited: pd.DataFrame, thr) -> dict:
    """Toplu tablo için tahmin üretir; hatalı satırları atlar ve raporlar."""
    if len(edited) > BATCH_MAX_ROWS:
        return {"error": f"En fazla {BATCH_MAX_ROWS} satır tahmin edilebilir."}
    rows, kept_idx, errors, warn_count = [], [], [], 0
    for idx, rec in enumerate(edited.to_dict("records"), start=1):
        clean = {s["name"]: clean_value(rec.get(s["name"]), s) for s in required}
        row_errors, row_warnings = mp.validate_inputs(bundle, clean)
        if row_errors:
            errors.append(f"Satır {idx}: " + "; ".join(row_errors))
            continue
        warn_count += len(row_warnings)
        rows.append(clean)
        kept_idx.append(idx)
    if not rows:
        return {"errors": errors, "warn_count": warn_count, "table": None}
    results = mp.predict_many(bundle, rows, thr)
    out = pd.DataFrame(rows)
    out.insert(0, "satir", kept_idx)
    out.columns = ["Satır"] + [c.replace("_", " ") if c != "satir" else c for c in out.columns[1:]]
    out["Tahmin"] = [r["tahmin"] for r in results]
    if results and results[0]["pozitif"] is not None:
        out["Olasılık (%)"] = [round(r["skor"] * 100, 1) for r in results]
    return {"table": out, "errors": errors, "warn_count": warn_count}


def batch_tab(bundle: dict, required: list[dict], thr) -> None:
    """Toplu senaryo sekmesi: tabloda birden fazla kayıt girip aynı anda tahmin etme."""
    st.subheader("Toplu senaryo")
    st.caption(f"Satır ekleyip silebilirsiniz (en fazla {BATCH_MAX_ROWS}). Boş hücre 'bilinmiyor' sayılır.")
    if "scen_init" not in st.session_state:
        st.session_state["scen_init"] = pd.DataFrame([{s["name"]: default_of(s) for s in required}])
    cfg = {}
    for s in required:
        label = s["name"].replace("_", " ")
        if s["kind"] == "numeric":
            cfg[s["name"]] = st.column_config.NumberColumn(label, format="%.4g")
        elif s["categories"]:
            cfg[s["name"]] = st.column_config.SelectboxColumn(label, options=[str(c) for c in s["categories"]])
        else:
            cfg[s["name"]] = st.column_config.TextColumn(label)
    edited = st.data_editor(st.session_state["scen_init"], num_rows="dynamic", column_config=cfg,
                            hide_index=True, key="scen_editor")

    if st.button("Tümünü tahmin et", type="primary", key="batch_run"):
        st.session_state["batch_out"] = run_batch(bundle, required, edited, thr)

    out = st.session_state.get("batch_out")
    if not out:
        return
    if out.get("error"):
        st.error(out["error"])
        return
    for e in out["errors"]:
        st.error(e)
    if out["warn_count"]:
        st.info(f"{out['warn_count']} uyarı var (aralık dışı değer, bilinmeyen kategori veya boş alan).")
    if out["table"] is not None:
        st.dataframe(out["table"], hide_index=True, use_container_width=True)
        st.download_button("CSV indir", out["table"].to_csv(index=False).encode("utf-8-sig"),
                           "toplu_tahmin.csv", "text/csv", key="batch_dl")


def history_tab() -> None:
    """Geçmiş sekmesi: oturumdaki tahminleri gösterir, indirir veya temizler."""
    hist = st.session_state["history"]
    if not hist:
        st.info("Henüz kayıt yok. Tahmin sekmesinde 'Geçmişe ekle' ile sonuç kaydedebilirsiniz.")
        return
    df = pd.DataFrame(hist)
    st.dataframe(df, hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.download_button("CSV indir", df.to_csv(index=False).encode("utf-8-sig"),
                       "tahmin_gecmisi.csv", "text/csv", key="hist_dl")
    c2.button("Geçmişi temizle", key="hist_clear",
              on_click=lambda: st.session_state.update(history=[]))
    st.caption("Geçmiş yalnızca bu tarayıcı oturumunda tutulur; sunucuda saklanmaz.")


def model_tab(bundle: dict, meta: dict, required: list[dict]) -> None:
    """Model sekmesi: test metrikleri ve sürüm karşılaştırması."""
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
             f"Kullanılan bilgi sayısı: **{len(required)}**")
    st.caption("Test metrikleri, modelin eğitimde hiç görmediği verilerdeki performansını gösterir.")

    st.subheader("Sürüm bilgisi")
    saved = meta.get("versions") or {}
    current = mp.env_versions()
    rows = [{"Bileşen": k, "Eğitimde": saved.get(k, "-"), "Şu an": v} for k, v in current.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def about_tab() -> None:
    """Nasıl çalışır sekmesi."""
    st.subheader("Nasıl çalışır?")
    st.markdown(
        "- Girdiğiniz bilgiler, model eğitilirken kullanılan aynı adımlardan geçer.\n"
        "- Model, riskli olma olasılığını hesaplar.\n"
        "- Olasılık, karar eşiğini aşarsa sonuç riskli olarak gösterilir. Eşik 'Gelişmiş' bölümünden değiştirilebilir.\n"
        "- **Etki analizi** hangi bilginin sonucu en çok değiştirdiğini gösterir.\n"
        "- **Duyarlılık analizi** tek bir bilgiyi değiştirince sonucun nasıl değiştiğini çizer.\n"
        "- **Toplu senaryo** birkaç kaydı tabloda girip aynı anda tahmin etmenizi sağlar.\n"
        "- Girdiğiniz bilgiler sunucuda kaydedilmez.")


# ---------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------
def main() -> None:
    """Arayüzü çizer."""
    st.set_page_config(page_title="Gecikme Riski Tahmini", page_icon="🚢", layout="centered")
    inject_style()
    st.session_state.setdefault("history", [])

    path = find_model_path()
    if path is None:
        st.error("Model dosyası bulunamadı. `model_bundle.joblib` dosyasını repo kökünde "
                 "veya `model/` klasöründe arayın.")
        st.stop()

    try:
        bundle = load_bundle(path)
    except Exception as exc:
        st.error("Model yüklenemedi. Büyük olasılıkla eğitim ve çalışma ortamı sürümleri uyuşmuyor.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.write("Bu ortamdaki sürümler:")
        st.json(mp.env_versions())
        st.stop()

    meta = bundle["meta"]
    schema = {s["name"]: s for s in bundle["input_schema"]}
    required = [schema[n] for n in bundle["required_inputs"]]

    st.markdown(
        "<div class='hero'><span class='badge'>Canlı tahmin</span>"
        f"<h1>{html.escape(str(bundle['target_col']))} Tahmini</h1>"
        f"<p>{len(required)} bilgi girin, sonuç anında güncellensin.</p></div>",
        unsafe_allow_html=True)

    for msg in mp.version_warnings(bundle):
        st.warning(msg)

    tab_predict, tab_analysis, tab_batch, tab_history, tab_model, tab_about = st.tabs(
        ["🔮 Tahmin", "🔍 Analiz", "📋 Toplu", "🕘 Geçmiş", "📊 Model", "ℹ️ Nasıl çalışır"])

    with tab_predict:
        thr = threshold_control(bundle)
        values = predict_tab(bundle, required, thr)
    with tab_analysis:
        analysis_tab(bundle, required, values, thr)
    with tab_batch:
        batch_tab(bundle, required, thr)
    with tab_history:
        history_tab()
    with tab_model:
        model_tab(bundle, meta, required)
    with tab_about:
        about_tab()

    st.markdown(
        "<div class='foot'>Bu tahmin geçmiş verilere dayalı istatistiksel bir olasılıktır. "
        "Tek başına karar vermek için kullanılmamalıdır.</div>",
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
