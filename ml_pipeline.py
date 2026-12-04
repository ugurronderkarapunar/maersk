"""Tahmin için gereken ön işleme fonksiyonları. Eğitim kodu burada yoktur."""
import logging
import re

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

UNSEEN_BINARY_VALUE = -1


# ---------------------------------------------------------------------
# Metin sayılar ve tarihler
# ---------------------------------------------------------------------
def parse_number(value) -> float:
    """'1.234,56', '12,5', '%15', '₺1.200' gibi metinleri float'a çevirir; olmazsa NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return float(value)
    s = re.sub(r"[\s\u00a0%₺$€£]|TL|tl|TRY|USD|EUR", "", str(value).strip())
    if not s or not re.fullmatch(r"[+-]?[\d.,]+", s):
        return np.nan
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".") if s.count(",") == 1 else s.replace(",", "")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def convert_text_numbers(df: pd.DataFrame, cols=None, **_):
    """Eğitimde metin sayı sayılan kolonları sayıya çevirir."""
    df = df.copy()
    for c in cols or []:
        if c in df.columns and not is_numeric_dtype(df[c]):
            df[c] = df[c].map(parse_number).astype(float)
    return df, cols


def _to_datetime(s: pd.Series) -> pd.Series:
    """Tarih kolonunu datetime'a çevirir. ISO dışındaki metinlerde gün önce varsayılır."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    nonnull = s.dropna().astype(str)
    iso = bool(len(nonnull) == 0 or nonnull.str.match(r"^\s*\d{4}").mean() >= 0.5)
    return pd.to_datetime(s, errors="coerce", dayfirst=not iso, format="mixed")


def expand_dates(df: pd.DataFrame, cols=None, **_):
    """Tarih kolonlarını yıl, ay, gün, haftanın günü kolonlarına ayırır."""
    df = df.copy()
    for c in cols or []:
        if c not in df.columns:
            continue
        d = _to_datetime(df[c])
        df[f"{c}_yil"], df[f"{c}_ay"] = d.dt.year.astype(float), d.dt.month.astype(float)
        df[f"{c}_gun"], df[f"{c}_haftanin_gunu"] = d.dt.day.astype(float), d.dt.dayofweek.astype(float)
        df = df.drop(columns=[c])
    return df, cols


# ---------------------------------------------------------------------
# Eksiklik işareti, doldurma, kırpma, özel değişkenler
# ---------------------------------------------------------------------
def apply_missing_indicators(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """'<kolon>_eksik' işaretlerini ekler (1 = değer boştu)."""
    X = X.copy()
    for c in cols:
        if c in X.columns:
            X[f"{c}_eksik"] = X[c].isna().astype(int)
    return X


class _ScaledImputer(BaseEstimator, TransformerMixin):
    """KNN doldurma: standartlaştırıp doldurur, sonra geri çevirir."""

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X)
        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True).fit(
            self.scaler_.transform(X))
        return self

    def transform(self, X):
        out = self.scaler_.inverse_transform(self.imputer_.transform(self.scaler_.transform(X)))
        return np.nan_to_num(out, nan=0.0)


def apply_imputers(X: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Eğitimde öğrenilmiş doldurucuları uygular."""
    X = X.copy()
    for cols, imp in state["groups"]:
        X[cols] = imp.transform(X[cols])
    return X


def apply_clipper(X: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Eğitimde öğrenilmiş sınırlara kırpar."""
    X = X.copy()
    for c, (lo, hi) in state["bounds"].items():
        if c in X.columns:
            X[c] = X[c].clip(lo, hi)
    return X


def _bt(c: str) -> str:
    return f"`{c}`"


def _custom_series(X: pd.DataFrame, spec: dict, learned: dict) -> pd.Series:
    """Kullanıcı tanımlı değişkeni hesaplar (eğitimdeki ile aynı mantık)."""
    op = spec["islem"]
    cols = spec.get("kolonlar") or ([spec["kolon"]] if spec.get("kolon") else [])
    if op == "aralik":
        s = pd.cut(X[spec["kolon"]].astype(float), bins=learned["edges"], labels=False, include_lowest=True)
    elif op == "grup_ortalama":
        s = X[spec["grup"]].map(learned["map"]).astype(float).fillna(learned["global"])
    else:
        expr = {
            "formul": spec.get("ifade"),
            "oran": f"{_bt(cols[0])} / {_bt(cols[1])}",
            "fark": f"{_bt(cols[0])} - {_bt(cols[1])}",
            "carpim": " * ".join(_bt(c) for c in cols),
            "toplam": " + ".join(_bt(c) for c in cols),
            "log": f"log1p({_bt(cols[0])})",
            "kare": f"{_bt(cols[0])} ** 2",
        }[op]
        s = X.eval(expr, engine="python")
    s = pd.Series(s, index=X.index)
    if s.dtype == bool:
        s = s.astype(int)
    return pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def apply_custom_features(X: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Kullanıcı tanımlı değişkenleri ekler."""
    X = X.copy()
    for item in state["specs"]:
        s = _custom_series(X, item["spec"], item["learned"]).fillna(item["learned"]["fill"])
        X[item["spec"]["ad"]] = s.astype(float)
    return X


def apply_feature_engineering(X: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Log ve oran kolonlarını ekler."""
    X = X.copy()
    for col in state["log_cols"]:
        X[f"{col}_log"] = np.log1p(X[col])
    for a, b in state["ratio_pairs"]:
        if a in X.columns and b in X.columns:
            X[f"{a}_{b}_orani"] = (X[a] / X[b].replace(0, np.nan)).fillna(0.0)
    return X


def apply_encoder(X: pd.DataFrame, enc: dict) -> pd.DataFrame:
    """Eğitimdeki encoding eşlemelerini uygular."""
    out = X[enc["numeric_cols"]].copy()
    for col, mapping in enc["binary_maps"].items():
        out[col] = X[col].map(mapping).fillna(UNSEEN_BINARY_VALUE)
    for col, freq in enc["freq_maps"].items():
        out[col] = X[col].map(freq).fillna(0.0)
    for col, cat in enc["onehot_spec"]:
        out[f"{col}_{cat}"] = (X[col] == cat).astype(int)
    return out


# ---------------------------------------------------------------------
# Tahmin
# ---------------------------------------------------------------------
def transform_new_data(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Eğitimdeki ön işleme adımlarını aynı sırayla yeni veriye uygular."""
    prep = bundle["preprocess"]
    X = df.drop(columns=prep["drop_cols"], errors="ignore")
    X, _ = expand_dates(X, cols=prep["date_cols"])
    X, _ = convert_text_numbers(X, cols=prep["text_cols"])
    X = apply_missing_indicators(X, prep["indicator_cols"])
    X = apply_imputers(X, prep["imputers"])
    X = apply_custom_features(X, prep["custom"])
    X = apply_clipper(X, prep["clipper"])
    X = apply_feature_engineering(X, prep["fe"])
    X = apply_encoder(X, prep["encoder"])
    return X[prep["keep_cols"]]


def predict_one(bundle: dict, values: dict) -> dict:
    """Tek kayıt için tahmin. Verilmeyen girdiler eğitim varsayılanıyla (medyan/mod) doldurulur."""
    row = {s["name"]: s["default"] for s in bundle["input_schema"]}
    row.update(values)
    df = pd.DataFrame([row])
    for s in bundle["input_schema"]:
        if s["kind"] == "numeric":
            df[s["name"]] = pd.to_numeric(df[s["name"]], errors="coerce").astype(float)
    proba = bundle["pipeline"].predict_proba(transform_new_data(df, bundle))[0]
    names = bundle["class_names"]
    binary = bundle["problem_type"] == "binary"
    idx = int(proba[1] >= bundle["threshold"]) if binary else int(proba.argmax())
    return {"tahmin": names[idx], "olasiliklar": {n: float(p) for n, p in zip(names, proba)},
            "esik": bundle["threshold"], "pozitif": names[1] if binary else None}
