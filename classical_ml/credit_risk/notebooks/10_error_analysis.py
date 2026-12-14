"""
NOVA BANK - Credit Default Risk
Task 03: Error Analysis (LR baseline, class_weight=None)

- Analiz YALNIZCA train uzerindeki OOF (out-of-fold) tahminleriyle yapilir. Test seti YOKTUR.
- Fold yapisi Task 02 ile aynidir: StratifiedGroupKFold(5, shuffle=True, random_state=42) + ayni gruplar.
- Her satirin tahmini, o satiri GORMEYEN bir modelden gelir (preprocessing dahil fold-train'de fit edilir).
- Siniflandirma esigi 0.5'tir; optimal esik DEGILDIR. FN/FP sayilari esige baglidir.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

# Placeholder import yollari: kendi proje yapina gore duzenle.
from your_package.splits import load_locked_split
from your_package.preprocessing import build_preprocessor

RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.5
MIN_SEGMENT_N = 100  # bunun altindaki segmentler "dusuk n" olarak isaretlenir
OUT_DIR = Path("your_project_root/classical_ml/credit_risk/reports")


# --------------------------------------------------------------------------
# 1) Veri (yalnizca train) ve gruplar - Task 02 ile ayni
# --------------------------------------------------------------------------
X_train, _X_test, y_train, _y_test = load_locked_split()
del _X_test, _y_test  # test seti bu analizde kullanilmaz

y = np.asarray(y_train).astype(int)
groups = X_train.groupby(list(X_train.columns), dropna=False, sort=False).ngroup().to_numpy()


# --------------------------------------------------------------------------
# 2) OOF olasiliklar ve tahminler
# --------------------------------------------------------------------------
pipeline = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, class_weight=None, random_state=RANDOM_STATE)),
    ]
)
cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

oof_proba = cross_val_predict(
    pipeline, X_train, y, groups=groups, cv=cv, method="predict_proba", n_jobs=1
)[:, 1]
oof_pred = (oof_proba >= THRESHOLD).astype(int)

assert np.isfinite(oof_proba).all() and ((oof_proba >= 0) & (oof_proba <= 1)).all()


# --------------------------------------------------------------------------
# 3) Genel confusion matrix
# --------------------------------------------------------------------------
tn, fp, fn, tp = confusion_matrix(y, oof_pred, labels=[0, 1]).ravel()

overall = pd.DataFrame(
    {
        "metric": [
            "TP", "TN", "FP", "FN",
            "FNR (kacirilan default orani)",
            "FPR (yanlis alarm orani)",
            "Precision (FDR = 1 - Precision)",
            "Genel hata orani",
        ],
        "value": [
            tp, tn, fp, fn,
            fn / (fn + tp),
            fp / (fp + tn),
            tp / (tp + fp) if (tp + fp) else np.nan,
            (fp + fn) / len(y),
        ],
    }
)
print(f"Esik = {THRESHOLD} (optimal esik degil) | n = {len(y)} | default orani = {y.mean():.4f}\n")
print("Confusion matrix (satir: gercek, sutun: tahmin)")
print(pd.DataFrame([[tn, fp], [fn, tp]], index=["gercek 0", "gercek 1"], columns=["tahmin 0", "tahmin 1"]))
print("\n", overall.to_string(index=False))


# --------------------------------------------------------------------------
# 4) Segment bazli hata profilleri
# --------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    """Oran icin Wilson %95 guven araligi."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def segment_report(segment: pd.Series, name: str) -> pd.DataFrame:
    df = pd.DataFrame({"seg": segment.astype(object).where(segment.notna(), "eksik/gecersiz"),
                       "y": y, "pred": oof_pred})
    rows = []
    for seg, g in df.groupby("seg", sort=False, observed=True):
        s_tp = int(((g.y == 1) & (g.pred == 1)).sum())
        s_fn = int(((g.y == 1) & (g.pred == 0)).sum())
        s_fp = int(((g.y == 0) & (g.pred == 1)).sum())
        s_tn = int(((g.y == 0) & (g.pred == 0)).sum())
        pos, neg = s_tp + s_fn, s_fp + s_tn
        lo, hi = wilson_ci(s_fn, pos)
        rows.append(
            {
                "degisken": name,
                "segment": str(seg),
                "n": len(g),
                "default_orani": g.y.mean(),
                "tahmin_pozitif_orani": g.pred.mean(),
                "FN": s_fn,
                "FP": s_fp,
                "FNR": s_fn / pos if pos else np.nan,
                "FNR_CI95_alt": lo,
                "FNR_CI95_ust": hi,
                "FPR": s_fp / neg if neg else np.nan,
                "hata_orani": (s_fn + s_fp) / len(g),
                "FN_payi": s_fn / fn if fn else np.nan,  # toplam FN'nin ne kadari bu segmentte
                "FP_payi": s_fp / fp if fp else np.nan,
                "dusuk_n": len(g) < MIN_SEGMENT_N or pos < 30,
            }
        )
    return pd.DataFrame(rows)


# Ham (islenmemis) ozellikler uzerinden profil. Gecersiz yaslar ayri segmentte gosterilir.
age = X_train["person_age"].where(X_train["person_age"].between(18, 100))  # >100 -> eksik/gecersiz
age_seg = pd.cut(age, [17, 25, 30, 40, 50, 100], labels=["<=25", "26-30", "31-40", "41-50", "51+"])

income_seg = pd.qcut(X_train["person_income"], 4, labels=["Q1 (dusuk)", "Q2", "Q3", "Q4 (yuksek)"])
loan_seg = pd.qcut(X_train["loan_amnt"], 4, labels=["Q1 (kucuk)", "Q2", "Q3", "Q4 (buyuk)"])
intent_seg = X_train["loan_intent"]

# Bin sinirlarini raporda gostermek icin
income_edges = pd.qcut(X_train["person_income"], 4, retbins=True)[1]
loan_edges = pd.qcut(X_train["loan_amnt"], 4, retbins=True)[1]
print("\nGelir ceyrek sinirlari :", np.round(income_edges, 0))
print("Kredi ceyrek sinirlari :", np.round(loan_edges, 0))

profiles = pd.concat(
    [
        segment_report(age_seg, "person_age"),
        segment_report(income_seg, "person_income (ceyrek)"),
        segment_report(loan_seg, "loan_amnt (ceyrek)"),
        segment_report(intent_seg, "loan_intent"),
    ],
    ignore_index=True,
)

show_cols = ["segment", "n", "default_orani", "FN", "FP", "FNR", "FPR", "hata_orani", "FN_payi", "dusuk_n"]
for var, g in profiles.groupby("degisken", sort=False):
    print(f"\n=== {var} ===")
    print(g[show_cols].round(3).to_string(index=False))


# --------------------------------------------------------------------------
# 5) Kaydet (OOF tahminleri sonraki adimlar - kalibrasyon, esik analizi - icin)
# --------------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
oof_df = pd.DataFrame({"y_true": y, "oof_proba": oof_proba, "oof_pred": oof_pred}, index=X_train.index)
oof_df.to_csv(OUT_DIR / "lr_baseline_oof_predictions.csv")
overall.to_csv(OUT_DIR / "lr_baseline_error_overall.csv", index=False)
profiles.to_csv(OUT_DIR / "lr_baseline_error_profiles.csv", index=False)
print(f"\nKaydedildi: {OUT_DIR}")
