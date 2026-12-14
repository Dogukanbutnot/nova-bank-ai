"""
NOVA BANK - Credit Default Risk
Task 06: Feature Ablation & Interpretation

Model A: mevcut baseline (build_preprocessor + LogisticRegression)
Model B: Model A + person_emp_length_missing indicator

- Ayni fold'lar (splits listesi bir kez uretilir, iki modele de AYNI liste verilir), ayni metrikler.
- Yalnizca X_train / y_train kullanilir. Test seti YOKTUR.
- Katsayilar NEDENSEL degildir; donusum uzayinda (log1p + RobustScaler / one-hot) yorumlanir.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

# Placeholder import yollari: kendi proje yapina gore duzenle.
from your_package.splits import load_locked_split
from your_package.preprocessing import build_preprocessor

RANDOM_STATE = 42
N_SPLITS = 5
EMP_COL = "person_emp_length"
IND_COL = "person_emp_length_missing"
# False: indicator yalnizca HAM veride eksik olan satirlari isaretler.
# True : preprocessing'de gecersiz sayilip eksige cevrilen satirlari da isaretler
#        (person_age > 100 veya person_emp_length > person_age - 14).
INDICATOR_INCLUDES_INVALID = False
REPORT_DIR = Path("your_project_root/classical_ml/credit_risk/reports")


# --------------------------------------------------------------------------
# 1) Veri, gruplar, ortak fold'lar
# --------------------------------------------------------------------------
X_train, _X_test, y_train, _y_test = load_locked_split()
del _X_test, _y_test  # test seti kullanilmaz

y = np.asarray(y_train).astype(int)
groups = X_train.groupby(list(X_train.columns), dropna=False, sort=False).ngroup().to_numpy()

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
splits = list(cv.split(X_train, y, groups))  # her iki model icin AYNI fold'lar
for tr, va in splits:
    assert not (set(groups[tr]) & set(groups[va])), "Grup sizintisi var"


# --------------------------------------------------------------------------
# 2) Indicator: satir bazli fonksiyon (hicbir istatistik ogrenmez -> sizinti yok)
# --------------------------------------------------------------------------
def add_indicator(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    missing = X[EMP_COL].isna()
    if INDICATOR_INCLUDES_INVALID:
        invalid_age = X["person_age"] > 100
        invalid_emp = X[EMP_COL] > (X["person_age"] - 14)
        missing = missing | invalid_age.fillna(False) | invalid_emp.fillna(False)
    X[IND_COL] = missing.astype(int)
    return X


X_A = X_train
X_B = add_indicator(X_train)
print(f"Indicator=1 orani: {X_B[IND_COL].mean():.4f} | "
      f"default orani (ind=1): {y[X_B[IND_COL] == 1].mean():.4f} | "
      f"default orani (ind=0): {y[X_B[IND_COL] == 0].mean():.4f}\n")


# --------------------------------------------------------------------------
# 3) Modeller
# --------------------------------------------------------------------------
def make_lr():
    return LogisticRegression(max_iter=1000, class_weight=None, random_state=RANDOM_STATE)


model_A = Pipeline([("preprocessor", build_preprocessor()), ("model", make_lr())])

# Model B: mevcut preprocessor (ham kolonlara) + indicator (0/1, olceklenmeden aktarilir).
# build_preprocessor() remainder='drop' ise ekstra kolonu yok sayar; bu yuzden indicator
# ayri bir ColumnTransformer kolunda tasinir.
base_cols = list(X_train.columns)
model_B = Pipeline(
    [
        (
            "preprocessor",
            ColumnTransformer(
                [("base", build_preprocessor(), base_cols), ("emp_missing", "passthrough", [IND_COL])],
                remainder="drop",
            ),
        ),
        ("model", make_lr()),
    ]
)


# --------------------------------------------------------------------------
# 4) CV karsilastirmasi (Task 02 ile ayni metrikler)
# --------------------------------------------------------------------------
scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": make_scorer(precision_score, zero_division=0),  # 0.5 esik
    "recall": make_scorer(recall_score, zero_division=0),  # 0.5 esik
    "f1": make_scorer(f1_score, zero_division=0),  # 0.5 esik
    "brier": "neg_brier_score",
}


def run_cv(pipe, X):
    res = cross_validate(
        pipe, X, y, cv=splits, scoring=scoring, return_estimator=True, n_jobs=1, error_score="raise"
    )
    df = pd.DataFrame({m: res[f"test_{m}"] for m in scoring})
    df["brier"] = -df["brier"]  # Brier Score: dusuk = iyi
    return df, res["estimator"]


cv_A, est_A = run_cv(model_A, X_A)
cv_B, est_B = run_cv(model_B, X_B)

metric_cols = list(scoring)
diff = cv_B[metric_cols] - cv_A[metric_cols]  # B - A, fold bazinda (eslestirilmis)

rows = []
for m in metric_cols:
    better = (diff[m] < 0) if m == "brier" else (diff[m] > 0)
    rows.append(
        {
            "metric": m,
            "A mean±std": f"{cv_A[m].mean():.4f} ± {cv_A[m].std(ddof=1):.4f}",
            "B mean±std": f"{cv_B[m].mean():.4f} ± {cv_B[m].std(ddof=1):.4f}",
            "fark (B-A) mean": diff[m].mean(),
            "fark std (ddof=1)": diff[m].std(ddof=1),
            "B daha iyi fold": f"{int(better.sum())}/{N_SPLITS}",
        }
    )
comparison = pd.DataFrame(rows)

print("Fold bazinda fark (B - A)")
print(diff.round(5).assign(fold=range(1, N_SPLITS + 1)).set_index("fold").to_string())
print("\nModel A vs Model B (ayni fold'lar; Brier'da dusuk = iyi; Precision/Recall/F1 @0.5)")
print(comparison.round(5).to_string(index=False))
print("\nNot: 5 fold ve fold'lar bagimsiz degil; farklar fold std'sine gore kucukse "
      "'indicator katki saglamiyor' demek yerine 'olculebilir bir fark yok' de.")


# --------------------------------------------------------------------------
# 5) Katsayilar: fold bazli kararlilik + tum train uzerinde son fit
# --------------------------------------------------------------------------
def coef_frame(estimators) -> pd.DataFrame:
    names = estimators[0][:-1].get_feature_names_out()
    coefs = np.vstack([e.named_steps["model"].coef_.ravel() for e in estimators])
    out = pd.DataFrame(
        {
            "feature": names,
            "coef_mean": coefs.mean(axis=0),
            "coef_std_folds": coefs.std(axis=0, ddof=1),
            "isaret_tutarli": (np.sign(coefs) == np.sign(coefs.mean(axis=0))).all(axis=0),
        }
    )
    out["odds_orani_(exp coef)"] = np.exp(out["coef_mean"])
    return out.reindex(out["coef_mean"].abs().sort_values(ascending=False).index).reset_index(drop=True)


coef_A = coef_frame(est_A)
coef_B = coef_frame(est_B)

# Istenen feature'larin alt kumesi (kolon adlari veri setine gore; eslesmeyen anahtar uyarilir)
focus_keys = {
    "Income": "income",
    "Loan amount": "loan_amnt",
    "Loan-to-income": "loan_percent_income",
    "Age": "person_age",
    "Credit history length": "cred_hist_length",
    "Home ownership": "home_ownership",
    "Loan intent": "loan_intent",
    "Emp length missing (yalnizca B)": IND_COL,
}
for label, frame in [("Model A", coef_A), ("Model B", coef_B)]:
    print(f"\n=== {label}: katsayilar (donusum uzayi; {N_SPLITS} fold fit ortalamasi) ===")
    for name, key in focus_keys.items():
        sub = frame[frame["feature"].str.contains(key, case=False, regex=False)]
        if sub.empty:
            if not (label == "Model A" and key == IND_COL):
                print(f"[{name}] eslesen kolon bulunamadi (anahtar: '{key}') - adi kontrol et")
            continue
        print(f"\n[{name}]")
        print(sub.round(4).to_string(index=False))


# --------------------------------------------------------------------------
# 6) Korelasyon uyarisi: yuksek korelasyonlu donusturulmus ozellikler katsayiyi kararsizlastirir
# --------------------------------------------------------------------------
fitted_B = model_B.fit(X_B, y)  # yalnizca train; korelasyon ve son katsayilar icin
Z = fitted_B[:-1].transform(X_B)
Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
names_B = fitted_B[:-1].get_feature_names_out()
corr = pd.DataFrame(Z, columns=names_B).corr()
pairs = (
    corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    .stack()
    .loc[lambda s: s.abs() >= 0.6]
    .sort_values(key=np.abs, ascending=False)
)
print("\n|r| >= 0.6 olan ozellik ciftleri (katsayilar bu ciftlerde birbirine kayabilir):")
print(pairs.round(3).to_string() if not pairs.empty else "  yok")


# --------------------------------------------------------------------------
# 7) Kaydet
# --------------------------------------------------------------------------
REPORT_DIR.mkdir(parents=True, exist_ok=True)
cv_A.to_csv(REPORT_DIR / "ablation_model_A_cv_per_fold.csv", index=False)
cv_B.to_csv(REPORT_DIR / "ablation_model_B_cv_per_fold.csv", index=False)
comparison.to_csv(REPORT_DIR / "ablation_A_vs_B_summary.csv", index=False)
coef_A.to_csv(REPORT_DIR / "coefficients_model_A.csv", index=False)
coef_B.to_csv(REPORT_DIR / "coefficients_model_B.csv", index=False)
print(f"\nKaydedildi: {REPORT_DIR}")
