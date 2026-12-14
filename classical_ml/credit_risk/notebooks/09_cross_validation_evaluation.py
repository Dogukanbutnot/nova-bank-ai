"""
NOVA BANK - Credit Default Risk
Task 02: Cross-Validation & Model Evaluation (LR baseline, class_weight=None)

- StratifiedGroupKFold(5): duplicate gruplari fold'lar arasinda bolunmez.
- Pipeline dogrudan CV'ye verilir: preprocessing her fold'da yalnizca fold-train'den fit edilir.
- Yalnizca X_train / y_train kullanilir. Test seti bu scriptte YOKTUR.
- Precision / Recall / F1 varsayilan 0.5 esikle hesaplanir; optimal esik DEGILDIR.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

# Placeholder import yollari: kendi proje yapina gore duzenle.
from your_package.splits import load_locked_split
from your_package.preprocessing import build_preprocessor

RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD_NOTE = "Precision/Recall/F1: sabit 0.5 esik; optimal esik olarak yorumlanmamali."
OUT_DIR = Path("your_project_root/classical_ml/credit_risk/reports")


# --------------------------------------------------------------------------
# 1) Veri (yalnizca train) ve duplicate gruplari
# --------------------------------------------------------------------------
X_train, _X_test, y_train, _y_test = load_locked_split()  # test bu scriptte kullanilmiyor
del _X_test, _y_test

# Gruplar: locked split zaten bir group bilgisi uretiyorsa onu kullan.
# Aksi halde ozellik kolonlarinin tamami ayni olan satirlar ayni gruba atanir.
# (Duplicate analizindeki tanimla ayni olmali; farkliysa burayi uyarla.)
groups = X_train.groupby(list(X_train.columns), dropna=False, sort=False).ngroup().to_numpy()
print(f"Satir: {len(X_train)} | Grup: {len(np.unique(groups))} | Default orani: {y_train.mean():.4f}")


# --------------------------------------------------------------------------
# 2) Pipeline (baseline ile ayni parametreler)
# --------------------------------------------------------------------------
pipeline = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, class_weight=None, random_state=RANDOM_STATE)),
    ]
)

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# --------------------------------------------------------------------------
# 3) Fold butunlugu kontrolleri
# --------------------------------------------------------------------------
fold_rows = []
for i, (tr, va) in enumerate(cv.split(X_train, y_train, groups), start=1):
    overlap = set(groups[tr]) & set(groups[va])
    assert not overlap, f"Fold {i}: {len(overlap)} grup train ve validation'a bolunmus"
    fold_rows.append(
        {
            "fold": i,
            "n_train": len(tr),
            "n_val": len(va),
            "val_default_rate": float(np.mean(np.asarray(y_train)[va])),
        }
    )
fold_info = pd.DataFrame(fold_rows)
print("\nFold bilgisi (grup sizintisi yok):")
print(fold_info.round(4).to_string(index=False))


# --------------------------------------------------------------------------
# 4) Cross-validation
# --------------------------------------------------------------------------
scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": make_scorer(precision_score, zero_division=0),  # 0.5 esik
    "recall": make_scorer(recall_score, zero_division=0),  # 0.5 esik
    "f1": make_scorer(f1_score, zero_division=0),  # 0.5 esik
    "brier": "neg_brier_score",  # isareti asagida cevrilir (dusuk = iyi)
}

cv_results = cross_validate(
    pipeline,  # Pipeline dogrudan verilir: her fold'da yeniden fit edilir
    X_train,
    y_train,
    groups=groups,
    cv=cv,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False,
    error_score="raise",
)

per_fold = pd.DataFrame({m: cv_results[f"test_{m}"] for m in scoring})
per_fold["brier"] = -per_fold["brier"]  # neg_brier_score -> Brier Score
per_fold.insert(0, "fold", range(1, N_SPLITS + 1))


# --------------------------------------------------------------------------
# 5) Rapor: mean +- std (ddof=1, fold'lar uzerinden)
# --------------------------------------------------------------------------
metric_cols = ["roc_auc", "pr_auc", "precision", "recall", "f1", "brier"]
labels = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC (Average Precision)",
    "precision": "Precision @0.5",
    "recall": "Recall @0.5",
    "f1": "F1 @0.5",
    "brier": "Brier Score (dusuk = iyi)",
}
summary = pd.DataFrame(
    {
        "metric": [labels[m] for m in metric_cols],
        "mean": [per_fold[m].mean() for m in metric_cols],
        "std": [per_fold[m].std(ddof=1) for m in metric_cols],
    }
)
summary["mean ± std"] = summary.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)

print("\nFold bazinda sonuclar:")
print(per_fold.round(4).to_string(index=False))
print("\nOzet (mean ± std, 5 fold):")
print(summary[["metric", "mean ± std"]].to_string(index=False))

# Referans: default orani sabit tahmin eden naif model icin Brier = p(1-p)
p = float(np.mean(y_train))
print(f"\nReferans - prevalans tahmini Brier: {p * (1 - p):.4f}")
print(f"Referans - rastgele PR-AUC (~prevalans): {p:.4f}")
print(THRESHOLD_NOTE)


# --------------------------------------------------------------------------
# 6) Kaydet
# --------------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
per_fold.to_csv(OUT_DIR / "lr_baseline_cv_per_fold.csv", index=False)
summary[["metric", "mean", "std", "mean ± std"]].to_csv(OUT_DIR / "lr_baseline_cv_summary.csv", index=False)
print(f"\nKaydedildi: {OUT_DIR}")
