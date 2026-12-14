"""
NOVA BANK - Credit Default Risk
Baseline: Logistic Regression (class_weight=None)

Kapsam:
- Locked split yüklenir.
- build_preprocessor() + LogisticRegression tek bir sklearn Pipeline içinde birleştirilir.
- Pipeline yalnızca X_train, y_train üzerinde fit edilir.
- Train tahminleri ve olasılıkları üretilir.
- Test seti performans değerlendirmesinde KULLANILMAZ (predict/score çağrılmaz).
"""

from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Kendi proje yapına göre import yollarını düzenle (placeholder).
# Not: build_preprocessor içindeki özel fonksiyonlar (log1p, invalid->NaN vb.)
# notebook'ta değil, import edilebilir bir modülde tanımlı olmalı; aksi halde
# joblib ile kaydedilen pipeline başka bir ortamda yüklenemez.
from your_package.splits import load_locked_split
from your_package.preprocessing import build_preprocessor

RANDOM_STATE = 42
ARTIFACT_DIR = Path("your_project_root/classical_ml/credit_risk/models")
ARTIFACT_PATH = ARTIFACT_DIR / "logreg_baseline_v1.joblib"


# --------------------------------------------------------------------------
# 1) Locked split
# --------------------------------------------------------------------------
# Varsayım: load_locked_split() (X_train, X_test, y_train, y_test) döndürüyor.
# Farklı bir imzası varsa (ör. groups da dönüyorsa) yalnızca bu satırı uyarla.
X_train, X_test, y_train, y_test = load_locked_split()

# Split bütünlüğü kontrolü (test setine performans bakışı değil, yapısal kontrol)
assert len(X_train) == len(y_train), "X_train / y_train uzunlukları farklı"
assert X_train.index.intersection(X_test.index).empty, "Train ve test indeksleri çakışıyor"

print(f"Train: {X_train.shape} | Train default oranı: {y_train.mean():.4f}")
# X_test / y_test bu noktadan sonra bu scriptte kullanılmıyor.


# --------------------------------------------------------------------------
# 2) Pipeline: preprocessing + model
# --------------------------------------------------------------------------
baseline_pipeline = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),  # fit edilmemiş, yeni nesne
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                class_weight=None,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)


# --------------------------------------------------------------------------
# 3) Fit: yalnızca train
# --------------------------------------------------------------------------
baseline_pipeline.fit(X_train, y_train)  # imputer/scaler istatistikleri train'den öğrenilir


# --------------------------------------------------------------------------
# 4) Train tahminleri ve olasılıkları
# --------------------------------------------------------------------------
classes = baseline_pipeline.named_steps["model"].classes_
assert list(classes) == [0, 1], f"Beklenmeyen sınıf sırası: {classes}"

train_proba = baseline_pipeline.predict_proba(X_train)  # shape (n, 2)
train_default_proba = train_proba[:, 1]  # P(default = 1)
train_pred = baseline_pipeline.predict(X_train)  # varsayılan 0.5 eşiği; politika değil


# --------------------------------------------------------------------------
# 5) Kabul kriteri kontrolleri (performans metriği değil, geçerlilik kontrolü)
# --------------------------------------------------------------------------
# a) Olasılıklar geçerli mi?
assert train_proba.shape == (len(X_train), 2)
assert np.isfinite(train_proba).all(), "NaN/inf olasılık var"
assert ((train_proba >= 0.0) & (train_proba <= 1.0)).all(), "Olasılık [0, 1] dışında"
assert np.allclose(train_proba.sum(axis=1), 1.0), "Satır olasılıkları 1'e toplanmıyor"

# b) Preprocessing pipeline içinde ve fit edilmiş mi?
from sklearn.utils.validation import check_is_fitted

check_is_fitted(baseline_pipeline.named_steps["preprocessor"])
check_is_fitted(baseline_pipeline.named_steps["model"])

# c) Kaba sağduyu kontrolü: ortalama tahmin olasılığı train default oranına yakın olmalı
#    (class_weight=None ile LR için beklenen davranış; bu bir kalibrasyon kanıtı değildir)
print(f"Ortalama P(default) (train): {train_default_proba.mean():.4f}")
print(f"Gerçek default oranı  (train): {y_train.mean():.4f}")
print(f"Olasılık min/max: {train_default_proba.min():.4f} / {train_default_proba.max():.4f}")
print(f"Model girdisi özellik sayısı: {baseline_pipeline.named_steps['model'].n_features_in_}")


# --------------------------------------------------------------------------
# 6) Tek artifact olarak kaydet + yeniden yükleme kontrolü
# --------------------------------------------------------------------------
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {
        "pipeline": baseline_pipeline,
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "note": "LR baseline, class_weight=None, fit on train only",
    },
    ARTIFACT_PATH,
)

reloaded = joblib.load(ARTIFACT_PATH)["pipeline"]
reloaded_proba = reloaded.predict_proba(X_train)
assert np.allclose(reloaded_proba, train_proba), "Yüklenen pipeline farklı olasılık üretiyor"
print(f"Pipeline kaydedildi ve doğrulandı: {ARTIFACT_PATH}")
