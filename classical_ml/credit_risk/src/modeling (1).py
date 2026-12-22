"""
NOVA BANK - Credit Default Risk
Ortak modelleme fonksiyonlari.

Bu modul projeye ozgu fonksiyonlari (load_locked_split, build_preprocessor) import ETMEZ;
onlari notebook parametre olarak verir. Boylece import yolu sorunlari yalnizca notebook'un
ilk hucresinde cozulur.

Tum fonksiyonlar yalnizca TRAIN verisiyle calisir; test seti bu modulden gecmez.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.5  # Precision/Recall/F1 icin sabit esik; optimal esik DEGILDIR
METRIC_COLS = ["roc_auc", "pr_auc", "brier", "precision", "recall", "f1"]


# --------------------------------------------------------------------------
# Gruplar ve fold'lar
# --------------------------------------------------------------------------
def make_groups(X: pd.DataFrame) -> np.ndarray:
    """Tum ozellik kolonlari ayni olan satirlari ayni gruba atar (duplicate-aware).

    Duplicate analizindeki grup tanimiyla ayni olmali; locked split zaten bir group
    bilgisi uretiyorsa onu kullan.
    """
    return X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()


def make_cv_splits(X, y, groups, n_splits: int = N_SPLITS, random_state: int = RANDOM_STATE):
    """StratifiedGroupKFold fold'larini bir kez uretir ve butunlugunu dogrular.

    Donen liste birden fazla modele verilerek AYNI fold'larla karsilastirma yapilir.
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(X, y, groups))

    seen_in_val = np.zeros(len(X), dtype=int)
    for i, (tr, va) in enumerate(splits, start=1):
        assert len(np.intersect1d(tr, va)) == 0, f"Fold {i}: train ve validation satirlari kesisiyor"
        assert not (set(groups[tr]) & set(groups[va])), f"Fold {i}: grup train ve validation'a bolunmus"
        seen_in_val[va] += 1
    assert (seen_in_val == 1).all(), "Her satir tam bir kez validation'da olmali"
    return splits


def fold_summary(y, splits) -> pd.DataFrame:
    y = np.asarray(y)
    return pd.DataFrame(
        [
            {
                "fold": i,
                "n_train": len(tr),
                "n_val": len(va),
                "train_default_rate": y[tr].mean(),
                "val_default_rate": y[va].mean(),
            }
            for i, (tr, va) in enumerate(splits, start=1)
        ]
    )


# --------------------------------------------------------------------------
# Pipeline ve kontroller
# --------------------------------------------------------------------------
def make_pipeline(preprocessor_factory, estimator) -> Pipeline:
    """Preprocessing + model tek Pipeline'da. preprocessor_factory: build_preprocessor
    (cagrilarak YENI, fit edilmemis nesne uretilir)."""
    return Pipeline([("preprocessor", preprocessor_factory()), ("model", estimator)])


def validate_proba(proba: np.ndarray, n_rows: int, classes=None) -> None:
    assert proba.shape == (n_rows, 2), f"Beklenmeyen predict_proba sekli: {proba.shape}"
    assert np.isfinite(proba).all(), "NaN/inf olasilik var"
    assert ((proba >= 0.0) & (proba <= 1.0)).all(), "Olasilik [0, 1] disinda"
    assert np.allclose(proba.sum(axis=1), 1.0), "Satir olasiliklari 1'e toplanmiyor"
    if classes is not None:
        assert list(classes) == [0, 1], f"Beklenmeyen sinif sirasi: {classes}"


def _dense(Z) -> np.ndarray:
    return Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z, dtype=float)


def check_preprocessing_isolation(pipeline: Pipeline, X, y, splits, fold: int = 0) -> dict:
    """Preprocessing'in yalnizca fold-train'den ogrendigini dogrular.

    1) Pipeline icinde fit edilen preprocessing, yalnizca fold-train'e fit edilmis
       bagimsiz bir kopyayla ayni validation donusumunu uretmeli (train_only_matches=True).
    2) Train+validation birlikte fit edilseydi donusum degisirdi; bu fark, validation'in
       fit'e girmedigini gosterir (differs_if_val_included=True beklenir).
    """
    y = np.asarray(y)
    tr, va = splits[fold]
    steps = list(pipeline.named_steps)
    assert steps[0] == "preprocessor" and steps[-1] == "model", f"Beklenmeyen adimlar: {steps}"

    fitted = clone(pipeline).fit(X.iloc[tr], y[tr])
    z_pipe = _dense(fitted[:-1].transform(X.iloc[va]))

    pre_train_only = clone(pipeline[:-1]).fit(X.iloc[tr], y[tr])
    z_manual = _dense(pre_train_only.transform(X.iloc[va]))

    both = np.concatenate([tr, va])
    pre_leaky = clone(pipeline[:-1]).fit(X.iloc[both], y[both])
    z_leaky = _dense(pre_leaky.transform(X.iloc[va]))

    return {
        "steps": steps,
        "n_features_after_preprocessing": z_pipe.shape[1],
        "train_only_matches": bool(np.allclose(z_pipe, z_manual, equal_nan=True)),
        "differs_if_val_included": not bool(np.allclose(z_pipe, z_leaky, equal_nan=True)),
    }


# --------------------------------------------------------------------------
# Metrikler ve CV (train VE validation skorlari)
# --------------------------------------------------------------------------
def score_predictions(y_true, proba_default, threshold: float = THRESHOLD) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba_default) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba_default),
        "pr_auc": average_precision_score(y_true, proba_default),
        "brier": brier_score_loss(y_true, proba_default),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def cross_validate_train_val(pipeline: Pipeline, X, y, splits):
    """Her fold'da pipeline'i fold-train'e fit eder; hem fold-train hem fold-validation
    uzerinde skor hesaplar (overfitting analizi icin).

    Donus: (val_df, train_df, struct_df); her biri fold basina bir satir.
    """
    y = np.asarray(y).astype(int)
    val_rows, train_rows, struct_rows = [], [], []

    for i, (tr, va) in enumerate(splits, start=1):
        est = clone(pipeline).fit(X.iloc[tr], y[tr])  # preprocessing dahil, yalnizca fold-train
        model = est.steps[-1][1]

        proba_tr = est.predict_proba(X.iloc[tr])
        proba_va = est.predict_proba(X.iloc[va])
        validate_proba(proba_tr, len(tr), getattr(model, "classes_", None))
        validate_proba(proba_va, len(va), getattr(model, "classes_", None))
        p_tr, p_va = proba_tr[:, 1], proba_va[:, 1]

        val_rows.append({"fold": i, **score_predictions(y[va], p_va)})
        train_rows.append({"fold": i, **score_predictions(y[tr], p_tr)})

        info = {"fold": i}
        if hasattr(model, "get_depth"):
            info["depth"] = model.get_depth()
        if hasattr(model, "get_n_leaves"):
            info["n_leaves"] = model.get_n_leaves()
        info["n_unique_proba_val"] = int(len(np.unique(np.round(p_va, 6))))
        info["share_proba_0_or_1_train"] = float(np.mean((p_tr <= 1e-12) | (p_tr >= 1 - 1e-12)))
        info["share_proba_0_or_1_val"] = float(np.mean((p_va <= 1e-12) | (p_va >= 1 - 1e-12)))
        struct_rows.append(info)

    return pd.DataFrame(val_rows), pd.DataFrame(train_rows), pd.DataFrame(struct_rows)


# --------------------------------------------------------------------------
# Ozetler
# --------------------------------------------------------------------------
def summarize(df: pd.DataFrame, metrics=METRIC_COLS) -> pd.DataFrame:
    """Fold'lar uzerinden mean +- std (ddof=1)."""
    out = pd.DataFrame(
        {
            "metric": metrics,
            "mean": [df[m].mean() for m in metrics],
            "std": [df[m].std(ddof=1) for m in metrics],
        }
    )
    out["mean ± std"] = out.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    return out


def overfitting_table(train_df: pd.DataFrame, val_df: pd.DataFrame, metrics=METRIC_COLS) -> pd.DataFrame:
    """Train ve validation skorlari arasi fark.

    'kotulesme' pozitifse validation, train'e gore daha kotu demektir:
    yuksek-iyi metriklerde train - val, Brier'da (dusuk-iyi) val - train.
    """
    rows = []
    for m in metrics:
        sign = -1.0 if m == "brier" else 1.0
        fold_gap = sign * (train_df[m].to_numpy() - val_df[m].to_numpy())
        rows.append(
            {
                "metric": m,
                "train_mean": train_df[m].mean(),
                "val_mean": val_df[m].mean(),
                "kotulesme (train->val)": fold_gap.mean(),
                "kotulesme_std": fold_gap.std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


# ==========================================================================
# OOF tahminleri ve hata analizi
# ==========================================================================
def oof_predict_proba(pipeline: Pipeline, X, y, splits, n_jobs: int = 1) -> np.ndarray:
    """Train icin out-of-fold P(default). Her satirin tahmini, o satiri GORMEYEN bir modelden gelir
    (preprocessing dahil her fold'da yalnizca fold-train'e fit edilir)."""
    y = np.asarray(y).astype(int)
    proba = cross_val_predict(pipeline, X, y, cv=splits, method="predict_proba", n_jobs=n_jobs)
    validate_proba(proba, len(X))
    return proba[:, 1]


def confusion_counts(y_true, pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((y_true == 1) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "FNR": fn / (fn + tp) if (fn + tp) else np.nan,  # kacirilan default orani
        "FPR": fp / (fp + tn) if (fp + tn) else np.nan,  # yanlis alarm orani
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "error_rate": (fp + fn) / len(y_true),
    }


def threshold_table(y_true, proba, thresholds=(0.20, 0.30, 0.40, 0.50)) -> pd.DataFrame:
    """Deneysel esikler icin Precision/Recall/F1/FP/FN (banka politikasi degildir).

    ek_FP_per_ek_TP: esik bir ust degerden bu degere dusurulunce yakalanan HER EK default
    icin kac ek yanlis alarm uretildigi (kacirma maliyetini anlamak icin).
    """
    proba = np.asarray(proba)
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        c = confusion_counts(y_true, pred)
        p, r = c["precision"], c["recall"]
        f1 = 2 * p * r / (p + r) if (p == p and r == r and (p + r) > 0) else np.nan
        rows.append(
            {
                "threshold": t,
                "precision": p,
                "recall": r,
                "f1": f1,
                "FP": c["FP"],
                "FN": c["FN"],
                "TP": c["TP"],
                "TN": c["TN"],
                "FNR": c["FNR"],
                "FPR": c["FPR"],
                "high_risk_share": float(pred.mean()),
            }
        )
    out = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    extra_tp = out["TP"] - out["TP"].shift(-1)
    extra_fp = out["FP"] - out["FP"].shift(-1)
    out["ek_FP_per_ek_TP"] = np.where(extra_tp > 0, extra_fp / extra_tp, np.nan)
    return out


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)


def segment_error_table(y_true, pred, segments: dict, min_n: int = 100, min_pos: int = 30) -> pd.DataFrame:
    """Segment bazli hata profili. segments: {degisken_adi: satirlarla ayni uzunlukta Series}."""
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    total_fn = int(((y_true == 1) & (pred == 0)).sum())
    rows = []
    for name, seg in segments.items():
        s = pd.Series(np.asarray(seg, dtype=object))
        s = s.where(s.notna(), "eksik/gecersiz")
        for value in pd.unique(s):
            m = (s == value).to_numpy()
            c = confusion_counts(y_true[m], pred[m])
            pos = c["TP"] + c["FN"]
            lo, hi = wilson_ci(c["FN"], pos)
            rows.append(
                {
                    "degisken": name,
                    "segment": str(value),
                    "n": int(m.sum()),
                    "default_orani": float(y_true[m].mean()),
                    "tahmin_pozitif_orani": float(pred[m].mean()),
                    "FN": c["FN"],
                    "FP": c["FP"],
                    "FNR": c["FNR"],
                    "FNR_CI95_alt": lo,
                    "FNR_CI95_ust": hi,
                    "FPR": c["FPR"],
                    "FN_payi": c["FN"] / total_fn if total_fn else np.nan,
                    "dusuk_n": bool(m.sum() < min_n or pos < min_pos),
                }
            )
    return pd.DataFrame(rows)


def missed_vs_caught_profile(X: pd.DataFrame, y_true, pred):
    """Gercek default'lar icinde kacirilanlar (FN) ile yakalananlari (TP) karsilastirir.

    Donus: (num_df, cat_df). SMD = (ort_FN - ort_TP) / birlesik std; ham degerlerdeki
    aykiri degerler (ornegin gecersiz yaslar) ortalamayi etkiler, medyanlara da bak.
    """
    X = X.reset_index(drop=True)
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    defaults = y_true == 1
    fn_mask = defaults & (pred == 0)
    tp_mask = defaults & (pred == 1)

    num_rows = []
    for col in X.select_dtypes(include="number").columns:
        a, b = X.loc[fn_mask, col], X.loc[tp_mask, col]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
        smd = (a.mean() - b.mean()) / pooled if pooled and pooled > 0 else np.nan
        num_rows.append(
            {
                "feature": col,
                "median_FN": a.median(),
                "median_TP": b.median(),
                "mean_FN": a.mean(),
                "mean_TP": b.mean(),
                "SMD_(FN-TP)": smd,
            }
        )
    num_df = pd.DataFrame(num_rows)
    if not num_df.empty:
        num_df = num_df.reindex(num_df["SMD_(FN-TP)"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    cat_rows = []
    for col in X.select_dtypes(exclude="number").columns:
        s = X[col].astype(object)
        s = s.where(s.notna(), "eksik")
        for value in pd.unique(s):
            m = (s == value).to_numpy() & defaults
            n_def = int(m.sum())
            n_fn = int((m & fn_mask).sum())
            cat_rows.append(
                {
                    "feature": col,
                    "category": str(value),
                    "n_default": n_def,
                    "FN": n_fn,
                    "FNR": n_fn / n_def if n_def else np.nan,
                }
            )
    cat_df = pd.DataFrame(cat_rows)
    if not cat_df.empty:
        cat_df = cat_df.sort_values(["feature", "FNR"], ascending=[True, False]).reset_index(drop=True)
    return num_df, cat_df


def error_overlap(y_true, pred_a, pred_b, name_a: str = "A", name_b: str = "B") -> pd.DataFrame:
    """Iki modelin hatalari ayni musterilerde mi? FN ve FP icin kesisim."""
    y_true = np.asarray(y_true).astype(int)
    pred_a = np.asarray(pred_a).astype(int)
    pred_b = np.asarray(pred_b).astype(int)
    rows = []
    for kind, base in [("FN", y_true == 1), ("FP", y_true == 0)]:
        wrong_a = base & (pred_a != y_true)
        wrong_b = base & (pred_b != y_true)
        both = int((wrong_a & wrong_b).sum())
        only_a = int((wrong_a & ~wrong_b).sum())
        only_b = int((wrong_b & ~wrong_a).sum())
        union = both + only_a + only_b
        rows.append(
            {
                "hata": kind,
                f"sadece_{name_a}": only_a,
                f"sadece_{name_b}": only_b,
                "ikisi_de": both,
                "jaccard": both / union if union else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ==========================================================================
# Hiperparametre optimizasyonu (group-aware CV)
# ==========================================================================
SEARCH_SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score"}


def run_grid_search(pipeline: Pipeline, param_grid: dict, X, y, splits, refit_metric: str = "pr_auc", n_jobs: int = -1):
    """GridSearchCV; cv=splits (group-aware, onceden uretilmis fold'lar). Pipeline her fold'da
    yeniden fit edilir (preprocessing dahil). refit=refit_metric: en iyi parametreyle TRAIN uzerinde
    yeniden fit (test seti kullanilmaz)."""
    gs = GridSearchCV(
        pipeline,
        param_grid,
        scoring=SEARCH_SCORING,
        refit=refit_metric,
        cv=splits,
        n_jobs=n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    gs.fit(X, np.asarray(y).astype(int))
    return gs


def grid_results_table(gs, metric: str = "pr_auc") -> pd.DataFrame:
    res = pd.DataFrame(gs.cv_results_)
    param_cols = [c for c in res.columns if c.startswith("param_")]
    out = res[param_cols].copy()
    out.columns = [c.replace("param_model__", "") for c in param_cols]
    for m in ["pr_auc", "roc_auc"]:
        out[f"val_{m}"] = res[f"mean_test_{m}"]
        out[f"val_{m}_std"] = res[f"std_test_{m}"]
        out[f"train_{m}"] = res[f"mean_train_{m}"]
    out["val_brier"] = -res["mean_test_brier"]  # neg_brier_score -> Brier (dusuk = iyi)
    out["train_brier"] = -res["mean_train_brier"]
    out[f"gap_{metric}"] = res[f"mean_train_{metric}"] - res[f"mean_test_{metric}"]
    out["rank"] = res[f"rank_test_{metric}"]
    return out.sort_values("rank").reset_index(drop=True)


def nested_cv_search(
    pipeline: Pipeline,
    param_grid: dict,
    X,
    y,
    groups,
    outer_splits,
    refit_metric: str = "pr_auc",
    inner_n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
):
    """Nested CV: her dis fold'un train kismi icinde (group-aware) arama yapilir, secilen
    parametreyle dis fold'un validation kismi puanlanir. Secim yanliligindan arinmis tahmin verir
    (pahali: dis fold sayisi x grid boyutu x ic fold sayisi fit)."""
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    score_rows, param_rows = [], []
    for i, (tr, va) in enumerate(outer_splits, start=1):
        inner_cv = StratifiedGroupKFold(n_splits=inner_n_splits, shuffle=True, random_state=random_state)
        inner = list(inner_cv.split(X.iloc[tr], y[tr], groups[tr]))
        gs = GridSearchCV(
            pipeline,
            param_grid,
            scoring=SEARCH_SCORING,
            refit=refit_metric,
            cv=inner,
            n_jobs=n_jobs,
            error_score="raise",
        )
        gs.fit(X.iloc[tr], y[tr])
        proba = gs.predict_proba(X.iloc[va])
        validate_proba(proba, len(va))
        score_rows.append({"fold": i, **score_predictions(y[va], proba[:, 1])})
        param_rows.append({"fold": i, **{k.replace("model__", ""): v for k, v in gs.best_params_.items()}})
    return pd.DataFrame(score_rows), pd.DataFrame(param_rows)


# ==========================================================================
# Feature importance / katsayilar (fold bazli)
# ==========================================================================
def fit_fold_estimators(pipeline: Pipeline, X, y, splits) -> list:
    y = np.asarray(y).astype(int)
    return [clone(pipeline).fit(X.iloc[tr], y[tr]) for tr, _ in splits]


def importances_across_folds(estimators: list) -> pd.DataFrame:
    """Fold'larda fit edilmis pipeline'lardan feature_importances_ (agac) veya coef_ (dogrusal).
    Ozellik adlari fold'lar arasi farkliysa (nadir kategoriler) ada gore hizalanir, eksik = 0."""
    series = []
    for est in estimators:
        names = est[:-1].get_feature_names_out()
        model = est.steps[-1][1]
        vals = model.feature_importances_ if hasattr(model, "feature_importances_") else model.coef_.ravel()
        series.append(pd.Series(vals, index=names))
    mat = pd.concat(series, axis=1).fillna(0.0)
    out = pd.DataFrame({"feature": mat.index, "mean": mat.mean(axis=1).to_numpy(), "std": mat.std(axis=1, ddof=1).to_numpy()})
    if not hasattr(estimators[0].steps[-1][1], "feature_importances_"):
        out["sign_consistent"] = (np.sign(mat.to_numpy()) == np.sign(mat.mean(axis=1).to_numpy())[:, None]).all(axis=1)
    out = out.reindex(out["mean"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


# ==========================================================================
# Random Forest yardimcilari
# ==========================================================================
def make_random_forest(
    n_estimators: int = 300,
    n_jobs: int = -1,
    oob_score: bool = True,
    class_weight=None,
    random_state: int = RANDOM_STATE,
    **params,
) -> RandomForestClassifier:
    """RandomForestClassifier uretir. Digger tum parametreler sklearn varsayilanidir
    (max_depth=None, min_samples_leaf=1, max_features='sqrt', bootstrap=True) ve params ile degistirilir."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        n_jobs=n_jobs,
        oob_score=oob_score,
        class_weight=class_weight,
        random_state=random_state,
        **params,
    )


def cross_validate_with_oob(pipeline: Pipeline, X, y, splits):
    """Her fold'da pipeline'i fold-train'e fit eder (model oob_score=True ile kurulmus olmali).

    Donus: (val_df, train_df, oob_df)
      val_df   : fold-validation skorlari (group-aware CV; referans)
      train_df : fold-train uzerinde in-sample skorlar (iyimser)
      oob_df   : fold-train uzerinde OOB skorlari (modelin gormedigi bootstrap disi orneklerden)
    OOB'de bootstrap ornekleme grup bilgisini bilmez; duplicate satirlar bir agacin hem in-bag hem
    out-of-bag kismina dusebilir, bu yuzden OOB skorlari CV'ye gore iyimser olabilir.
    """
    y = np.asarray(y).astype(int)
    val_rows, train_rows, oob_rows = [], [], []
    for i, (tr, va) in enumerate(splits, start=1):
        est = clone(pipeline).fit(X.iloc[tr], y[tr])
        model = est.steps[-1][1]
        assert hasattr(model, "oob_decision_function_"), "Model oob_score=True ile kurulmali"

        p_tr = est.predict_proba(X.iloc[tr])
        p_va = est.predict_proba(X.iloc[va])
        validate_proba(p_tr, len(tr), getattr(model, "classes_", None))
        validate_proba(p_va, len(va), getattr(model, "classes_", None))

        oob = model.oob_decision_function_  # (n_train, 2); hic out-of-bag kalmayan satirlarda NaN
        ok = np.isfinite(oob).all(axis=1)

        val_rows.append({"fold": i, **score_predictions(y[va], p_va[:, 1])})
        train_rows.append({"fold": i, **score_predictions(y[tr], p_tr[:, 1])})
        oob_rows.append({"fold": i, **score_predictions(y[tr][ok], oob[ok, 1]), "oob_nan_share": float(1 - ok.mean())})
    return pd.DataFrame(val_rows), pd.DataFrame(train_rows), pd.DataFrame(oob_rows)


def run_random_search(
    pipeline: Pipeline,
    param_distributions: dict,
    X,
    y,
    splits,
    n_iter: int = 30,
    refit_metric: str = "pr_auc",
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
):
    """RandomizedSearchCV; cv=splits (group-aware, onceden uretilmis fold'lar). Pipeline her fold'da
    yeniden fit edilir (preprocessing dahil). Test seti kullanilmaz. Sonuclar grid_results_table ile okunur."""
    rs = RandomizedSearchCV(
        pipeline,
        param_distributions,
        n_iter=n_iter,
        scoring=SEARCH_SCORING,
        refit=refit_metric,
        cv=splits,
        n_jobs=n_jobs,
        random_state=random_state,
        return_train_score=True,
        error_score="raise",
    )
    rs.fit(X, np.asarray(y).astype(int))
    return rs


PERM_SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}


def permutation_importance_cv(
    pipeline: Pipeline, X, y, splits, n_repeats: int = 5, random_state: int = RANDOM_STATE, n_jobs: int = 1
) -> pd.DataFrame:
    """Permutation importance, HAM girdi kolonlari uzerinde ve fold-VALIDATION verisinde.

    Pipeline fold-train'e fit edilir; validation'da bir ham kolon karistirilir ve skor dususu olculur
    (preprocessing pipeline icinde oldugu icin one-hot kolonlari ham kolonla birlikte karisir).
    Iliskili ozelliklerde onem birbirine paylasilir/azalir; sonuc nedensellik gostermez.
    """
    y = np.asarray(y).astype(int)
    rows = []
    for i, (tr, va) in enumerate(splits, start=1):
        est = clone(pipeline).fit(X.iloc[tr], y[tr])
        res = permutation_importance(
            est, X.iloc[va], y[va], scoring=PERM_SCORING, n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs
        )
        for metric in PERM_SCORING:
            for j, col in enumerate(X.columns):
                rows.append({"fold": i, "metric": metric, "feature": col, "importance": float(res[metric].importances_mean[j])})
    df = pd.DataFrame(rows)
    agg = df.groupby(["metric", "feature"])["importance"].agg(["mean", "std", lambda s: int((s > 0).sum())]).reset_index()
    agg.columns = ["metric", "feature", "mean", "std", "folds_positive"]
    wide = agg.pivot(index="feature", columns="metric", values=["mean", "std", "folds_positive"])
    wide.columns = [f"{m}_{k}" for k, m in wide.columns]  # ornek: pr_auc_mean
    wide = wide.reset_index().sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    wide["pr_auc_rank"] = np.arange(1, len(wide) + 1)
    return wide


def aggregate_to_raw_features(imp_df: pd.DataFrame, raw_cols, value_col: str = "mean") -> pd.DataFrame:
    """Donusturulmus ozellik adlarini (ornegin 'cat__loan_intent_MEDICAL') ham kolona toplar.

    Eslestirme: onek ('x__') atilir; ad ham kolona esit veya 'ham_kolon_' ile baslarsa o kolona
    atanir (en uzun eslesme). Eslesmeyenler oldugu gibi kalir. Ham kolonun turevleri (ornegin
    'person_emp_length_missing') ayni ham kolonda toplanir."""
    raw_cols = list(raw_cols)
    mapping = {}
    for name in imp_df["feature"]:
        stripped = name.split("__", 1)[1] if "__" in name else name
        matches = [c for c in raw_cols if stripped == c or stripped.startswith(c + "_")]
        mapping[name] = max(matches, key=len) if matches else name
    out = (
        imp_df.assign(raw_feature=imp_df["feature"].map(mapping))
        .groupby("raw_feature")[value_col]
        .sum()
        .reset_index()
        .rename(columns={value_col: f"{value_col}_toplam"})
    )
    out = out.reindex(out[f"{value_col}_toplam"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out
