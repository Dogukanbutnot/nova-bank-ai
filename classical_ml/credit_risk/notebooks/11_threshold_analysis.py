"""
NOVA BANK - Credit Default Risk
Task 04: Threshold Optimization (LR baseline, class_weight=None)

- Girdi: Task 03'te kaydedilen OOF tahminleri (yalnizca train'den uretilmis). Test seti YOKTUR.
- Esikler deneyseldir; BANKA POLITIKASI DEGILDIR. Gercek FN/FP maliyet matrisi henuz tanimli degil.
- Maliyet senaryolari yalnizca duyarlilik gostergesidir; secilmis bir maliyet orani degildir.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT_DIR = Path("your_project_root/classical_ml/credit_risk/reports")
OOF_PATH = REPORT_DIR / "lr_baseline_oof_predictions.csv"

REFERENCE_THRESHOLDS = [0.50, 0.30, 0.20]  # istenen deneysel esikler
GRID = np.round(np.arange(0.05, 0.651, 0.05), 2)  # daha genis tarama
COST_RATIOS = [1, 2, 3, 5, 10]  # FN maliyeti / FP maliyeti (varsayimsal senaryolar)


# --------------------------------------------------------------------------
# 1) OOF tahminlerini yukle
# --------------------------------------------------------------------------
oof = pd.read_csv(OOF_PATH, index_col=0)
y = oof["y_true"].to_numpy().astype(int)
proba = oof["oof_proba"].to_numpy()

assert set(np.unique(y)) <= {0, 1}
assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
print(f"n = {len(y)} | default orani = {y.mean():.4f} | OOF olasiliklar yuklendi (test seti kullanilmadi)\n")


# --------------------------------------------------------------------------
# 2) Esik bazli metrikler
# --------------------------------------------------------------------------
def metrics_at(threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else np.nan  # hic isaretleme yoksa tanimsiz
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if (tp + fp) and (precision + recall) else np.nan
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "FNR": fn / (fn + tp),
        "FPR": fp / (fp + tn),
        "yuksek_risk_orani": (tp + fp) / len(y),  # musterilerin yuzde kaci "yuksek risk" isaretleniyor
    }


all_thresholds = sorted(set(GRID.tolist()) | set(REFERENCE_THRESHOLDS))
table = pd.DataFrame([metrics_at(t) for t in all_thresholds])

ref = table[table["threshold"].isin(REFERENCE_THRESHOLDS)].sort_values("threshold", ascending=False)
print("Deneysel referans esikler (banka politikasi degildir)")
print(ref[["threshold", "precision", "recall", "f1", "FN", "FP", "yuksek_risk_orani"]].round(4).to_string(index=False))

print("\nGenis esik taramasi")
print(table[["threshold", "precision", "recall", "f1", "FN", "FP", "yuksek_risk_orani"]].round(4).to_string(index=False))


# --------------------------------------------------------------------------
# 3) Maliyet duyarliligi (varsayimsal): toplam maliyet = c_FN * FN + c_FP * FP
#    FP maliyeti 1 birim kabul edilir; yalnizca FN/FP oraninin etkisi gosterilir.
# --------------------------------------------------------------------------
cost_rows = []
for ratio in COST_RATIOS:
    cost = ratio * table["FN"] + 1 * table["FP"]
    best = table.loc[cost.idxmin()]
    cost_rows.append(
        {
            "FN_maliyet/FP_maliyet": ratio,
            "maliyeti_en_dusuk_esik(grid)": best["threshold"],
            "FN": int(best["FN"]),
            "FP": int(best["FP"]),
            "recall": best["recall"],
            "precision": best["precision"],
        }
    )
cost_sens = pd.DataFrame(cost_rows)
print("\nMaliyet orani duyarliligi (VARSAYIMSAL senaryolar; gercek maliyet degildir)")
print(cost_sens.round(4).to_string(index=False))

# Istatistiksel (is maliyetinden bagimsiz) referans: F1'i maksimize eden esik
best_f1 = table.loc[table["f1"].idxmax()]
print(f"\nGrid uzerinde F1'i maksimize eden esik: {best_f1['threshold']:.2f} "
      f"(istatistiksel referans; is maliyetini yansitmaz)")


# --------------------------------------------------------------------------
# 4) Grafik ve kayit
# --------------------------------------------------------------------------
fine = np.round(np.arange(0.02, 0.80, 0.01), 2)
fine_table = pd.DataFrame([metrics_at(t) for t in fine])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(fine_table["threshold"], fine_table["precision"], label="Precision")
axes[0].plot(fine_table["threshold"], fine_table["recall"], label="Recall")
axes[0].plot(fine_table["threshold"], fine_table["f1"], label="F1")
axes[0].set_xlabel("Esik")
axes[0].set_title("Precision / Recall / F1 (OOF)")
axes[0].legend()

axes[1].plot(fine_table["threshold"], fine_table["FN"], label="FN")
axes[1].plot(fine_table["threshold"], fine_table["FP"], label="FP")
axes[1].set_xlabel("Esik")
axes[1].set_title("FN ve FP sayilari (OOF)")
axes[1].legend()

for ax in axes:
    for t in REFERENCE_THRESHOLDS:
        ax.axvline(t, linestyle=":", linewidth=0.8, color="gray")
    ax.grid(alpha=0.3)

fig.suptitle("Deneysel esik analizi - banka politikasi degildir", fontsize=10)
fig.tight_layout()

REPORT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(REPORT_DIR / "lr_baseline_threshold_curves.png", dpi=150)
table.to_csv(REPORT_DIR / "lr_baseline_threshold_table.csv", index=False)
cost_sens.to_csv(REPORT_DIR / "lr_baseline_threshold_cost_sensitivity.csv", index=False)
print(f"\nKaydedildi: {REPORT_DIR}")
