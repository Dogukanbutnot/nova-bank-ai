"""
NOVA BANK - Credit Default Risk
Task 05: Probability Calibration (LR baseline, class_weight=None)

- Girdi: Task 03'te kaydedilen OOF olasiliklari (yalnizca train'den uretilmis). Test seti YOKTUR.
- Bu scriptte kalibrasyon DUZELTMESI yapilmaz (Sigmoid / Isotonic ileriki adim); yalnizca mevcut
  olasiliklarin guvenilirligi olculur.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

REPORT_DIR = Path("your_project_root/classical_ml/credit_risk/reports")
OOF_PATH = REPORT_DIR / "lr_baseline_oof_predictions.csv"
N_BINS = 10
EPS = 1e-6


# --------------------------------------------------------------------------
# 1) OOF olasiliklari
# --------------------------------------------------------------------------
oof = pd.read_csv(OOF_PATH, index_col=0)
y = oof["y_true"].to_numpy().astype(int)
p = oof["oof_proba"].to_numpy()
assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
N = len(y)
prevalence = y.mean()
print(f"n = {N} | gercek default orani = {prevalence:.4f}\n")


# --------------------------------------------------------------------------
# 2) Genel karsilastirma: tahmin edilen ortalama vs gercek oran + Brier
# --------------------------------------------------------------------------
brier = brier_score_loss(y, p)
brier_ref = prevalence * (1 - prevalence)  # sabit prevalans tahmini
brier_skill = 1 - brier / brier_ref

print("Genel (calibration-in-the-large)")
print(f"  Ortalama tahmin edilen P(default): {p.mean():.4f}")
print(f"  Gercek default orani             : {prevalence:.4f}")
print(f"  Fark (tahmin - gercek)           : {p.mean() - prevalence:+.4f}")
print(f"  Brier Score (pooled OOF)         : {brier:.4f}")
print(f"  Referans Brier (sabit prevalans) : {brier_ref:.4f}")
print(f"  Brier Skill Score                : {brier_skill:.4f}  (0 = prevalans tahminiyle ayni)\n")


# --------------------------------------------------------------------------
# 3) Bin bazli guvenilirlik tablosu
# --------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)


def reliability_table(bins: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"bin": bins, "y": y, "p": p})
    rows = []
    for b, g in df.groupby("bin", observed=True):
        k, n = int(g.y.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append(
            {
                "bin": str(b),
                "n": n,
                "ort_tahmin": g.p.mean(),
                "gercek_oran": g.y.mean(),
                "fark": g.p.mean() - g.y.mean(),
                "gercek_CI95_alt": lo,
                "gercek_CI95_ust": hi,
            }
        )
    return pd.DataFrame(rows)


# a) Quantile bin: her bin yaklasik esit sayida musteri icerir (dagilim carpiksa daha guvenilir)
q_bins = pd.qcut(p, N_BINS, duplicates="drop")
rel_q = reliability_table(q_bins)

# b) Uniform bin: esit genislikte olasilik araliklari (seyrek bin'ler olabilir)
edges = np.linspace(0, max(p.max(), EPS) + EPS, N_BINS + 1)
u_bins = pd.cut(p, edges, include_lowest=True)
rel_u = reliability_table(u_bins)

print("Guvenilirlik tablosu - quantile bin")
print(rel_q.round(4).to_string(index=False))
print("\nGuvenilirlik tablosu - uniform bin (n kucuk bin'lere dikkat)")
print(rel_u.round(4).to_string(index=False))


# --------------------------------------------------------------------------
# 4) Kalibrasyon ozetleri: ECE, Brier ayrisimi, slope/intercept
# --------------------------------------------------------------------------
w = rel_q["n"] / N
ece = float((w * rel_q["fark"].abs()).sum())
mce = float(rel_q["fark"].abs().max())

# Murphy ayrisimi (quantile bin'lerle yaklasik): Brier ~ REL - RES + UNC
rel_term = float((w * rel_q["fark"] ** 2).sum())
res_term = float((w * (rel_q["gercek_oran"] - prevalence) ** 2).sum())
unc_term = float(prevalence * (1 - prevalence))

# Kalibrasyon slope / intercept: y ~ logit(p). Ideal: slope = 1, intercept = 0.
logit = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))).reshape(-1, 1)
cal_lr = LogisticRegression(C=1e10, max_iter=1000).fit(logit, y)  # regularizasyon yok sayilir
slope = float(cal_lr.coef_[0, 0])
intercept = float(cal_lr.intercept_[0])

print("\nKalibrasyon ozetleri")
print(f"  ECE (quantile bin, agirlikli ort. |fark|): {ece:.4f}")
print(f"  MCE (en buyuk bin farki)                 : {mce:.4f}")
print(f"  Brier ayrisimi (yaklasik): REL={rel_term:.4f}  RES={res_term:.4f}  UNC={unc_term:.4f}")
print(f"  Kalibrasyon slope     : {slope:.3f}  (ideal 1; <1 asiri guvenli, >1 fazla temkinli)")
print(f"  Kalibrasyon intercept : {intercept:+.3f}  (ideal 0)")


# --------------------------------------------------------------------------
# 5) Grafikler
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

ax = axes[0]
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Ideal")
ax.errorbar(
    rel_q["ort_tahmin"],
    rel_q["gercek_oran"],
    yerr=[rel_q["gercek_oran"] - rel_q["gercek_CI95_alt"], rel_q["gercek_CI95_ust"] - rel_q["gercek_oran"]],
    fmt="o-",
    capsize=3,
    label="Quantile bin (%95 CI)",
)
ax.plot(rel_u["ort_tahmin"], rel_u["gercek_oran"], "s--", alpha=0.6, label="Uniform bin")
ax.set_xlabel("Ortalama tahmin edilen olasilik")
ax.set_ylabel("Gozlenen default orani")
ax.set_title("Reliability diagram (OOF)")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.hist(p[y == 0], bins=40, alpha=0.6, label="Gercek: default degil", density=True)
ax.hist(p[y == 1], bins=40, alpha=0.6, label="Gercek: default", density=True)
ax.axvline(p.mean(), color="k", linestyle=":", label=f"Ort. tahmin = {p.mean():.3f}")
ax.axvline(prevalence, color="r", linestyle=":", label=f"Gercek oran = {prevalence:.3f}")
ax.set_xlabel("Tahmin edilen olasilik")
ax.set_title("Tahmin dagilimi (sinifa gore)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.hist(p, bins=40, color="gray")
ax.set_xlabel("Tahmin edilen olasilik")
ax.set_ylabel("Musteri sayisi")
ax.set_title("Tahmin dagilimi (tum musteriler)")
ax.grid(alpha=0.3)

fig.suptitle("LR baseline - olasilik kalibrasyonu (OOF, test seti yok)", fontsize=10)
fig.tight_layout()


# --------------------------------------------------------------------------
# 6) Kaydet
# --------------------------------------------------------------------------
REPORT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(REPORT_DIR / "lr_baseline_calibration.png", dpi=150)
rel_q.to_csv(REPORT_DIR / "lr_baseline_reliability_quantile.csv", index=False)
rel_u.to_csv(REPORT_DIR / "lr_baseline_reliability_uniform.csv", index=False)
pd.DataFrame(
    {
        "metric": ["mean_pred", "prevalence", "brier", "brier_ref", "brier_skill", "ece", "mce",
                   "rel", "res", "unc", "slope", "intercept"],
        "value": [p.mean(), prevalence, brier, brier_ref, brier_skill, ece, mce,
                  rel_term, res_term, unc_term, slope, intercept],
    }
).to_csv(REPORT_DIR / "lr_baseline_calibration_summary.csv", index=False)
print(f"\nKaydedildi: {REPORT_DIR}")
