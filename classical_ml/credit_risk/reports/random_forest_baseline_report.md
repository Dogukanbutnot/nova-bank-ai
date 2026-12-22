# NOVA BANK — Credit Default Risk: Random Forest Report (DAY 05)

**Durum:** TASLAK. `TODO[...]` ile işaretli yerler `notebooks/10_random_forest_baseline.ipynb` çıktılarından doldurulacak. Bu raporda tahmini veya örnek sayı yoktur. Test seti hiçbir bölümde kullanılmamıştır.

---

## 1. Business Objective

NOVA BANK Risk Yönetimi, kredi başvurusu yapan müşterinin default etme olasılığını tahmin etmek istemektedir (`loan_status`, 1 = default).

- **Bu raporun amacı:** Random Forest'ı, Logistic Regression (LR) ve Decision Tree (DT) ile **aynı validation protokolünde** değerlendirmek; overfitting, OOB tahmininin güvenilirliği, hata türleri, hiperparametre optimizasyonu, class weighting ve özellik önemlerini belgelemek.
- **İş bakışı:** False Negative (FN), default edecek müşterinin düşük riskli sınıflandırılmasıdır (kredi kaybı riski). False Positive (FP), default etmeyecek müşterinin yüksek riskli sınıflandırılmasıdır (potansiyel müşteri kaybı). Gerçek maliyet matrisi tanımlı olmadığı için **nihai eşik belirlenmemiştir**.
- **Rol:** Karar destek amaçlı model karşılaştırması; üretime hazır model değildir.

## 2. Model Configuration ve Teorik Arka Plan

**Random Forest nedir:** Çok sayıda karar ağacının topluluğu (ensemble). Her ağaç, eğitim verisinden bootstrap (yerine koyarak) örneklenmiş bir alt kümeyle eğitilir (bagging) ve her bölünmede yalnızca rastgele seçilmiş bir özellik alt kümesine bakar (`max_features`). Bu iki rastgelelik ağaçları birbirinden ilişkisizleştirir; tahminlerin ortalaması tek bir ağaca göre varyansı düşürür ve tam büyütülmüş tek ağacın overfitting eğilimini azaltır. Sınıf olasılığı, ağaçların olasılık tahminlerinin ortalamasıdır; bu yüzden tek ağaca göre daha ince taneli olasılık üretir.

**OOB (out-of-bag):** Her bootstrap örneği, eğitim satırlarının yaklaşık üçte birini (≈ %36.8) dışarıda bırakır. Bir satırın OOB tahmini, onu eğitimde görmeyen ağaçların ortalamasıyla yapılır; böylece ayrı bir validation setine gerek kalmadan genelleme tahmini elde edilir. Sınırı: bootstrap grup bilgisini bilmez (Bölüm 6).

**Importance:** Impurity tabanlı önem, sürekli ve çok değerli özellikleri öne çıkarma eğilimindedir ve eğitim verisine dayanır; permutation importance, validation verisinde bir özelliği karıştırarak skor düşüşünü ölçer, ancak ilişkili özelliklerde birbirini maskeleyebilir. İkisi de nedensellik göstermez.

**Baseline**

```python
RandomForestClassifier(
    n_estimators=300,
    class_weight=None,
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)
```

Diğer parametreler sklearn varsayılanıdır (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features="sqrt"`, `bootstrap=True`, `criterion="gini"`).

**Optimized (Bölüm 8):** TODO[seçilen parametreler; `rf_best_params.json`]

**Preprocessing:** LR baseline ile aynı `build_preprocessor()` (ayrıntı: `baseline_model_report.md`, Bölüm 3). Preprocessing ve model tek `Pipeline` içindedir. Preprocessing sonrası özellik sayısı: TODO.

**Karşılaştırma modelleri:** LR baseline; Decision Tree — TODO[optimized mi baseline mı kullanıldı; `dt_best_params.json` parametreleri].

## 3. Validation Strategy

| Öğe | Değer |
|---|---|
| Train satır sayısı | TODO |
| Default oranı (train) | TODO (≈ %21.8) |
| Grup sayısı | TODO |

- **Locked split:** DAY 02'deki train/test ayrımı korunmuştur; yalnızca train kullanılmıştır.
- **CV:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Duplicate grupları fold'lar arasında bölünmez. Fold listesi bir kez üretilip LR, DT ve RF dahil tüm modellere ve aramalara **aynen** verilmiştir. Satır ve grup kesişimi olmadığı `assert` ile doğrulanmıştır.
- **Gruplar:** TODO[grup tanımı: locked split'in group bilgisi mi, özellik kolonlarının tamamı aynı olan satırlar mı; duplicate analizindeki tanımla aynı olduğunu doğrula].
- **Sızıntı kontrolü:** Pipeline her fold'da yeniden fit edilir; preprocessing'in yalnızca fold-train'den öğrendiği doğrulanmıştır (`train_only_matches`: TODO).
- **Metrikler:** ROC-AUC, PR-AUC, Brier Score (birincil, eşikten bağımsız); Precision, Recall, F1 (ikincil, sabit 0.5 eşikle; optimal eşik değildir). `mean ± std` fold'lar üzerinden, `ddof=1`.

## 4. Baseline Results (Teslimat 1: Random Forest CV sonuçları)

Kaynak: `rf_baseline_cv_summary.csv`, `rf_baseline_cv_val_per_fold.csv`.

| Metrik | Validation (mean ± std) | Not |
|---|---|---|
| ROC-AUC | TODO | |
| PR-AUC | TODO | Rastgele referans ≈ prevalans |
| Brier Score | TODO | Düşük = iyi; sabit prevalans referansı = TODO[p(1-p)] |
| Precision @0.5 | TODO | Eşik bağımlı |
| Recall @0.5 | TODO | Eşik bağımlı |
| F1 @0.5 | TODO | Eşik bağımlı |

**Doğrulama kontrolleri:** fit hatasız mı TODO; ağaç sayısı / ortalama derinlik (maks) TODO; `predict_proba` geçerli (şekil, [0,1], satır toplamı 1, sonlu) TODO.

## 5. Overfitting Analysis

`kötüleşme` pozitifse validation, train'e göre daha kötüdür (yüksek-iyi metriklerde `train − val`, Brier'da `val − train`). Kaynak: `rf_baseline_overfitting_gap.csv`, `three_model_overfitting_gap.csv`, `rf_baseline_train_vs_val.png`.

| Metrik | Train in-sample (mean) | Validation (mean) | Kötüleşme ± std |
|---|---|---|---|
| ROC-AUC | TODO | TODO | TODO |
| PR-AUC | TODO | TODO | TODO |
| Brier Score | TODO | TODO | TODO |
| Precision @0.5 | TODO | TODO | TODO |
| Recall @0.5 | TODO | TODO | TODO |
| F1 @0.5 | TODO | TODO | TODO |

**Üç modelin kötüleşmesi (yan yana):** LR TODO | DT TODO | RF TODO.

**Değerlendirme (sonuçlara göre doldur):**
- Random Forest'ta in-sample train skorları, ağaçların kendi eğitim örneklerini görmesi nedeniyle çoğunlukla çok iyimserdir; bu skorlar model kalitesi olarak okunmamalı, yalnızca validation skorlarıyla farkın boyutu yorumlanmalıdır. Gözlem: TODO.
- Fold'lar arası std: TODO. Std büyükse önce fold'lardaki grup yapısı ve default oranı farklarına bak.

## 6. OOB ve CV Karşılaştırması (Teslimat 2)

Fold-train satırları üzerindeki OOB skoru, aynı fold'un group-aware validation skoruyla (referans) karşılaştırılmıştır. Kaynak: `rf_oob_vs_cv.csv`, `rf_oob_optimism.csv`, `rf_baseline_oob_per_fold.csv`.

| Metrik | Train in-sample | OOB (fold-train) | CV validation | OOB iyimserliği (± std) |
|---|---|---|---|---|
| ROC-AUC | TODO | TODO | TODO | TODO |
| PR-AUC | TODO | TODO | TODO | TODO |
| Brier Score | TODO | TODO | TODO | TODO |
| Precision @0.5 | TODO | TODO | TODO | TODO |
| Recall @0.5 | TODO | TODO | TODO | TODO |
| F1 @0.5 | TODO | TODO | TODO | TODO |

`OOB iyimserliği` pozitifse OOB, CV validation'dan daha iyi görünüyor demektir (Brier'da `val − OOB`). Hiç out-of-bag kalmayan satır oranı: TODO.

**Yorum (sonuçlara göre doldur):**
- OOB, CV'ye yakınsa OOB hızlı ve ek veri gerektirmeyen güvenilir bir genelleme tahmini olarak kullanılabilir. Gözlem: TODO.
- OOB belirgin iyimserse, bootstrap'in grup bilgisini bilmemesi etkili olabilir: aynı gruptaki (duplicate) satırlar bir ağacın hem in-bag hem out-of-bag kısmına düşebilir ve OOB skorunu şişirir. Bu durumda **group-aware CV referans alınmalıdır**. Fark bu açıklamayla tutarlı mı: TODO.

## 7. OOF Error Analysis

OOF olasılıkları üzerinde (her satırın tahmini, o satırı görmeyen bir modelden), eşik 0.5 (optimal eşik değildir). Kaynak: `rf_three_model_confusion_summary.csv`, `rf_three_model_oof_predictions.csv`, `rf_oof_confusion_roc_pr.png`.

**Confusion matrix (RF baseline)**

| | Tahmin 0 | Tahmin 1 |
|---|---|---|
| **Gerçek 0** | TN = TODO | FP = TODO |
| **Gerçek 1** | FN = TODO | TP = TODO |

**Üç model, hata sayıları (@0.5)**

| Model | FN | FNR | FP | FPR |
|---|---|---|---|---|
| Logistic Regression | TODO | TODO | TODO | TODO |
| Decision Tree | TODO | TODO | TODO | TODO |
| Random Forest (baseline) | TODO | TODO | TODO | TODO |

Toplam default: TODO | toplam default olmayan: TODO.

**Eğriler (pooled OOF):** AUC — LR TODO, DT TODO, RF TODO. AP — LR TODO, DT TODO, RF TODO; prevalans referansı TODO. RF olasılık dağılımı: TODO[iki sınıfın ayrışması, uçlarda yığılma].

**Model hangi riskli müşterileri kaçırıyor?** (`rf_missed_vs_caught_numeric.csv`, `rf_missed_vs_caught_categorical.csv`, `rf_vs_lr_segment_errors.csv`)
- Kaçırılan (FN) ile yakalanan (TP) default'lar arasında en belirgin sayısal farklar: TODO[|SMD|'ye göre ilk özellikler, medyanlarla birlikte].
- Kategori bazında kaçırma oranı (FNR) en yüksek olanlar: TODO.
- Segment profilleri (yaş, gelir çeyreği, kredi miktarı çeyreği, kredi amacı): TODO. `dusuk_n` işaretli segmentlerdeki farklar bulgu olarak sunulmamıştır.
- Bunlar **hipotezdir**, nedensel açıklama değildir.

**Hata türleri arasındaki fark:** TODO[hangi model daha çok FN/FP üretiyor]. Hata kesişimi (`rf_vs_lr_error_overlap.csv`, `rf_vs_dt_error_overlap.csv`): FN için yalnızca A / yalnızca RF / ikisi de = TODO (Jaccard TODO); FP için TODO (Jaccard TODO).

**Eşik analizi (deneysel; banka politikası değildir, nihai eşik belirlenmemiştir).** Kaynak: `rf_threshold_table.csv`, `rf_optimized_threshold_table.csv`.

| Eşik | Precision | Recall | F1 | FP | FN | Yüksek riskli oranı |
|---|---|---|---|---|---|---|
| 0.20 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.30 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.40 | TODO | TODO | TODO | TODO | TODO | TODO |
| 0.50 | TODO | TODO | TODO | TODO | TODO | TODO |

Yorum: eşik düştükçe FN'deki azalma ve FP'deki artış TODO; ek yakalanan default başına ek yanlış alarm (`ek_FP_per_ek_TP`) TODO. Optimized RF için aynı tablo: TODO.

## 8. Hyperparameter Optimization (Teslimat 3)

**Yöntem:** `RandomizedSearchCV`, `cv=` Bölüm 3'teki group-aware fold listesi; pipeline her fold'da yeniden fit edilir (preprocessing dahil). Test seti kullanılmaz. Aramada `class_weight=None` ve ağaç sayısı (300) sabittir.

```python
param_dist = {
    "model__max_depth": [None, 8, 12, 16, 24],
    "model__min_samples_leaf": [1, 2, 5, 10, 20],
    "model__min_samples_split": [2, 10, 20],
    "model__max_features": ["sqrt", "log2", 0.3, 0.5],
    "model__max_samples": [None, 0.5, 0.8],
}
```

900 kombinasyonluk uzaydan `n_iter = TODO` deneme; TODO × 5 fold fit. **Birincil seçim ölçütü:** TODO[REFIT_METRIC: PR-AUC / ROC-AUC / Brier; seçim gerekçesi]. Rastgele arama uzayı taramadığı için daha iyi bir kombinasyonun kaçmış olma olasılığı vardır.

**Seçilen parametreler:** TODO (`rf_best_params.json`).

**En iyi 10 kombinasyon** (`rf_random_search_results.csv`): TODO[parametreler, validation PR-AUC ± std, ROC-AUC, Brier, train-validation farkı]. En iyi birkaç kombinasyon fold std'si içinde birbirine yakınsa, en basit/en hızlı model tercih edilebilir: TODO.

**Baseline vs Optimized** (aynı fold'lar; `rf_baseline_vs_optimized.csv`)

| Metrik | Baseline val | Optimized val | Baseline kötüleşme | Optimized kötüleşme | Optimized OOB |
|---|---|---|---|---|---|
| ROC-AUC | TODO | TODO | TODO | TODO | TODO |
| PR-AUC | TODO | TODO | TODO | TODO | TODO |
| Brier Score | TODO | TODO | TODO | TODO | TODO |
| Precision @0.5 | TODO | TODO | TODO | TODO | TODO |
| Recall @0.5 | TODO | TODO | TODO | TODO | TODO |
| F1 @0.5 | TODO | TODO | TODO | TODO | TODO |

**Seçim yanlılığı uyarısı:** Parametreler aynı fold'larda seçildiği için optimized validation skorları iyimserdir; bu çalışmada nested CV yapılmamıştır. Fark fold std'si içindeyse "ölçülebilir fark yok" yazılır.

## 9. Class Weighting

Optimize parametrelerle `class_weight`: `None`, `"balanced"`, `"balanced_subsample"`. Kaynak: `rf_class_weight_comparison.csv`.

| class_weight | ROC-AUC | PR-AUC | Brier | Precision @0.5 | Recall @0.5 | F1 @0.5 | FN @0.5 | FP @0.5 | Ort. tahmin olasılığı |
|---|---|---|---|---|---|---|---|---|---|
| None | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| balanced | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| balanced_subsample | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Gerçek default oranı (karşılaştırma için): TODO.

**Yorum çerçevesi:** Ağırlıklandırma azınlık sınıfının hatasını pahalı yapar ve olasılıkları yukarı kaydırır; bu bir eşik kaymasına benzer. Beklenen etki: Recall artar, Precision düşer, Brier ve ortalama tahmin olasılığı gerçek orandan uzaklaşabilir. Bu yüzden @0.5 metrikleri ağırlıksız modelle doğrudan kıyaslanmamalı; eşikten bağımsız ROC-AUC ve PR-AUC daha adil bir kıyas verir. Gözlem: TODO. Olasılığın güvenilirliği önemliyse ağırlıklandırma kalibrasyon açısından ek analiz gerektirir (Bölüm 12).

## 10. Feature ve Permutation Importance (Teslimat 4)

Kaynak: `rf_feature_importance_impurity.csv`, `rf_permutation_importance.csv`, `rf_importance_vs_permutation_raw.csv`, `rf_feature_and_permutation_importance.png`. Optimized RF, fold'larda ayrı fit edilmiştir.

**En önemli 10 özellik, impurity (dönüştürülmüş özellik düzeyi, fold ort. ± std)**

| Sıra | Özellik | Önem (ort. ± std) |
|---|---|---|
| 1 | TODO | TODO |
| 2 | TODO | TODO |
| … | … | … |
| 10 | TODO | TODO |

**Permutation importance (ham kolonlar, fold-validation, skor düşüşü)**

| Sıra | Özellik | PR-AUC düşüşü (ort. ± std) | ROC-AUC düşüşü | Pozitif fold sayısı |
|---|---|---|---|---|
| 1 | TODO | TODO | TODO | TODO/5 |
| … | … | … | … | … |

**İki yöntemin karşılaştırması (ham özellik düzeyi):** TODO[sıra farkı büyük olanlar ve olası nedeni: impurity yanlılığı mı, ilişkili özelliklerde maskeleme mi]. Permutation düşüşü sıfıra yakın veya negatif olan özellikler: TODO (modelin skoruna doğrulanabilir katkısı yok ya da başka özellikle maskeleniyor).

**Yorum sınırları**
- Önem değerleri **nedensellik göstermez**; bir özelliğin önemli olması onun default'a neden olduğu anlamına gelmez.
- İlişkili özellikler (ör. yaş ve kredi geçmişi uzunluğu, gelir ve kredi/gelir oranı) arasında önem paylaşılır; tek tek yorumlanmamalıdır.
- Permutation importance, karıştırılan özelliğin değer kombinasyonlarını gerçekçi olmayan hale getirebilir (ilişkili özelliklerde).

## 11. Üç Modelin Karşılaştırması (Teslimat 5)

Aynı fold'lar, aynı metrikler, 5 fold `mean ± std`. Kaynak: `three_model_comparison.csv`, `all_variants_comparison.csv`. Optimized modeller parametrelerini aynı fold'larda seçtiği için iyimserdir. Precision / Recall / F1 sabit 0.5 eşiğe bağlıdır.

| Metrik | Logistic Regression | Decision Tree (TODO: baseline/optimized) | Random Forest (optimized) |
|---|---|---|---|
| ROC-AUC | TODO | TODO | TODO |
| PR-AUC | TODO | TODO | TODO |
| Brier Score | TODO | TODO | TODO |
| Precision @0.5 | TODO | TODO | TODO |
| Recall @0.5 | TODO | TODO | TODO |
| F1 @0.5 | TODO | TODO | TODO |

**Tüm varyantlar** (RF baseline, optimized, balanced, balanced_subsample dahil): TODO[`all_variants_comparison.csv`'den].

**Fold bazında eşleştirilmiş fark** (RF optimized − LR; RF optimized − DT; mean ± std): TODO. Fark fold std'sine göre küçükse "ölçülebilir fark yok" yazılır; beş fold ve bağımsız olmayan örneklerle resmi anlamlılık iddiası yapılmaz.

**Hata sayıları (OOF, @0.5)** (`three_model_confusion_oof.csv`): TODO.

**Genel değerlendirme:** TODO[performans, olasılık kalitesi (Brier), overfitting, yorumlanabilirlik ve maliyet (eğitim/tahmin süresi) birlikte].

## 12. Limitations ve Next Steps

**Limitations**
1. **Eşik bağımlı metrikler:** Precision, Recall ve F1 sabit 0.5 eşiğe bağlıdır; gerçek FN/FP maliyet matrisi yoktur, nihai eşik belirlenmemiştir.
2. **Optimizasyon yanlılığı:** Optimized skorlar, parametrelerin seçildiği fold'larla ölçüldüğü için iyimserdir; nested CV yapılmamıştır. Rastgele arama uzayı eksiksiz taramaz.
3. **OOB ve gruplar:** OOB tahmini grup bilgisini bilmez; duplicate yapısı OOB'yi şişirebilir. Referans group-aware CV'dir.
4. **Class weighting:** Olasılıkları kaydırır; kalibrasyon analizi bu raporda yapılmamıştır.
5. **Kalibrasyon:** Random Forest olasılıkları (özellikle uçlarda) kalibre olmayabilir; reliability diyagramı çıkarılmamıştır.
6. **Importance sınırları:** Nedensellik göstermez; ilişkili özelliklerde kayar veya maskelenir.
7. **Segment analizleri:** Küçük segmentlerdeki farklar (`dusuk_n`) istatistiksel olarak güvenilir değildir.
8. **Duplicate tanımı ve veri kapsamı:** Grup tanımı duplicate analizindeki varsayıma bağlıdır; tek veri seti, tek zaman dilimi; dağılım kayması değerlendirilmemiştir.
9. **Test seti** değerlendirilmemiştir; tüm sayılar train CV/OOF kaynaklıdır.

**Next Steps** (henüz uygulanmamış öneriler; sonuçlara göre önceliklendirilmelidir)
1. **Kalibrasyon:** LR, DT ve RF OOF olasılıkları için reliability diyagramı ve Brier ayrışımı; gerekirse CV içinde (nested) Sigmoid/Isotonic kalibrasyon.
2. **Eşik kararı için girdiler:** Bankadan FN/FP maliyet oranı ve risk iştahı alınması; eşiğin ayrı bir politika kararı olarak onaylanması. Bu rapordaki eşik tabloları sonraki model karşılaştırmasında referans olarak kullanılacaktır.
3. **Sonraki algoritma:** Gradient boosting (XGBoost / LightGBM), aynı locked split, aynı fold'lar ve aynı metriklerle.
4. **Daha sağlam model seçimi:** Nested CV veya tekrarlı CV ile optimized sonuçların yanlılıktan arındırılması.
5. **Test seti:** Model ve eşik kararı kilitlendikten sonra tek seferlik bağımsız değerlendirme.

---

## Ek: Kaynak Dosyalar (`reports/`)

| İçerik | Dosya |
|---|---|
| Baseline CV | `rf_baseline_cv_summary.csv`, `rf_baseline_cv_val_per_fold.csv`, `rf_baseline_cv_train_per_fold.csv` |
| Overfitting | `rf_baseline_overfitting_gap.csv`, `three_model_overfitting_gap.csv`, `rf_baseline_train_vs_val.png` |
| OOB vs CV | `rf_oob_vs_cv.csv`, `rf_oob_optimism.csv`, `rf_baseline_oob_per_fold.csv` |
| OOF ve hata analizi | `rf_three_model_oof_predictions.csv`, `rf_three_model_confusion_summary.csv`, `rf_missed_vs_caught_numeric.csv`, `rf_missed_vs_caught_categorical.csv`, `rf_vs_lr_segment_errors.csv`, `rf_vs_lr_error_overlap.csv`, `rf_vs_dt_error_overlap.csv`, `rf_oof_confusion_roc_pr.png` |
| Eşik analizi | `rf_threshold_table.csv`, `rf_optimized_threshold_table.csv` |
| Optimizasyon | `rf_random_search_results.csv`, `rf_best_params.json`, `rf_baseline_vs_optimized.csv`, `rf_optimized_cv_val_per_fold.csv`, `rf_optimized_overfitting_gap.csv` |
| Class weighting | `rf_class_weight_comparison.csv` |
| Importance | `rf_feature_importance_impurity.csv`, `rf_permutation_importance.csv`, `rf_importance_vs_permutation_raw.csv`, `rf_feature_and_permutation_importance.png` |
| Üç model | `three_model_comparison.csv`, `all_variants_comparison.csv`, `three_model_confusion_oof.csv` |
| Kod | `notebooks/10_random_forest_baseline.ipynb`, `src/modeling.py` |
