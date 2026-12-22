# NOVA BANK — Credit Default Risk: Decision Tree Baseline Report

**Durum:** TASLAK. `TODO[...]` ile işaretli yerler `notebooks/09_decision_tree_baseline.ipynb` çıktılarından doldurulacak. Bu raporda tahmini veya örnek sayı yoktur. Test seti hiçbir bölümde kullanılmamıştır.

---

## 1. Business Objective

NOVA BANK Risk Yönetimi, kredi başvurusu yapan müşterinin default etme olasılığını tahmin etmek istemektedir.

- **ML görevi:** İkili sınıflandırma ve olasılık tahmini (`loan_status`, 1 = default).
- **Bu raporun amacı:** Decision Tree'yi, Logistic Regression (LR) baseline ile aynı validation protokolünde değerlendirmek; overfitting davranışını, hata türlerini, eşik duyarlılığını, kontrollü hiperparametre optimizasyonunun etkisini ve modelin hangi özellikleri önemli gördüğünü belgelemek.
- **İş bakışı:** İki hata türü vardır. **False Negative (FN):** default edecek müşterinin düşük riskli sınıflandırılması (kredi kaybı riski). **False Positive (FP):** default etmeyecek müşterinin yüksek riskli sınıflandırılması (potansiyel müşteri kaybı). Bu rapor, FN'i azaltmanın FP olarak ne kadara mal olduğunu göstermeyi amaçlar; gerçek maliyet matrisi tanımlı olmadığı için nihai eşik **belirlenmemiştir**.
- **Rol:** Karar destek amaçlı model karşılaştırması. Üretime hazır bir model değildir.

## 2. Model Configuration

**Baseline**

```python
DecisionTreeClassifier(random_state=42, class_weight=None)
```

Diğer parametreler sklearn varsayılanıdır (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `criterion="gini"`); ağaç yapraklar saf olana kadar büyür.

**Optimized (Bölüm 8)**

| Parametre | Seçilen değer |
|---|---|
| `max_depth` | 12 |
| `min_samples_split` | 50 |
| `min_samples_leaf` | 1 |
| `criterion` | 'gini' |

**Preprocessing:** LR baseline ile aynı `build_preprocessor()` (ayrıntı: `baseline_model_report.md`, Bölüm 3). Preprocessing ve model tek sklearn `Pipeline` içindedir. Ağaç tabanlı modeller ölçeklemeye duyarlı değildir; aynı girdi, karşılaştırmanın adil olması içindir. Preprocessing sonrası özellik sayısı: TODO.

**Bu aşamada yok:** SMOTE, class weighting ve eşik optimizasyonu.

## 3. Validation Strategy

| Öğe | Değer |
|---|---|
| Train satır sayısı | 26064 |
| Default oranı (train) |  0.2182) |
| Grup sayısı | 5 |

- **Locked split:** DAY 02'deki train/test ayrımı korunmuştur; yalnızca train kullanılmıştır, test seti değerlendirilmemiştir.
- **CV:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Duplicate grupları fold'lar arasında bölünmez. Fold listesi bir kez üretilip tüm modellere (LR, DT baseline, DT optimized, GridSearch) **aynen** verilmiştir.
- **Gruplar:** TODO[grup tanımı: locked split'in ürettiği group bilgisi mi, özellik kolonlarının tamamı aynı olan satırlar mı; duplicate analizindeki tanımla aynı olduğunu doğrula].
- **Bütünlük kontrolleri:** Her fold'da train/validation satır ve grup kesişimi olmadığı, her satırın tam bir kez validation'da yer aldığı `assert` ile doğrulanmıştır. Preprocessing'in yalnızca fold-train'den öğrendiği, bağımsız bir kopyayla aynı validation dönüşümünü üretip karşılaştırarak doğrulanmıştır (`train_only_matches`: TODO).
- **OOF tahminleri:** Her satırın olasılığı, o satırı görmeyen bir modelden gelir.
- **Metrikler:** ROC-AUC, PR-AUC (Average Precision), Brier Score (birincil, eşikten bağımsız); Precision, Recall, F1 (ikincil, sabit 0.5 eşikle; optimal eşik değildir). `mean ± std` fold'lar üzerinden, `ddof=1`.

## 4. Baseline Results

Decision Tree baseline, 5 fold validation sonuçları. Kaynak: `dt_baseline_cv_summary.csv`.

| Metrik | Validation (mean ± std) | Not |
|---|---|---|
| ROC-AUC | 0.7812 ± 0.0187| |
| PR-AUC | 0.4573 ± 0.1512 | Rastgele referans ≈ prevalans |
| Brier Score | 0.1751 ± 0.0493 | Düşük = iyi |
| F1 @0.5 | 0.6114 ± 0.1231 | Eşik bağımlı |

**Doğrulama kontrolleri**

| Kontrol | Sonuç |
|---|---|
| Model hatasız fit oluyor mu? | Fit OK |
| Pipeline adımları korunuyor mu (`preprocessor` → `model`)? | OK |
| Train/validation satır ve grup kesişimi | OK |
| `predict_proba()` geçerli mi (şekil, [0,1], satır toplamı 1, sonlu)? | OK |
| Tüm train üzerinde derinlik / yaprak sayısı | 37  / 2195 |

## 5. Overfitting Analysis

Fold-train ve fold-validation skorları karşılaştırılmıştır. `kötüleşme` pozitifse validation, train'e göre daha kötüdür (yüksek-iyi metriklerde `train − val`, Brier'da `val − train`). Kaynak: `dt_baseline_overfitting_gap.csv`, `dt_baseline_train_vs_val.png`.

| Metrik | Train (mean) | Validation (mean) | Kötüleşme ± std |
|---|---|---|---|
| ROC-AUC |1.0 | 0.7812	 | 0.2188 |
| PR-AUC | 1.0 | 0.4573	 | 0.5427 |
| Brier Score | 0.0 | 0.1751	 | 0.1751 |
| F1 @0.5 | 1.0 | 0.6114	 | 0.3886 |

**Ağaç yapısı** (`dt_baseline_tree_structure.csv`): derinlik 37, yaprak sayısı 1891 , validation'da farklı olasılık değeri sayısı 26.


- Train skorları validation'a göre belirgin yüksekse ağaç train'i ezberliyordur (overfitting). Boyut: TODO.
- Tam büyütülmüş ağaçta train olasılıkları (çoğu zaman tamamı) 0 veya 1'dir; train Brier ve ROC-AUC bu nedenle iyimser olur ve model kalitesi olarak okunmamalıdır.
- Fold'lar arası std büyükse önce fold'lardaki grup yapısı ve default oranı farklarına bak.

## 6. OOF Error Analysis

OOF olasılıkları üzerinde, eşik 0.5 (optimal eşik değildir). Kaynak: `dt_vs_lr_confusion_summary.csv`, `dt_oof_confusion_roc_pr.png`, `dt_oof_probability_distribution.png`.

**Confusion matrix**

| | DT: Tahmin 0 | DT: Tahmin 1 | LR: Tahmin 0 | LR: Tahmin 1 |
|---|---|---|---|---|
| **Gerçek 0** | TN = 17400 | FP = 2978 | TN = 1591 | FP = 4095 |
| **Gerçek 1** | FN = 19557 | TP = 821 | FN = 2912 | TP = 2774 |



## 7. Threshold Analysis

OOF olasılıkları üzerinde, 0.20 – 0.30 – 0.40 – 0.50. **Eşikler deneysel olup banka politikası değildir; nihai eşik belirlenmemiştir.** Bu sonuçlar sonraki model karşılaştırmasında kullanılacaktır. Kaynak: `dt_threshold_table.csv`, `lr_threshold_table_0.2_0.5.csv`, `dt_optimized_threshold_table.csv`.

`ek_FP_per_ek_TP`: eşik bir üst değerden bu değere düşürülünce yakalanan her ek default için kaç ek yanlış alarm üretildiği (kaçırma maliyetini anlamak için).

**Decision Tree (baseline)**

| Eşik | Precision | Recall | F1 | FP | FN | Yüksek riskli oranı |
|---|---|---|---|---|---|---|
| 0.20 | 0.579 | 0.7202 | 0.6419 |2978 | 1591	 |0.2714	 |
| 0.30 | 0.579 | 0.7202	 | 0.6419	 | 2978	 | 1591 | 0.2714	 |
| 0.40 | 0.579 |0.7202	 |0.6419	 | 2978	 | 1591 | 0.2714	 |
| 0.50 | 0.579 | 0.7202	 | 0.6419	 | 2978	 | 1591 |0.2714	 |

**Decision Tree (optimized)** ve **Logistic Regression** için aynı tablolar.
| # | Eşik| Precision | Recall | F1 | FP | FN |  Yüksek riskli oranı | Ek FP / Ek TP |

| 0 | 0.2 | 0.5308 | 0.7353 | 0.6165 | 3696 | 1505  | 0.3022 | 0.0 |
| 1 | 0.3 | 0.6390 | 0.6571 | 0.6479 | 1950 | 0.3429 | 0.2243 | 0.0 |
| 2 | 0.4 | 0.7134 | 0.5718 | 0.6348 | 1306 | 2435  | 0.1748 | 0.0 |
| 3 | 0.5 | 0.7716 | 0.4879 | 0.5978 | 821 | 2912  | 0.1379 | 0.0 |


- Baseline ağaçta olasılıklar çoğunlukla 0/1 ise 0.20–0.50 arası eşikler **aynı sonucu** verir; bu eşiklerin eşdeğer olduğu değil, ağacın olasılık tahmininin kaba olduğu anlamına gelir. 
- Eşik düştükçe FN'deki azalma ve FP'deki artış: 0.0308. Ek yakalanan default başına ek yanlış alarm: 0.0148.
- Gerçek FN/FP maliyet oranı bankadan gelene kadar eşik seçimi açık kalmıştır.

## 8. Hyperparameter Optimization

**Yöntem:** `GridSearchCV`, `cv=` Bölüm 3'teki group-aware fold listesi. Pipeline her fold'da yeniden fit edilir (preprocessing dahil). Test seti kullanılmaz; SMOTE ve class weighting yoktur.

```python
param_grid = {
    "model__max_depth": [3, 5, 8, 12, None],
    "model__min_samples_split": [2, 10, 50],
    "model__min_samples_leaf": [1, 5, 20],
    "model__criterion": ["gini", "entropy"],
}
```

90 kombinasyon × 5 fold = 450 fit. **Birincil seçim ölçütü:** TODO[REFIT_METRIC: PR-AUC / ROC-AUC / Brier; seçim gerekçesi]. Diğer metrikler de raporlanmıştır.

**Seçilen parametreler:** TODO (`dt_best_params.json`).

**En iyi 10 kombinasyon** (`dt_gridsearch_results.csv`): TODO[parametreler, validation PR-AUC ± std, ROC-AUC, Brier, train-validation farkı]. En iyi birkaç kombinasyon fold std'si içinde birbirine yakınsa, en yüksek skor yerine **en basit** ağaç tercih edilebilir: TODO.

**Baseline vs Optimized** (aynı fold'lar; `dt_baseline_vs_optimized.csv`)

| Metrik | Baseline validation | Optimized validation | Baseline kötüleşme | Optimized kötüleşme |
|---|---|---|---|---|
| ROC-AUC | 0.7812 ± 0.0187O | 0.8676 ± 0.0097 | 0.2188	 | 0.0683 |
| PR-AUC | 0.4573 ± 0.1512	 | 0.7611 ± 0.0667	 | 0.5427	 | 0.1221 |
| Brier Score | 0.1751 ± 0.0493 | 0.0752 ± 0.0331	 | 0.1751	 | 0.0216 |
| F1 @0.5 | 0.6114 ± 0.1231 | 0.7470 ± 0.0442	 | 0.3886	 | 0.0816 |


## 9. Feature Importance

Decision Tree `feature_importances_` (impurity azalması, toplamı 1); fold'larda ayrı fit edilen ağaçların ortalaması ± std'si. Kaynak: `dt_baseline_feature_importance.csv`, `dt_optimized_feature_importance.csv`, `dt_feature_importance_top10.png`.

**En önemli 10 özellik (optimized; baseline ayrıca karşılaştırıldı)**

| Rank | Feature | Mean | Std | Sign Consistent |
| :-: | :--- | :-: | :-: | :-: |
| **1** | `num__loan_percent_income` | **0.2300** | 0.0186 | True |
| **2** | `num__loan_int_rate` | **0.1628** | 0.0126 | True |
| **3** | `cat__person_home_ownership_RENT` | **0.1329** | 0.0049 | True |
| 4 | `num__person_income` | 0.1327 | 0.0228 | True |
| 5 | `num__person_emp_length` | 0.0597 | 0.0052 | True |
| 6 | `num__person_age` | 0.0409 | 0.0063 | True |
| 7 | `num__loan_amnt` | 0.0392 | 0.0039 | True |
| 8 | `cat__loan_intent_MEDICAL` | 0.0339 | 0.0018 | True |
| 9 | `cat__loan_intent_DEBTCONSOLIDATION` | 0.0284 | 0.0032 | True |
| 10 | `cat__loan_grade_D` | 0.0266 | 0.0023 | True |

### En Önemli 10 Özellik - DT Optimized

| Rank | Feature | Mean | Std | Sign Consistent |
| :-: | :--- | :-: | :-: | :-: |
| **1** | `num__loan_percent_income` | **0.2904** | 0.0250 | True |
| **2** | `cat__person_home_ownership_RENT` | **0.1862** | 0.0114 | True |
| **3** | `num__loan_int_rate` | **0.1685** | 0.0163 | True |
| 4 | `num__person_income` | 0.1062 | 0.0384 | True |
| 5 | `cat__loan_intent_MEDICAL` | 0.0422 | 0.0028 | True |
| 6 | `cat__loan_grade_D` | 0.0364 | 0.0040 | True |
| 7 | `num__person_emp_length` | 0.0363 | 0.0059 | True |
| 8 | `cat__loan_intent_DEBTCONSOLIDATION` | 0.0350 | 0.0052 | True |
| 9 | `cat__loan_grade_C` | 0.0317 | 0.0142 | True |
| 10 | `num__person_age` | 0.0137 | 0.0057 | True |

**Yorum sınırları**
- Feature importance **nedensellik göstermez**; bir özelliğin önemli olması, onun default'a neden olduğu anlamına gelmez.
- Impurity tabanlı önem, sürekli ve çok değerli özellikleri öne çıkarma eğilimindedir; ilişkili özellikler (ör. yaş ve kredi geçmişi uzunluğu, gelir ve kredi/gelir oranı) arasında önem paylaşılır veya kayar.
- LR katsayısı işaretli ve doğrusal bir ilişkiyi (ölçeklenmiş / log dönüşümlü uzayda), ağaç önemi ise işaretsiz ve doğrusal olmayan kullanımı ölçer; doğrudan eşdeğer değildirler, yalnızca sıralamalar karşılaştırılmıştır.

## 10. Logistic Regression vs Decision Tree

Aynı fold'lar, aynı metrikler, 5 fold `mean ± std`. Değerler notebook'un hesapladığı gerçek sonuçlardır. Kaynak: `lr_vs_dt_final_comparison.csv`.

| Metrik | Logistic Regression | Decision Tree (baseline) | Decision Tree (optimized) | DT optimized, nested CV |
| `roc_auc` | 0.8308 ± 0.0179 | 0.7812 ± 0.0187 | **0.8676 ± 0.0097** |
| `pr_auc` | 0.6353 ± 0.1478 | 0.4573 ± 0.1512 | **0.7611 ± 0.0667** |
| `brier` *(düşük daha iyi)* | 0.1095 ± 0.0422 | 0.1751 ± 0.0493 | **0.0752 ± 0.0331** |
| `f1_0.5` | 0.5144 ± 0.2202 | 0.6114 ± 0.1231 | **0.7470 ± 0.0442** |

- **Fold bazında eşleştirilmiş fark (DT − LR, mean ± std):** TODO. Fark fold std'sine göre küçükse "ölçülebilir fark yok" yaz; beş fold ve bağımsız olmayan örneklerle resmi anlamlılık iddiası yapılmaz.
- **Hata türleri:** Bölüm 6'ya bakınız.


## 11. Limitations

1. **Eşik bağımlı metrikler:** Precision, Recall ve F1 sabit 0.5 eşiğe bağlıdır; nihai eşik belirlenmemiştir ve gerçek FN/FP maliyet matrisi yoktur.
2. **Olasılık kalitesi:** Ağaç olasılıkları kabadır (özellikle tam büyütülmüş ağaçta 0/1); kalibrasyon analizi bu raporda yapılmamıştır.
3. **Optimizasyon yanlılığı:** Optimized skorlar, parametrelerin seçildiği fold'larla ölçüldüğü için iyimserdir; nested CV yapılmadıysa ek belirsizlik vardır.
4. **Sınırlı arama:** Tek bir grid tarandı; `class_weight` ve SMOTE bilinçli olarak dışarıda bırakıldı. Daha geniş arama (örn. `ccp_alpha`, `max_features`) denenmedi.
5. **Importance sınırları:** Önem değerleri nedensellik göstermez, ilişkili özelliklerde kayabilir ve impurity yanlılığı taşır; permutation importance kullanılmadı.
6. **Segment analizleri:** Küçük segmentlerdeki farklar (`dusuk_n`) istatistiksel olarak güvenilir değildir.
7. **Duplicate tanımı:** Grup tanımı duplicate analizindeki varsayıma bağlıdır.
8. **Tek veri seti, tek zaman dilimi:** Dağılım kayması ve zamansal doğrulama değerlendirilmemiştir.
9. **Test seti** değerlendirilmemiştir; tüm sayılar train CV/OOF kaynaklıdır.

## 12. Next Steps

Aşağıdakiler henüz uygulanmamış önerilerdir; sonuçlara göre önceliklendirilmelidir.

1. **Kalibrasyon:** DT ve LR OOF olasılıkları için reliability diyagramı ve Brier ayrışımı; gerekirse CV içinde (nested) Sigmoid/Isotonic kalibrasyon.
2. **Eşik kararı için girdiler:** Bankadan FN/FP maliyet oranı ve risk iştahı alınması; eşik seçiminin ayrı bir politika kararı olarak onaylanması. Bu rapordaki eşik tabloları sonraki model karşılaştırmasında referans olarak kullanılacaktır.
3. **Sonraki algoritma:** Random Forest (bagging), ardından XGBoost; aynı locked split, aynı fold'lar ve aynı metriklerle.
4. **Önem analizi derinleştirme:** Permutation importance ve (sığ bir ağaçta) ana karar kurallarının incelenmesi.
5. **Test seti:** Model ve eşik kararı kilitlendikten sonra tek seferlik bağımsız değerlendirme.

---

## Ek: Kaynak Dosyalar (`reports/`)

| İçerik | Dosya |
|---|---|
| Baseline CV | `dt_baseline_cv_summary.csv`, `dt_baseline_cv_val_per_fold.csv`, `dt_baseline_cv_train_per_fold.csv` |
| Overfitting | `dt_baseline_overfitting_gap.csv`, `dt_baseline_tree_structure.csv`, `dt_baseline_train_vs_val.png` |
| OOF tahminleri | `dt_lr_oof_predictions.csv` |
| Hata analizi | `dt_vs_lr_confusion_summary.csv`, `dt_missed_vs_caught_numeric.csv`, `dt_missed_vs_caught_categorical.csv`, `dt_vs_lr_segment_errors.csv`, `dt_vs_lr_error_overlap.csv` |
| Grafikler | `dt_oof_confusion_roc_pr.png`, `dt_oof_probability_distribution.png`, `dt_feature_importance_top10.png` |
| Eşik analizi | `dt_threshold_table.csv`, `lr_threshold_table_0.2_0.5.csv`, `dt_optimized_threshold_table.csv` |
| Optimizasyon | `dt_gridsearch_results.csv`, `dt_best_params.json`, `dt_baseline_vs_optimized.csv`, `dt_optimized_cv_val_per_fold.csv`, `dt_optimized_overfitting_gap.csv`, `dt_nested_cv_val_per_fold.csv` (nested çalıştıysa) |
| Feature importance | `dt_baseline_feature_importance.csv`, `dt_optimized_feature_importance.csv`, `dt_vs_lr_importance_comparison.csv` |
| LR vs DT | `lr_vs_dt_final_comparison.csv` |
| Kod | `notebooks/09_decision_tree_baseline.ipynb`, `src/modeling.py` |
