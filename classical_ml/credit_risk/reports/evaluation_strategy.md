# NOVA BANK – Evaluation Strategy (Credit Risk)

Metrik seçimi, maliyet analizi, eşik belirleme, çapraz doğrulama, model karşılaştırma ve final değerlendirme.

> Maliyet rakamları (LGD, faiz marjı, maliyet oranı) varsayımsaldır. Gerçek değerleri Risk Management vermelidir. Örnekler, veri setindeki yaklaşık %22 default oranına göre kurulmuştur.

## 1. Metric Selection

| Metrik | Neden kullanıyoruz |
| --- | --- |
| **ROC-AUC** | Eşikten bağımsız, genel sıralama gücü |
| **PR-AUC** | Default sınıfının performansı, precision ile birlikte |
| **Recall** | Kaçırılan default miktarı (en pahalı hata) |
| **Precision** | Gereksiz reddedilen iyi müşteri miktarı |
| **F1** | Tek sayıda özet. Eşik seçildikten sonra, ikincil olarak |
| **Brier score + calibration curve** | Olasılıkların güvenilirliği |
| **Expected cost** | Seçilen eşikte toplam parasal sonuç (asıl iş metriği) |

### Accuracy neden kredi riski tahmininde tek başına yeterli değil?

Veride %78,2 non-default var. Hepsine "ödeyecek" diyen, hiçbir default'u yakalamayan bir model bile yaklaşık %78 accuracy alır. Accuracy, iki hata türünü eşit sayar ama FN ve FP maliyetleri çok farklıdır. Ayrıca hangi hatanın yapıldığını göstermez.

### Recall %90 olduğunda bu banka açısından ne ifade eder?

Gerçekten default edecek 100 müşteriden 90'ı yakalanıyor, 10'u kaçıyor. 1.000 başvuruda yaklaşık 218 default olduğundan, 196'sı yakalanır, 22'si kredi alıp ödemez. Ama tek başına yanıltıcıdır, çünkü herkesi "riskli" desek recall %100 olur. Precision olmadan yorumlanmaz. Örneğin precision %50 ise yaklaşık 392 kişi işaretlenir, bunların 196'sı aslında iyi müşteridir.

### ROC-AUC ile PR-AUC arasındaki fark nedir?

- **ROC-AUC**, rastgele seçilen bir default müşterinin skorunun rastgele seçilen bir non-default müşteriden yüksek olma olasılığıdır. FPR'ın paydası büyük sınıf (non-default) olduğundan, çok sayıda yanlış alarm FPR'ı az oynatır. Bu yüzden ROC-AUC iyimser görünebilir. Rastgele modelin değeri 0,5'tir.
- **PR-AUC** precision'ı kullanır ve yanlış alarmlardan doğrudan etkilenir. Rastgele modelin değeri default oranına (\~0,22) eşittir.
- Bu veri setinde dengesizlik orta düzeyde (%22). İki metriğin model sıralamasını büyük ölçüde aynı vermesi beklenir. Fark, default oranı %1–5 olan gerçek portföylerde çok daha belirgin olur. İkisini de raporlamak yine doğru.

## 2. Business Cost Analysis

| Hata | Ne olur | Maliyet |
| --- | --- | --- |
| **False Negative** | Default edecek müşteriye kredi verilir | Geri alınamayan anapara (LGD × EAD), tahsilat/hukuki süreç, karşılık |
| **False Positive** | Ödeyecek müşteri reddedilir | Kaybedilen net faiz geliri, müşteri kaybı, edinim maliyeti |

### False Negative ile False Positive hatalarından hangisi daha maliyetli olabilir?

Genelde FN. Varsayımsal örnek: 10.000 TL kredi, LGD %60 ise FN maliyeti yaklaşık 6.000 TL. Net faiz marjı %4 ise FP maliyeti yaklaşık 400 TL. Bu durumda FN yaklaşık 15 kat pahalıdır. Ama bu oran sabit değildir. Marjlar yüksekse, teminat varsa veya reddedilen müşteri bankanın değerli bir müşterisiyse oran düşer. Oranın gerçek değeri iş biriminden alınmalı. Bu analizin en kritik girdisi budur.

## 3. Threshold Selection

### Threshold değerini neden otomatik olarak 0.5 seçmemeliyiz?

0,5 eşiği iki hatanın maliyetinin eşit ve sınıfların dengeli olduğunu varsayar. İkisi de burada geçerli değil. Default oranı %22 olduğu için modelin skorları 0,5'in altında yoğunlaşır ve 0,5 eşiğinde recall düşük kalır. Eşik bir model parametresi değil, **iş kararıdır**.

### Eşik nasıl belirlenir?

1. **Maliyet temelli (tercih edilen):** Olasılıklar kalibre ise, tahmin olasılığı şu değeri aşınca riskli say: `C_FP / (C_FP + C_FN)`. FN, FP'den 15 kat pahalıysa eşik yaklaşık 0,06 olur. Gerçek eşik, gerçek maliyet oranına göre çıkar.
2. **Hedef recall:** "En az %80 recall" gibi bir iş hedefi koyup bu hedefte precision'ı en yükseğe çıkar.
3. **Alternatifler:** F1 maksimizasyonu, KS veya Youden's J. Maliyeti hesaba katmadıkları için ikincil kullanılır.
4. **Üçlü karar bandı:** Düşük skor → otomatik onay, orta skor → manuel inceleme, yüksek skor → red veya şartlı onay. Tek eşikten daha pratiktir.

**Kurallar:** Eşik, test kümesinde değil, train içindeki çapraz doğrulama tahminlerinde (out-of-fold) seçilir ve sabitlenerek test'e uygulanır. `class_weight` veya yeniden örnekleme kullanıldıysa olasılıklar kayar. Eşiği hesaplamadan önce kalibre etmek gerekir.

### Precision ve Recall arasında nasıl bir denge kurmalıyız?

Dengeyi metrik değil maliyet kurar. FN pahalı olduğu için recall öncelikli olmalı, ama precision'ın düşmesinin bir bedeli var (reddedilen iyi müşteriler, büyüme kaybı). Pratik yaklaşım: minimum recall hedefi koy, bu hedefte precision'ı optimize et, aradaki bölgeyi manuel incelemeye yönlendir.

## 4. Cross Validation

### Stratified K-Fold kullanmanın avantajı nedir?

- Her fold'da default oranı (\~%22) korunur. Düz K-Fold'da bir fold'un %19, diğerinin %25 olması mümkündür ve bu, metriklerde gürültü yaratır.
- Azınlık sınıfının her fold'da yeterli temsili sağlanır. Recall ve PR-AUC daha kararlı ölçülür.
- Tüm modeller aynı fold'larda karşılaştırılırsa fark, veri şansından değil modelden gelir.
- Sonuç tek bir sayı yerine ortalama ± standart sapma olarak raporlanır.

Öneri: 5 fold (gerekirse 5×2 tekrarlı), `shuffle=True`, sabit `random_state`. Tekrarlı satırlar fold'lar arasında sızıntı yaratabileceği için veride duplicate kontrolü yapılmalı. Veri setinde tarih olmadığı için zaman bazlı (out-of-time) doğrulama yapamıyoruz. Bu, üretimde mutlaka eklenmesi gereken bir sınırlılık.

## 5. Model Comparison

Dört algoritma şu koşullarda karşılaştırılır:

- Aynı train/test ayrımı, aynı fold'lar, aynı `random_state`.
- Aynı feature seti (`data_requirements.md`).
- Tüm ön işleme adımları fold içinde, yalnızca train kısmında öğrenilen pipeline ile.
- Aynı sınıf dengesizliği yaklaşımı ve benzer hiperparametre ayar bütçesi. Ayar, dış fold'lara sızmayacak şekilde iç içe (nested) CV ile yapılır.
- Aynı eşik kuralı (ör. hedef recall'da precision).
- Hem ham hem kalibre edilmiş olasılıklar değerlendirilir.
- Fark, aynı fold'lar üzerinde eşleştirilmiş olarak bakılır. Fark standart sapma içindeyse modeller eşit sayılır.

## 6. Final Evaluation

1. **Eleme (CV):** ROC-AUC ve PR-AUC ile en iyi adaylar belirlenir.
2. **Kalibrasyon:** Gerekirse ayrı bir kalibrasyon verisiyle Platt veya isotonic uygulanır.
3. **Eşik seçimi:** Maliyet veya hedef recall ile, out-of-fold tahminlerde.
4. **Tek seferlik test:** Final model train'in tamamıyla yeniden eğitilir, test kümesinde bir kez değerlendirilir. Confusion matrix, recall, precision, F1, expected cost ve güven aralıkları (bootstrap) raporlanır.
5. **Segment kontrolü:** `loan_intent`, `person_home_ownership` ve yaş grupları gibi dilimlerde performans ve adalet kontrol edilir.
6. **Açıklanabilirlik ve karmaşıklık:** SHAP veya katsayılarla gerekçe sunulabiliyor mu, karmaşık model kazancı haklı çıkarıyor mu?

**Karar kuralı:** Karmaşık model, baseline'a göre expected cost ve PR-AUC'de anlamlı iyileşme sağlamıyorsa Logistic Regression seçilir. Sağlıyorsa XGBoost veya Random Forest, SHAP ve kalibrasyonla birlikte seçilir.

## Olasılıkların güvenilirliği

### Modelin tahmin ettiği olasılıkların güvenilir olduğunu nasıl anlarız?

Test kümesinde şunlara bakılır:

- **Reliability diagram:** Tahminler dilimlere ayrılır (ör. 0,15–0,25), her dilimdeki gerçek default oranı çizilir. Noktalar köşegene yakınsa model kalibredir.
- **Brier score** ve **Expected Calibration Error (ECE)**: Sapmayı tek sayıyla özetler.
- **Calibration slope ve intercept:** Model sistematik olarak aşırı iddialı mı, aşırı temkinli mi?
- **Segment bazlı kalibrasyon:** Genelde iyi görünen model belirli bir müşteri grubunda yanlış olabilir.
- **Üretimde zamanla izleme:** Kalibrasyon bozulursa yeniden kalibre etmek veya modeli yeniden eğitmek gerekir.

Logistic Regression genelde iyi kalibredir. Random Forest ve XGBoost çoğu zaman düzeltme ister. Yüksek AUC, iyi kalibrasyon anlamına gelmez.
