# NOVA BANK – Kredi Riski Tahmini: Algoritma Seçimi

**Amaç:** Credit Risk Prediction problemi için dört algoritmayı (Logistic Regression, Decision Tree, Random Forest, XGBoost) değerlendirmek ve bunları hangi sırayla, hangi ölçütlerle deneyeceğimizi belirlemek.

**Veri özeti** (`credit_risk_dataset.csv`):

- Yaklaşık 32 bin satır, az sayıda feature, sayısal ve kategorik değişkenler birlikte
- `person_emp_length` içinde eksik değerler, `person_age` / `person_emp_length` / `person_income` içinde aykırı değerler
- Target (`loan_status`) dengesiz: yaklaşık %78 non-default, %22 default

---

## 1. Logistic Regression

**Nasıl çalışır:** Feature'ların ağırlıklı toplamını (doğrusal bir skor) hesaplar ve bunu sigmoid fonksiyonuyla 0 ile 1 arasında bir olasılığa çevirir. Her feature'a bir katsayı öğrenir. Pozitif katsayı riski artırır, negatif katsayı azaltır.

**Avantajlar**

- En kolay yorumlanan modeldir. Katsayılar "gelir arttıkça risk nasıl değişir" sorusuna doğrudan cevap verir.
- Doğrudan olasılık üretir ve genelde iyi kalibre edilmiştir.
- Hızlı eğitilir, küçük veride de kararlı çalışır.
- Bankacılıkta yıllardır kullanılan scorecard yaklaşımının temelidir. Düzenleyici ve denetim açısından kabulü kolaydır.

**Dezavantajlar**

- Feature ile risk arasında doğrusal bir ilişki varsayar. Karmaşık etkileşimleri kendiliğinden yakalayamaz.
- Ön işleme ister: kategorik kodlama, ölçekleme, eksik değer doldurma, aykırı değer temizliği.
- Birbiriyle ilişkili feature'larda (ör. `loan_amnt`, `person_income`, `loan_percent_income`) katsayılar kararsızlaşır.
- Genelde ağaç tabanlı modellerden daha düşük tahmin gücü verir.

**Credit Risk uygunluğu:** Yüksek. Baseline olarak mutlaka kurulmalı. Açıklanabilirlik ve regülasyon gereksinimleri nedeniyle üretime çıkacak aday da olabilir.

---

## 2. Decision Tree

**Nasıl çalışır:** Veriyi "gelir < 40.000 mi?" gibi evet/hayır sorularıyla dallara ayırır. Her bölünmede sınıfları en iyi ayıran soruyu seçer. Yapraktaki default oranı, o yaprağa düşen müşteri için tahmin olur.

**Avantajlar**

- Görselleştirilebilir ve "eğer-ise" kuralları olarak okunur. İş birimine anlatması kolaydır.
- Ölçekleme gerektirmez, doğrusal olmayan ilişkileri ve etkileşimleri yakalar.
- Kategorik ve sayısal veriyle rahat çalışır, aykırı değerlerden az etkilenir.

**Dezavantajlar**

- Sınırsız büyütülürse eğitim verisini ezberler (overfitting).
- Veride küçük bir değişiklik tamamen farklı bir ağaç üretebilir (yüksek varyans).
- Olasılıklar kaba kalır, çünkü yaprak sayısı kadar farklı değer üretir. Eşik belirleme ve kalibrasyon zorlaşır.
- Tek ağaçta tahmin gücü genelde sınırlıdır.

**Credit Risk uygunluğu:** Orta. Kuralları anlamak ve veri keşfi için faydalı, ama tek başına nihai model olması zayıf. Derinliği sınırlı, budanmış küçük bir ağaç, "riskli profil" örneklerini iş birimine göstermek için kullanılabilir.

---

## 3. Random Forest

**Nasıl çalışır:** Çok sayıda karar ağacını, verinin farklı rastgele örnekleri ve feature alt kümeleri üzerinde birbirinden bağımsız eğitir. Tahmin, ağaçların oylamasının veya olasılıklarının ortalamasıdır (bagging).

**Avantajlar**

- Tek ağaca göre çok daha kararlıdır, overfitting riski düşüktür.
- Doğrusal olmayan ilişkileri ve etkileşimleri yakalar, ölçekleme gerektirmez.
- Hiperparametre ayarına nispeten az duyarlıdır, varsayılan değerlerle bile iyi sonuç verir.
- Feature importance sağlar.

**Dezavantajlar**

- Yüzlerce ağaç olduğu için yorumlaması zordur.
- Olasılık çıktıları genelde iyi kalibre olmaz, kalibrasyon adımı gerekebilir.
- Dengesiz veride azınlık sınıfını (default) yeterince yakalamayabilir. `class_weight` gibi ayarlar gerekir.
- Eğitim ve tahmin süresi, logistic regression'a göre daha yüksektir.

**Credit Risk uygunluğu:** İyi. Güçlü ve sağlam bir ara seçenek. XGBoost'a göre genelde biraz daha düşük performans verir, açıklanabilirliği de logistic regression kadar iyi değildir.

---

## 4. XGBoost

**Nasıl çalışır:** Ağaçları sırayla ve her yeni ağaç öncekilerin hatalarını düzeltecek şekilde eğitir (gradient boosting). Düzenlileştirme (regularization) ve erken durdurma gibi mekanizmalarla overfitting'i kontrol eder.

**Avantajlar**

- Tablo (tabular) verilerde genellikle en yüksek tahmin gücünü verir.
- Eksik değerleri kendisi yönetebilir (`person_emp_length` gibi sütunlar için pratik).
- Dengesiz veri için `scale_pos_weight` gibi yerleşik ayarlar sunar.
- SHAP ile hem genel hem müşteri bazında açıklama üretilebilir.

**Dezavantajlar**

- Hiperparametre ayarı gerektirir (öğrenme oranı, ağaç derinliği, ağaç sayısı vb.). Yanlış ayarlanırsa overfitting olur.
- Doğal olarak yorumlanamaz. Açıklama için SHAP gibi ek araçlar gerekir.
- Olasılıklar iyi kalibre olmayabilir (Platt scaling, isotonic regression gerekebilir).
- Regülasyon ve denetim tarafında "kara kutu" itirazıyla karşılaşabilir.

**Credit Risk uygunluğu:** Çok iyi. Performans odaklı aday model. Üretime alınacaksa SHAP açıklamaları, kalibrasyon ve monotonluk kısıtları (ör. gelir arttıkça risk artmasın) ile birlikte kullanılmalı.

---

## 5. Karşılaştırma Tablosu

| Kriter | Logistic Regression | Decision Tree | Random Forest | XGBoost |
|---|---|---|---|---|
| Tahmin gücü | Orta | Düşük–orta | Yüksek | Çok yüksek |
| Yorumlanabilirlik | **Çok yüksek** | Yüksek | Düşük | Düşük (SHAP ile artar) |
| Olasılık kalitesi | **İyi** | Zayıf | Orta | Orta (kalibrasyon gerekir) |
| Overfitting riski | Düşük | **Yüksek** | Düşük | Orta |
| Ön işleme ihtiyacı | **Yüksek** | Düşük | Düşük | Düşük |
| Eksik değer yönetimi | Hayır | Genelde hayır | Genelde hayır | **Evet** |
| Ayar zahmeti | Düşük | Düşük | Düşük–orta | **Yüksek** |
| Regülasyon uyumu | **Kolay** | Kolay | Zor | Zor |

---

## 6. Model Seçimi Stratejisi

Dört algoritmayı karşılaştırdıktan sonra, hangi sırayla ve hangi kurallarla deneyeceğimiz de belirlenmelidir. Amaç, her adımda "bir önceki modele göre ne kazandık?" sorusuna cevap verebilmektir.

### 6.1 Deney Sırası

| Sıra | Model | Rol | Bu adımda cevaplanacak soru |
|---|---|---|---|
| 1 | **Logistic Regression** | Baseline | Basit ve açıklanabilir bir model ne kadar performans veriyor? Diğer modeller bunu geçmek zorunda. |
| 2 | **Decision Tree** | Interpretability | Hangi karar kuralları ve doğrusal olmayan ilişkiler var? Basit bir ağaç baseline'ı geçiyor mu? |
| 3 | **Random Forest** | Bagging | Çok sayıda ağaç, tek ağaca göre performansı ve kararlılığı ne kadar artırıyor? |
| 4 | **XGBoost** | Boosting | Daha güçlü bir model, ek karmaşıklığı haklı çıkaracak kadar kazanç sağlıyor mu? |

Bu sıra, basitten karmaşığa doğru ilerler. Her model bir öncekiyle kıyaslanır. Sonuçta kazanç küçükse basit model tercih edilir.

### 6.2 Ortak Eğitim ve Test Stratejisi

Karşılaştırmanın adil olması için **tüm modeller aynı koşullarda** değerlendirilmelidir:

1. **Aynı veri bölmesi:** Tüm modeller aynı train/test ayrımını ve aynı `random_state` değerini kullanır.
2. **Stratified split:** Default oranı (~%22) train ve test kümelerinde korunur.
3. **Test kümesi bir kez kullanılır:** Model seçimi ve hiperparametre ayarı train içinde, çapraz doğrulama (stratified k-fold) ile yapılır. Test kümesi yalnızca final karşılaştırma için açılır.
4. **Leakage önlemi:** Eksik değer doldurma, ölçekleme, kodlama ve aykırı değer kuralları yalnızca train üzerinde öğrenilip test'e uygulanır. Bu adımların hepsi bir pipeline içinde yapılır.
5. **Aynı feature seti:** `data_requirements.md` içinde seçilen feature'lar kullanılır, `loan_status` girdi olmaz.
6. **Sınıf dengesizliği:** Her model için aynı yaklaşım denenir (ör. `class_weight` / `scale_pos_weight`). Yeniden örnekleme (SMOTE vb.) kullanılırsa yalnızca train içinde yapılır.
7. **Hiperparametre ayarı:** Her model için benzer bir ayar bütçesi verilir. Yalnızca XGBoost'a çok daha fazla ayar zamanı vermek karşılaştırmayı bozar.
8. **Tekrarlanabilirlik:** Sonuçlar tek bir çalıştırmayla değil, çapraz doğrulama ortalaması ve standart sapması ile raporlanır. Farklar standart sapma içindeyse modeller eşit sayılır.

### 6.3 Değerlendirme Metrikleri

| Metrik | Neyi ölçer | Credit Risk'te anlamı | Not |
|---|---|---|---|
| **Recall** | Gerçek default'ların ne kadarını yakaladık? | Kaçırılan riskli müşteri = doğrudan zarar | Eşiğe bağlıdır |
| **Precision** | "Riskli" dediklerimizin ne kadarı gerçekten default? | Düşükse iyi müşteriler gereksiz reddedilir | Eşiğe bağlıdır |
| **F1-score** | Precision ve Recall dengesi | Tek sayıda özet verir | Eşiğe bağlıdır, iki hatanın maliyeti eşit varsayılır |
| **ROC-AUC** | Sınıfları ayırma gücü | Modelin genel sıralama kalitesi | Eşikten bağımsızdır |
| **PR-AUC** | Dengesiz sınıfta default sınıfının performansı | Default az olduğu için ROC-AUC'den daha duyarlıdır | Rastgele modelin PR-AUC değeri yaklaşık default oranına (~0,22) eşittir |
| **Calibration** | Tahmin edilen olasılıklar gerçek oranlarla uyuşuyor mu? | "%20 default olasılığı" gerçekten yaklaşık %20 mi? | Kalibrasyon eğrisi (reliability diagram) ve Brier score ile ölçülür |

Metrik kullanımında dikkat edilecek noktalar:

- **Accuracy kullanılmaz.** Hepsine "ödeyecek" diyen bir model bile yaklaşık %78 accuracy alır.
- **Recall, Precision ve F1 eşiğe bağlıdır.** Varsayılan 0,5 eşiği dengesiz veride genelde uygun değildir. Modeller karşılaştırılırken eşik, her model için aynı kuralla seçilmelidir (ör. belirli bir recall hedefinde precision'a bakmak ya da iş maliyetine göre eşik belirlemek).
- **ROC-AUC ve PR-AUC** eşikten bağımsız olduğu için modelleri kıyaslamada ilk bakılacak metriklerdir.
- **Calibration**, olasılığı doğrudan kullanacağımız için (fiyatlandırma, beklenen kayıp) ayrı bir kriterdir. Yüksek AUC, iyi kalibrasyon anlamına gelmez. Gerekirse Platt scaling veya isotonic regression uygulanır.
- **Ek öneri:** Bankacılıkta yaygın olan **KS istatistiği**, ve ilerleyen aşamada **maliyet bazlı değerlendirme** (yanlış red ile kaçırılan default'un maliyeti farklıdır) de eklenebilir.

### 6.4 Final Model Seçim Kriterleri

Model seçimi yalnızca en yüksek skora bakılarak yapılmamalıdır. Önerilen sıra:

1. **Ayırma gücü:** ROC-AUC ve PR-AUC. Çapraz doğrulama ortalamaları ve standart sapmaları dikkate alınır.
2. **Kalibrasyon:** Olasılıklar güvenilir mi? Değilse kalibrasyon sonrası tekrar değerlendirilir.
3. **Eşikteki iş performansı:** Hedef recall düzeyinde precision ne kadar? Bu da iş maliyetine bağlanır.
4. **Kararlılık:** Farklı fold'larda ve zaman dilimlerinde sonuçlar tutarlı mı?
5. **Açıklanabilirlik:** Müşteriye ve denetçiye neden bu skorun verildiği anlatılabiliyor mu? (Logistic Regression katsayıları, SHAP vb.)
6. **Karmaşıklık maliyeti:** İşletme ve bakım yükü, kazanılan performansı haklı çıkarıyor mu?

**Karar kuralı (öneri):**

- XGBoost veya Random Forest, baseline'a göre **anlamlı** bir kazanç sağlamıyorsa (fark çapraz doğrulama standart sapması içindeyse), **Logistic Regression** tercih edilir.
- Kazanç anlamlıysa **XGBoost** (veya Random Forest) seçilir. Bu durumda SHAP açıklamaları, kalibrasyon ve monotonluk kısıtları zorunlu hale gelir.
- Nihai karar, deney sonuçlarına ve Risk Management'ın politikasına göre verilir.

### 6.5 Başlamadan Önce Yapılacak Hazırlıklar

- Veri kalitesi sorunlarının ele alınması (`person_age`, `person_emp_length`, `person_income` aykırı değerleri; `person_emp_length` eksik değerleri).
- Default tanımının ve tahmin ufkunun (12 ay) Risk Management ile teyit edilmesi.
- `loan_grade` kullanımının onaylanması. Onay çıkmazsa tüm modeller bu feature olmadan çalıştırılır.

---

## Sonuç

Deney sırası **Logistic Regression → Decision Tree → Random Forest → XGBoost** olacaktır. Tüm modeller aynı bölme, aynı pipeline ve aynı metriklerle (Recall, Precision, F1, ROC-AUC, PR-AUC, Calibration) değerlendirilecektir. Karmaşık bir model ancak baseline'a göre anlamlı kazanç sağlıyor ve açıklanabilirlik gereksinimlerini karşılayabiliyorsa seçilmelidir.
