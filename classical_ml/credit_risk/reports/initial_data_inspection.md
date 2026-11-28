# NOVA BANK – Credit Risk: İlk Veri Kalite Raporu

**Kaynak veri:** `data/raw/credit_risk_dataset.csv` (Kaggle – Credit Risk Dataset)
**Notebook:** `notebooks/01_data_loading_and_quality.ipynb`
**Kapsam:** Veri yükleme, yapı incelemesi, eksik değer ve hedef değişken analizi, ek kalite kontrolleri.
**Not:** Bu aşamada veride hiçbir değişiklik yapılmamıştır. Aşağıdakiler bulgu ve öneridir.

---

## 1. Genel Yapı

| Özellik | Değer |
|---|---|
| Satır sayısı | 32.581 |
| Sütun sayısı | 12 |
| Sayısal sütun | 8 (`person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_status`, `loan_percent_income`, `cb_person_cred_hist_length`) |
| Kategorik sütun | 4 (`person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`) |
| Target | `loan_status` (0 = non-default, 1 = default) |

Kategorik sütunlarda beklenmeyen değer veya yazım farkı görülmedi. `person_home_ownership` içinde `OTHER` kategorisi çok küçük (107 satır).

---

## 2. Hedef Değişken (`loan_status`)

| Sınıf | Adet | Oran |
|---|---|---|
| 0 – Non-Default | 25.473 | %78,2 |
| 1 – Default | 7.108 | %21,8 |

![Target dağılımı](figures/target_distribution.png)

**Yorum:**

- Sınıflar dengesizdir (yaklaşık 3,6 : 1). Accuracy tek başına yanıltıcıdır, çünkü hepsine "ödeyecek" diyen bir model yaklaşık %78 accuracy alır.
- Train/test bölmesi **stratified** yapılmalı. Değerlendirmede PR-AUC, recall, precision ve kalibrasyon kullanılmalı.
- Gerçek bir banka portföyünde default oranı genelde bundan çok daha düşüktür. Bu veri setindeki %22 oranı, canlı portföyü temsil etmeyebilir. Model çıktısındaki olasılıklar (ve eşikler) bu nedenle üretimde yeniden kalibre edilmelidir.

---

## 3. Eksik Değerler

| Sütun | Eksik adet | Oran |
|---|---|---|
| `loan_int_rate` | 3.116 | %9,56 |
| `person_emp_length` | 895 | %2,75 |
| Diğer 10 sütun | 0 | %0 |

**Eksikliğin target ile ilişkisi:**

| Sütun | Dolu satırlarda default oranı | Eksik satırlarda default oranı |
|---|---|---|
| `person_emp_length` | %21,5 | **%31,5** |
| `loan_int_rate` | %21,9 | %20,7 |

**Yorum:**

- `person_emp_length` eksik olan müşterilerde default oranı belirgin biçimde daha yüksek. Eksiklik rastgele görünmüyor, bilgi taşıyor olabilir. Bu yüzden eksik değeri sessizce ortalamayla doldurmak yerine, bir "eksik mi?" göstergesi (indicator) eklemek değerlendirilmeli.
- `loan_int_rate` eksikliği target ile ilişkili görünmüyor. Ancak bu sütun, `data_requirements.md` içinde baseline modelin dışında bırakıldığı için şu an öncelikli değil.
- Doldurma işlemi (imputation) veri sızıntısını önlemek için yalnızca train verisinden öğrenilmeli ve pipeline içinde yapılmalı.

---

## 4. Mantıksız ve Aykırı Değerler

| Kontrol | Bulgu |
|---|---|
| `person_age` > 100 | **5 satır** (değerler: 123, 123, 144, 144, 144). Maksimum 144 gerçekçi değil. |
| `person_emp_length` > 60 | **2 satır**, ikisi de 123 yıl. Bu satırlardaki yaşlar 22 ve 21. İmkânsız. |
| `person_emp_length` > `person_age` − 14 | 2 satır (yukarıdakiler) |
| `cb_person_cred_hist_length` > `person_age` − 14 | 0 satır |
| `person_income` > 1.000.000 | 9 satır. Maksimum 6.000.000. Medyan 55.000, 99. yüzdelik yaklaşık 225.000. |

Dağılımlar için: `figures/numeric_distributions.png`, `figures/outlier_boxplots.png`.

**Yorum:**

- Yaş ve çalışma süresi değerleri açık veri giriş hatasıdır. Bu satırlar düzeltilemez, çünkü doğru değer bilinmiyor. Seçenekler: satırı çıkarmak veya değeri eksik kabul edip doldurmak. Sayıları çok az (7 satır) olduğu için çıkarmak makul.
- Gelirdeki uç değerler hatalı olmak zorunda değil. Gerçek yüksek gelirli müşteriler olabilir. Ancak 6.000.000 gelir, 5.000 kredi tutarı ve 144 yaş birlikte görülen satır bir veri giriş hatası göstergesi. Gelir sağa çarpık olduğu için log dönüşümü veya winsorizing değerlendirilmeli. Karar, silmeden önce bu satırların iş birimi ile doğrulanmasına bağlı olmalı.

---

## 5. Tekrar Eden Satırlar

- **165** satır, daha önce görülmüş bir satırın birebir tekrarıdır (%0,51). Tüm tekrarlar silinirse veri 32.416 satıra düşer.
- Tekrar eden satırlarda default oranı %11,5 (genel oran %21,8). Yani tekrarlar ağırlıklı olarak non-default satırlarda.
- Veri setinde müşteri veya başvuru ID'si olmadığı için bunların gerçek tekrar kayıt mı, yoksa benzer profilli farklı müşteriler mi olduğunu kesin söyleyemeyiz. Yaş, gelir ve kredi tutarı gibi az sayıda sütunla birebir eşleşme tesadüf olabilir.
- Önerim: Silme kararı verilmeden önce Risk Management'a sorulmalı. Silinecekse, aynı satırın train ve test'e dağılarak sızıntı yaratmaması için bölmeden **önce** silinmeli.

---

## 6. Tutarlılık: `loan_percent_income`

Bu sütun `loan_amnt / person_income` oranı olmalı.

- 338 satırda (%1,0) kayıtlı oran, hesaplanan orandan 0,01'den fazla farklı.
- Maksimum fark 0,09. Bu satırların **tamamında** kayıtlı oran hesaplanandan **düşük**.
- Bu satırlarda kredi tutarı orta ve yüksek değerlerde yoğunlaşıyor (medyan 16.500).

**Yorum:** Fark sistematik (tek yönlü), rastgele bir yuvarlama hatası gibi görünmüyor. Neden bilinmiyor, bu yüzden bir iddia yazmıyorum. Etkisi küçük (%1), ama bu sütunun nasıl üretildiği veri sahibinden sorulmalı. Bu sütun `loan_amnt` ve `person_income`'dan türetilebildiği için, güvenilmezse yeniden hesaplanabilir.

---

## 7. İlk Gözlemler (Hedefle İlişki)

Bu bölüm model kararı değil, ham veri gözlemidir.

| Değişken | Gözlem |
|---|---|
| `loan_grade` | Default oranı A'da %10, B'de %16, C'de %21, **D'de %59**, E'de %64, F'de %71, G'de %98. C ile D arasında keskin bir sıçrama var. |
| `cb_person_default_on_file` | `Y` ise %37,8, `N` ise %18,4 |
| `person_home_ownership` | `RENT` %31,6, `OWN` %7,5, `MORTGAGE` %12,6, `OTHER` %30,8 (küçük grup) |
| `loan_intent` | En yüksek `DEBTCONSOLIDATION` (%28,6), en düşük `VENTURE` (%14,8). `EDUCATION` %17,2 |

`loan_grade` ile default arasındaki çok güçlü ilişki, `data_requirements.md`'deki uyarıyı destekliyor: bu not başka bir risk değerlendirmesinin çıktısı olabilir ve üretimde başvuru anında gerçekten mevcut olup olmadığı teyit edilmelidir. Bu gözlem tek başına bir sızıntı kanıtı değildir.

---

## 8. Özet ve Önerilen Eylemler

| # | Sorun | Önem | Önerilen eylem |
|---|---|---|---|
| 1 | Sınıf dengesizliği (%78 / %22) | Yüksek | Stratified bölme, uygun metrikler, kalibrasyon |
| 2 | `person_emp_length` eksikleri target ile ilişkili | Yüksek | "Eksik mi?" göstergesi + train'den öğrenilen imputation |
| 3 | `loan_int_rate` eksik (%9,6) | Orta | Baseline dışında. Kullanılırsa imputation gerekli |
| 4 | Yaş > 100 (5 satır), çalışma süresi > 60 (2 satır) | Yüksek | Hatalı veri olarak işaretle, çıkar veya eksik say |
| 5 | Uç gelir değerleri | Orta | İş birimi doğrulaması, log dönüşümü veya winsorizing |
| 6 | 165 tekrar eden satır | Orta | Teyit sonrası bölmeden önce sil |
| 7 | `loan_percent_income` tutarsızlığı (338 satır) | Düşük | Üretim kaynağını sor, gerekirse yeniden hesapla |
| 8 | `loan_grade` ve `loan_int_rate` zamanlama belirsizliği | Yüksek | Risk Management ile başvuru anında mevcut olup olmadığını teyit et |

### Risk Management ile netleştirilecek sorular

1. Default tanımı (kaç gün gecikme) ve gözlem penceresi nedir?
2. `loan_grade` ve `loan_int_rate` başvuru anında, nihai karardan önce mi belirleniyor?
3. Tekrar eden satırlar gerçek kayıtlar mı, yoksa veri çoğaltma hatası mı?
4. Kayıt tarihi veya başvuru ID'si var mı? (Zaman bazlı doğrulama yapabilmek için gerekli.)
5. Uç gelir ve yaş değerleri hangi kaynaktan geliyor?

---

## 9. Sınırlılıklar

- Veri setinde **tarih bilgisi yok**. Zaman bazlı (out-of-time) doğrulama yapılamıyor.
- Müşteri/başvuru ID'si olmadığı için aynı müşterinin birden fazla satırda olup olmadığı bilinmiyor.
- Bu bir Kaggle veri seti. NOVA BANK'ın kendi portföyünü temsil ettiği varsayılamaz.
- Bu rapor yalnızca ham veri incelemesidir. Modelleme sonuçlarına dair bir iddia içermez.
