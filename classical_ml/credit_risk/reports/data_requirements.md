# NOVA BANK – Kredi Riski Tahmini: Data Requirements

**Soru:** Bir müşterinin kredi borcunu ödeyip ödeyemeyeceğini tahmin etmek için hangi verilere ihtiyacımız var?

**Veri seti:** `credit_risk_dataset.csv` (32.581 satır, 12 sütun)
**Tahmin anı:** Kredi başvurusunun değerlendirildiği an. Model yalnızca **bu anda bilinen** bilgileri kullanmalıdır.

---

## 1. Temel İlkeler

1. **Target feature değildir.** `loan_status` (0 = ödedi, 1 = default) tahmin etmek istediğimiz değişkendir; modele girdi olarak verilmez.
2. **Her sütun otomatik olarak modele eklenmez.** Her sütun için "Bu bilgi başvuru anında elimizde var mı?" sorusu sorulmuştur.
3. **Data Leakage (veri sızıntısı)** riski olan, yani tahmin anından sonra oluşan veya hedef değişkeni dolaylı olarak içeren bilgiler dışarıda bırakılır.

---

## 2. Veri Setindeki Sütunların Değerlendirmesi

| Sütun | Karar | Gerekçe |
|---|---|---|
| `loan_status` | **TARGET** | Tahmin edilecek değişken |
| `person_age` | Feature | Başvuru anında bilinir |
| `person_income` | Feature | Başvuru anında bilinir |
| `person_home_ownership` | Feature | Başvuru anında bilinir |
| `person_emp_length` | Feature | Başvuru anında bilinir |
| `loan_intent` | Feature | Başvuru formunda belirtilir |
| `loan_amnt` | Feature | Başvuru anında talep edilen tutardır |
| `loan_percent_income` | Feature | `loan_amnt / person_income` oranıdır; başvuru anında hesaplanabilir |
| `cb_person_default_on_file` | Feature | Kredi bürosu geçmişidir; başvurudan önce oluşmuştur |
| `cb_person_cred_hist_length` | Feature | Kredi bürosu geçmişidir; başvurudan önce oluşmuştur |
| `loan_grade` | **Koşullu feature** | Aşağıda açıklanmıştır |
| `loan_int_rate` | **Baseline'a dahil edilmez** | Aşağıda açıklanmıştır |

### Dikkat gerektiren iki sütun

**`loan_grade`:** Bankanın krediye verdiği risk notudur (A–G). Başvuru sürecinde, nihai karardan önce üretiliyorsa kullanılabilir. Ancak bu not **başka bir risk değerlendirmesinin çıktısıdır**. Bu nedenle modelin bu notu tekrar etmesi ya da ona aşırı bağımlı olması riski vardır. Notun hangi veriyle ve hangi aşamada üretildiği Risk Management ile teyit edilmelidir. Teyit edilemezse çıkarılmalıdır.

**`loan_int_rate`:** Faiz oranı genellikle risk değerlendirmesinden **sonra** belirlenir (risk bazlı fiyatlandırma). Yani faiz, müşterinin riskinin bir sonucudur ve model için döngüsel (circular) bilgi taşır. Ayrıca `loan_grade` ile yüksek ilişkilidir ve 3.116 satırda eksiktir. Bu yüzden baseline modelde **kullanılmaz**; ileride "faiz dahil / hariç" karşılaştırması deneysel olarak yapılabilir.

---

## 3. Seçilen Feature'lar

### 1) `person_age`
- **Ne ifade eder:** Müşterinin yaşı.
- **Neden yararlı:** Yaş, gelir istikrarı, kariyer aşaması ve finansal olgunlukla ilişkilidir. Çok genç başvurucularda gelir geçmişi kısa olabilir.
- **Not:** Yaş hassas bir değişkendir; yaş temelli ayrımcılık riski açısından hukuki ve etik inceleme gerekir.

### 2) `person_income`
- **Ne ifade eder:** Müşterinin yıllık geliri.
- **Neden yararlı:** Geri ödeme kapasitesinin temel göstergesidir. Gelir yükseldikçe borcu karşılama gücü genellikle artar.

### 3) `person_home_ownership`
- **Ne ifade eder:** Konut durumu (`RENT`, `MORTGAGE`, `OWN`, `OTHER`).
- **Neden yararlı:** Sabit konut giderlerini ve varlık durumunu dolaylı olarak yansıtır. Kiracı, mortgage'lı ve mülk sahibi müşterilerin finansal yükü ve istikrarı farklıdır.

### 4) `person_emp_length`
- **Ne ifade eder:** Mevcut işte çalışma süresi (yıl).
- **Neden yararlı:** Uzun çalışma süresi, gelirin süreklilik gösterdiğine işaret eder. İşsizlik veya gelir kesintisi riski daha düşüktür.
- **Not:** Veride 895 eksik değer ve gerçekçi olmayan aşırı değerler (ör. 123 yıl) vardır; temizlenmelidir.

### 5) `loan_intent`
- **Ne ifade eder:** Kredinin kullanım amacı (eğitim, sağlık, girişim, kişisel, borç birleştirme, ev tadilatı).
- **Neden yararlı:** Farklı amaçlar farklı risk profilleri taşır. Örneğin girişim kredileri gelir belirsizliği taşırken, borç birleştirme müşterinin mevcut borç yükünü gösterebilir.

### 6) `loan_amnt`
- **Ne ifade eder:** Talep edilen kredi tutarı.
- **Neden yararlı:** Tutar büyüdükçe aylık geri ödeme yükü ve bankanın maruz kaldığı kayıp artar.

### 7) `loan_percent_income`
- **Ne ifade eder:** Kredi tutarının yıllık gelire oranı (`loan_amnt / person_income`).
- **Neden yararlı:** Müşterinin gelirine göre ne kadar borçlandığını gösterir. Aynı kredi tutarı, düşük gelirli biri için yüksek, yüksek gelirli biri için düşük risk demektir.
- **Not:** `loan_amnt` ve `person_income`'dan türetildiği için bunlarla ilişkilidir (collinearity). Model seçerken bu ilişki göz önünde bulundurulmalıdır.

### 8) `cb_person_default_on_file`
- **Ne ifade eder:** Müşterinin kredi bürosu kaydında geçmişte temerrüt (default) kaydı olup olmadığı (`Y` / `N`).
- **Neden yararlı:** Geçmiş ödeme davranışı, gelecekteki davranışın en güçlü göstergelerinden biridir. Daha önce temerrüde düşen müşterinin tekrar düşme olasılığı daha yüksektir.
- **Leakage kontrolü:** Bu kayıt **mevcut kredi** için değil, **önceki krediler** için olmalıdır. Başvuru tarihinden sonra güncellenen bir alan olmadığı teyit edilmelidir.

### 9) `cb_person_cred_hist_length`
- **Ne ifade eder:** Müşterinin kredi geçmişinin uzunluğu (yıl).
- **Neden yararlı:** Uzun kredi geçmişi, müşterinin ödeme davranışı hakkında daha fazla bilgi sağlar. Kısa geçmiş belirsizlik demektir.

### 10) `loan_grade` *(koşullu)*
- **Ne ifade eder:** Kredinin risk notu (A en düşük risk, G en yüksek risk).
- **Neden yararlı:** Bankanın mevcut risk değerlendirmesini özetler ve çok sayıda bilgiyi tek bir değişkende toplar.
- **Koşul:** Nihai karardan önce, bağımsız bir süreçle üretildiği teyit edilirse kullanılır (bkz. Bölüm 2).

---

## 4. Veri Kalitesi Notları (Modellemeden Önce Ele Alınmalı)

Veri setine yapılan ilk incelemede şunlar görüldü:

- `person_emp_length`: 895 eksik değer; maksimum değer 123 yıl (gerçekçi değil).
- `loan_int_rate`: 3.116 eksik değer (feature olarak kullanılmayacağı için baseline'ı etkilemez).
- `person_age`: Maksimum değer 144 (gerçekçi değil).
- `person_income`: Maksimum değer 6.000.000, ortalamadan çok uzak bir aykırı değer.
- **Sınıf dengesi:** Yaklaşık %78 ödeyen, %22 default. Dengesiz bir problem olduğu için sadece accuracy ile değerlendirme yanıltıcı olur.

---

## 5. Sonuç

Modelin ana girdileri **gelir, borç yükü, çalışma istikrarı, konut durumu, kredi amacı ve kredi bürosu geçmişi** olacaktır. `loan_status` target olarak ayrılmış, `loan_int_rate` döngüsellik riski nedeniyle baseline dışında bırakılmış, `loan_grade` ise Risk Management teyidine bağlı koşullu feature olarak işaretlenmiştir.
