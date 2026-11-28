# NOVA BANK – Target Definition (Credit Risk)

Kredi riski tahmin modeli için target değişkeni, etiketler, default tanımı, tahmin ufku ve iş yorumu.

## 1. Target Variable

`loan_status`, geçmişte verilmiş her kredinin **gerçekte nasıl sonuçlandığını** gösteren sütundur. Model bu sonucu tahmin etmeyi öğreneceği için target (hedef değişken, `y`) olarak kullanılır.

Target olmasının nedenleri:

- **Supervised learning için etiket gerekir.** Model, geçmiş müşterilerin özellikleri (`X`) ile gerçekleşen sonuçlar (`y`) arasındaki ilişkiyi öğrenir.
- **İş sorusuyla birebir örtüşür.** Bankanın sorusu "bu müşteri borcunu ödeyemeyecek mi?" ve `loan_status` bu sorunun gerçek cevabıdır.
- **Sonradan öğrenilen bir bilgidir.** Sonuç başvuru anında bilinmez, bu yüzden girdi olamaz. Girdi yapılırsa data leakage olur.

Bu veri setinde 32.581 kredinin yaklaşık %21,8'i `1`, %78,2'si `0` olarak etiketlenmiş. Yani sınıflar dengesiz.

## 2. Class Labels

| Etiket | Anlam | Açıklama |
| --- | --- | --- |
| `0` | **Non-Default** | Müşteri krediyi gözlem süresi boyunca düzenli ödedi. Default tanımının koşulu gerçekleşmedi. |
| `1` | **Default** | Müşteri default tanımındaki koşulu karşıladı (ör. 90+ gün gecikme). |

İki önemli nokta:

- `0`, "müşteri hiç gecikme yaşamadı" demek değildir. Kısa gecikmeler olabilir ama default eşiğine ulaşılmamıştır.
- Veri setinde default'un tam olarak nasıl tanımlandığı (kaç gün, hangi süre) yazmıyor. Bu bilgiyi Risk Management'tan teyit etmek gerekir. Etiketin tanımı bilinmeden model yorumlanamaz.

## 3. Default Definition

**30 gün gecikme ile 90 gün gecikme aynı şey değildir.**

- **30 gün gecikme (delinquency):** Erken uyarı sinyalidir. Bu müşterilerin önemli bir kısmı gecikmiş ödemeyi kapatıp normale döner (cure). Bunları default saymak, iyi müşterileri riskli etiketleyip modeli gereksiz temkinli yapar.
- **90 gün gecikme:** Müşterinin gerçekten ödeme güçlüğü yaşadığına dair güçlü bir işarettir. Basel düzenlemelerinde ve IFRS 9 / TFRS 9 yaklaşımında 90 gün temel referans eşiktir. Bu eşik aynı zamanda kredinin takibe alınması ve karşılık ayrılması için de kullanılır.

Önerim, **default = 90 günü aşan gecikme** olarak tanımlamak. Buna şunları da eklemek mantıklı:

- Önemsiz tutarlı gecikmeleri dışarıda bırakan bir **tutar eşiği**.
- Ödeme gecikmesi olmasa bile **iflas, kredinin zarar yazılması (write-off) veya yeniden yapılandırma** gibi durumlar da default sayılır.

Kademeli bir yapı da kullanılabilir:

| Gecikme | Sınıflandırma | Kullanım |
| --- | --- | --- |
| 30 gün | Gecikme (delinquency) | Erken uyarı, izleme listesi |
| 60 gün | Ciddi gecikme | Tahsilat aksiyonları |
| 90+ gün | **Default** | Model target'ı (`1`) |

Not: Bankanın kendi iç politikası ve BDDK düzenlemeleri nihai tanımı belirler. Burada yazılan, endüstri standardına dayalı bir öneridir.

## 4. Prediction Horizon

**Seçim: 12 ay.**

Gerekçeler:

1. **Sektör standardıdır.** Basel IRB yaklaşımında ve IFRS 9'daki 12 aylık beklenen kredi zararı hesabında 1 yıllık PD temel alınır. Model çıktısı bu çerçevelere doğrudan bağlanabilir.
2. **Yeterli sayıda default gözlemlenir.** 6 ay, kredinin henüz olgunlaşmadığı bir pencere olabilir. Çok az default görülür ve etiket gürültülü olur.
3. **Etiket gecikmesi makuldür.** 24 ay beklemek, eğitim verisinin çok eski olması demektir. Bu sırada ekonomik koşullar ve müşteri davranışı değişir (drift).
4. **İş kararlarına uygundur.** Karşılık planlaması, limit ve fiyatlandırma kararları genelde yıllık bakışla yapılır.

| Ufuk | Avantaj | Dezavantaj |
| --- | --- | --- |
| 6 ay | Hızlı etiket | Az default, olgunlaşmamış kredi |
| **12 ay** | **Standart, dengeli** | Etiket için 1 yıl beklemek gerekir |
| 24 ay | Daha fazla olay yakalar | Eski veri, drift riski, uzun bekleme |

Kredi vadesi 12 aydan kısaysa, ufuk vade ile uyumlu seçilmelidir. Ayrıca veri setinde başvuru tarihi olmadığı için gözlem penceresini doğrulamak mümkün değil. Bu da Risk Management ile teyit edilecek bir nokta.

## 5. Business Interpretation

**%20 default probability**, benzer özelliklere sahip 100 müşteriden yaklaşık **20'sinin** önümüzdeki 12 ay içinde default edeceği anlamına gelir.

Yanlış anlaşılmaması gereken noktalar:

- Bu, "bu müşteri kesin ödeyemeyecek" demek değildir. Ödeme ihtimali %80'dir.
- Bu, "krediyi %80 oranında geri öder" demek de değildir. Müşteri ya default eder ya etmez, kısmi geri ödeme oranı başka bir kavramdır.

**Risk düzeyi nasıl okunur?** Bu veri setinde ortalama default oranı yaklaşık %22. Yani %20, **portföy ortalamasına yakın, orta düzeyde bir risk** demektir. Gerçek bir bankanın portföyünde default oranı genelde çok daha düşüktür, bu yüzden %20 orada çok yüksek bir risk sayılırdı. Yorum her zaman portföy ortalamasına göre yapılmalı.

**Finansal karşılığı:** Beklenen kayıp şu formülle hesaplanır:

`Beklenen Kayıp = PD × LGD × EAD`

Örnek: 10.000 TL'lik bir kredide PD = %20, LGD (default halinde kaybedilen oran) = %60 varsayılırsa beklenen kayıp 0,20 × 0,60 × 10.000 = **1.200 TL** olur. Banka bu kaybı faiz geliriyle karşılayabiliyorsa krediyi verebilir.

**Karar tarafı:** %20 tek başına onay ya da red demek değildir. Karar, bankanın belirlediği eşiklere, kredinin fiyatına, teminata ve risk iştahına bağlıdır. Örnek bir yorum:

| PD | Olası aksiyon |
| --- | --- |
| Çok düşük | Otomatik onay, uygun faiz |
| **%20 civarı** | Manuel inceleme, daha yüksek faiz veya düşük limit, ek teminat |
| Çok yüksek | Red veya ciddi şartlı onay |

Son olarak, bu yorumun geçerli olması için modelin **kalibre** olması gerekir. Yani "%20" dediğinde gerçekte yaklaşık %20'sinin default etmesi lazım. Bu ayrıca doğrulanmalı. Kalibrasyon kötüyse olasılık değeri güvenilir olmaz.
