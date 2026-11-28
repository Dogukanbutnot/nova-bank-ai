# NOVA BANK – Kredi Riski Tahmini: Business Understanding

**Departman:** Risk Management
**Ekip:** Data Science
**Aşama:** Business Understanding (kod ve modelleme henüz yok)

---

## 1. Business Problem

### NOVA BANK hangi problemi çözmeye çalışıyor?

NOVA BANK, kredi başvurularını değerlendirirken **bir müşterinin ileride kredi borcunu ödeyememe (default) riskini** olabildiğince doğru tahmin etmek istiyor. Mevcut süreç ağırlıklı olarak geleneksel yöntemlere (sabit kurallar, temel skor kartları, analist yargısı) dayanıyor. Bu yöntemler:

- Çok sayıda değişken arasındaki **karmaşık ve doğrusal olmayan ilişkileri** yakalayamayabilir,
- Büyük veri hacminde **tutarlı ve ölçeklenebilir** karar vermekte zorlanabilir,
- Riskli müşterileri **geç veya hiç** fark edebilir.

Kısacası problem şudur: **Hangi müşteriye, ne kadar kredi verilirse bankanın zarar etme olasılığı düşük kalır?**

### Bu problem bankaya nasıl zarar verebilir?

| Hata türü | Sonuç |
|---|---|
| **Riskli müşteriye kredi vermek** (False Negative) | Geri ödenmeyen krediler, tahsilat/hukuki süreç maliyeti, doğrudan finansal kayıp |
| **Güvenilir müşteriyi reddetmek** (False Positive) | Kaybedilen faiz geliri, müşteri kaybı, rakip bankaya geçiş |
| **Artan takipteki kredi (NPL) oranı** | Yüksek karşılık (provizyon) ayırma zorunluluğu, kârlılıkta düşüş |
| **Sermaye yeterliliği baskısı** | Regülatör (BDDK vb.) nezdinde risk, kredi büyümesinin kısıtlanması |
| **İtibar riski** | Yanlış veya tutarsız kararlar nedeniyle güven kaybı |

---

## 2. Machine Learning Solution

### ML bu problemi nasıl çözebilir?

Geçmiş kredi başvuruları ve bu kredilerin **sonuçları** (ödendi / ödenmedi) elimizde olduğu için bu bir **denetimli öğrenme (supervised learning)** problemidir. Model, geçmiş müşterilerin özellikleri ile ödeme sonuçları arasındaki örüntüleri öğrenir ve yeni bir başvuruda **default olasılığı** üretir.

ML'in geleneksel yöntemlere göre avantajları:

- Çok sayıda değişkeni **aynı anda** değerlendirebilir.
- Değişkenler arasındaki **etkileşimleri** ve doğrusal olmayan ilişkileri yakalayabilir.
- Her başvuruya **tutarlı ve hızlı** (saniyeler içinde) skor verir.
- Yeni veriyle **periyodik olarak yeniden eğitilebilir**, risk profili değiştikçe uyum sağlar.

### Model hangi verilerden yararlanabilir?

| Veri grubu | Örnek değişkenler |
|---|---|
| **Demografik** | Yaş, medeni durum, eğitim, bağımlı sayısı, meslek |
| **Finansal** | Gelir, mevcut borç, borç/gelir oranı, tasarruf/mevduat bakiyesi |
| **Kredi başvurusu** | Talep edilen tutar, vade, kredi türü, amaç, faiz oranı |
| **Kredi geçmişi** | Önceki kredilerin sayısı, gecikme geçmişi, kredi kartı kullanım oranı, kredi skoru |
| **Davranışsal (banka içi)** | Hesap hareketleri, maaş yatış düzeni, limit kullanımı, ödeme alışkanlıkları |
| **İstihdam** | Çalışma süresi, sektör, çalışma türü |
| **Teminat** | Teminat türü ve değeri (varsa) |

> **Not:** Bazı değişkenler (ör. cinsiyet, etnik köken, din) hukuki ve etik nedenlerle **kullanılmamalı**; dolaylı olarak aynı bilgiyi taşıyan vekil (proxy) değişkenler de ayrıca incelenmelidir. Kişisel veriler KVKK kapsamında işlenmelidir.

---

## 3. Model Objective

### Model tam olarak neyi tahmin edecek?

Model, bir kredi başvurusu yapan müşterinin **belirli bir zaman ufku içinde (ör. kredi açıldıktan sonraki 12 ay) kredi borcunu ödeyememe (default) olasılığını** tahmin edecektir.

- **Problem tipi:** İkili sınıflandırma (Binary Classification)
- **Hedef değişken (target):** `default`
  - `1` → Müşteri tanımlanan sürede temerrüde düştü (ör. 90+ gün gecikme)
  - `0` → Müşteri düzenli ödedi
- **Model çıktısı:** 0 ile 1 arasında bir **Probability of Default (PD)** değeri. Bu olasılık, banka tarafından belirlenecek eşik değerlerle karar bandına çevrilir (ör. düşük risk / orta risk / yüksek risk).

**Model neyi yapmayacak?** Tek başına kredi onay/red kararı vermeyecek; **karar destek sistemi** olarak risk skoru üretecektir.

> **Açık nokta:** "Default" tanımı (kaç gün gecikme, hangi zaman ufku) Risk Management departmanıyla birlikte netleştirilmelidir. Hedef değişkenin yanlış tanımlanması tüm modeli etkiler.

---

## 4. Business Value

Model aşağıdaki alanlarda bankaya fayda sağlayabilir:

1. **Daha doğru risk tespiti ve kayıp azaltma:** Riskli müşteriler daha erken ve daha isabetli belirlenerek takipteki kredi (NPL) oranı ve kredi zararları düşürülebilir.
2. **Daha hızlı ve tutarlı kredi kararları:** Başvurular otomatik skorlanır; değerlendirme süresi kısalır, analistler arasındaki yargı farklılıkları azalır, müşteri deneyimi iyileşir.
3. **Risk bazlı fiyatlandırma ve limit yönetimi:** Düşük riskli müşterilere daha uygun faiz/yüksek limit, yüksek riskli müşterilere daha temkinli koşullar sunularak kârlılık optimize edilebilir.
4. **Güvenilir müşterilerin kazanılması:** Geleneksel kurallarla gereksiz yere reddedilen iyi müşteriler tespit edilerek kredi portföyü sağlıklı biçimde büyütülebilir.
5. **Operasyonel verimlilik:** Analistlerin zamanı, yalnızca sınır vakalar ve yüksek riskli dosyalara odaklanacak şekilde kullanılabilir.
6. **Karşılık (provizyon) ve sermaye planlaması:** Portföy düzeyinde beklenen kayıp tahminleri iyileşir; düzenleyici gereklilikler için daha sağlam girdi sağlanır.
7. **Erken uyarı sistemi:** Mevcut müşterilerin risk skorları izlenerek bozulma erken fark edilebilir ve proaktif aksiyon alınabilir.

---

## 5. Model Limitations

### Modelin tahminlerine tamamen güvenmek neden yanlış olabilir?

- **Model bir olasılık üretir, kesinlik değil:** %5 default olasılığı olan 100 müşteriden yaklaşık 5'i yine de temerrüde düşer. Her bireysel tahmin belirsizlik taşır.
- **Geçmiş veri geleceği garanti etmez (concept/data drift):** Ekonomik krizler, enflasyon, faiz değişimleri ve müşteri davranışlarındaki kaymalar modelin eğitildiği dönemden farklı koşullar yaratabilir.
- **Veri kalitesi sorunları:** Eksik, hatalı veya güncel olmayan veri yanlış skorlara yol açar ("garbage in, garbage out").
- **Seçilim yanlılığı (selection / reject inference bias):** Banka geçmişte yalnızca onayladığı müşterilerin sonucunu bilir; reddedilen müşterilerin gerçekte ödeyip ödemeyeceği bilinmez. Model bu nedenle dünyanın yalnızca bir kısmını görmüş olur.
- **Önyargı ve adalet (fairness) riski:** Tarihsel verideki yanlılıklar modele geçebilir; belirli gruplara karşı dolaylı ayrımcılık oluşabilir.
- **Sınıf dengesizliği:** Default vakaları genellikle azdır; model azınlık sınıfı yeterince öğrenemeyebilir ve yüksek doğruluk (accuracy) yanıltıcı olabilir.
- **Yanlış tahminlerin maliyeti asimetriktir:** Riskli müşteriyi kaçırmak ile iyi müşteriyi reddetmenin maliyeti aynı değildir; eşik seçimi iş kararıdır.
- **Açıklanabilirlik zorluğu:** Karmaşık modeller "kara kutu" gibi davranabilir; müşteriye ve regülatöre neden red edildiği açıklanamayabilir.
- **Aykırı ve nadir durumlar:** Modelin hiç görmediği profiller (yeni ürün, yeni müşteri segmenti, olağandışı koşullar) için tahminler güvenilmez olabilir.
- **Manipülasyon riski:** Müşteriler modelin hassas olduğu değişkenleri bilerek yönlendirebilir.

### İnsan denetimi neden gerekli?

1. **Sorumluluk ve hesap verebilirlik:** Kredi kararının sorumluluğu bankadadır; algoritma sorumluluk taşıyamaz.
2. **Sınır ve istisnai vakalar:** Skoru eşik civarında olan veya modelin güvenilmez olduğu dosyalar uzman analist tarafından incelenmelidir.
3. **Bağlamsal bilgi:** Analist, modelin göremediği bilgileri (müşteri görüşmesi, sektörel gelişmeler, geçici sorunlar) değerlendirebilir.
4. **Etik ve hukuki uyum:** KVKK, BDDK düzenlemeleri ve ayrımcılık yasağı kapsamında otomatik kararlara itiraz ve insan incelemesi hakkı sağlanmalıdır.
5. **Model izleme ve hata yakalama:** Performans düşüşü, drift ve beklenmedik davranışlar insanlar tarafından izlenmeli; gerekirse model yeniden eğitilmeli veya devre dışı bırakılmalıdır.
6. **Geri bildirim döngüsü:** İnsan kararları ve sonuçları, modelin iyileştirilmesi için değerli veri oluşturur.

### Explainability ve Human Oversight Yaklaşımı

- Model çıktıları **açıklanabilir** olmalı (ör. özellik önem düzeyleri, SHAP gibi yöntemler, yorumlanabilir temel model ile karşılaştırma).
- Her skor, **hangi faktörlerin riski artırdığını/azalttığını** gösteren bir gerekçeyle sunulmalı.
- Sistem, **human-in-the-loop** ilkesiyle çalışmalı: model öneri üretir, nihai karar yetkili kişide kalır.
- Düzenli **model performans, adalet ve drift denetimleri** yapılmalıdır.

---

## Sonuç

NOVA BANK için geliştirilecek model, kredi başvurusu yapan müşterilerin **default olasılığını tahmin eden bir ikili sınıflandırma modeli** olacaktır. Doğru kullanıldığında kayıpları azaltır, karar sürecini hızlandırır ve fiyatlandırmayı iyileştirir. Ancak model **kesin hüküm veren bir otorite değil, insan uzmanları destekleyen bir karar destek aracı** olarak konumlandırılmalıdır.
