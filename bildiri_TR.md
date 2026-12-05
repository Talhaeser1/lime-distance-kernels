# DRONE NESNE TESPİTİ İÇİN LIME'DA UZAKLIK, ÇAPA AĞIRLIĞI VE ETKİN ÖRNEK SAYISI: DIŞARIDA TUTULAN YEREL UYGUNLUĞUN ÖNCEDEN PLANLANMIŞ DEĞERLENDİRMESİ

## ÖZET

Yerel Yorumlanabilir Model-Bağımsız Açıklamalar (LIME) bir tahmini yorumlarken girdinin pertürbe edilmiş kopyalarına ağırlıklı doğrusal bir vekil model uydurur. Her bir kopyanın ağırlığına uzaklık fonksiyonu ile bir çekirdek genişliği karar verir. Görüntü LIME'ında pertürbasyon kümesi pertürbe edilmemiş girdiyi de içerir. Biz buna çapa diyoruz. Bu bildiri, You Only Look Once (YOLO) tabanlı bir drone dedektörü olan YOLO11n'in insan ve taşıt tespitleri LIME ile açıklanırken uzaklık fonksiyonunun, çapa payının (α), etkin örnek sayısının (ESS) ve dışarıda tutulan yerel uygunluğun (P1) birbirini nasıl etkilediğini incelemektedir. Maske ve piksel uzayında kosinüs ve Öklid uzaklıklarını, bunların alan ağırlıklı, yapısal benzerlik indeksi (SSIM) tabanlı ve hedef konumuna göre ağırlıklı (hk_2) türevleriyle birlikte kıyasladık. Çekirdek genişlikleri her uzaklığa çapa dışı örneklerde aynı ESS'i verdi. Önceden planlanan birincil analizde dedektörün görmediği bir uçuş kullanıldı (136 hedef, 46 sahne). Birincil testte piksel uzaklıkları maske uzaklıklarından daha düşük P1 verdi (Δ = −0.0229, %95 güven aralığı [−0.0336, −0.0165]) ve bu farklılık piksel-kosinüsten geldi. Katsayı kararlılığı pratikte eşdeğerdi ve boyut etkileşimi sınanamadı. Keşifsel analizler, çapa dışı ESS aynı olsa da α'nın 0.005 ile 0.449, toplam ESS'in ise 5 ile 742 arasında farklılık gösterdiğine işaret etti. Yine keşifsel olarak, sadece sabit terimi ayarlamak ağırlıksız vekilin P1'ini 0.125 yükseltti ve ağırlıklandırma kazancının yalnız %24–33'ünü bıraktı. Bu ayardan sonra piksel–maske farkı −0.010'a kadar geriledi. Bir diğer keşifsel analizde, dar çekirdeklerde P1, çapa dışı ağırlık kütlesi sabit ridge düzenlileştirmesine göre küçük kaldığında çöktü. Düzenlileştirme bu kütleye göre ölçeklenince maske-Öklid P1'i en dar çekirdekte −0.123'ten 0.765'e yükseldi. LIME'da uzaklık karşılaştırmaları α'yı, toplam ESS'i, düzenlileştirmenin ağırlık kütlesine oranını ve sabit terime göre ayarlanmış uygunluğu da raporlamalıdır.

**Anahtar Kelimeler:** LIME, açıklanabilir yapay zeka, etkin örnek sayısı, yerel uygunluk, nesne tespiti, drone.

## GİRİŞ

Drone görüntülerindeki insanlar ve taşıtlar genelde karenin küçük bir kısmını kaplar. Yerel Yorumlanabilir Model-Bağımsız Açıklamalar (LIME) girdiyi pertürbe eder, model sonucunu kaydeder ve ağırlıklı bir doğrusal vekil model uydurur (Ribeiro vd., 2016). LIME, You Only Look Once (YOLO) tabanlı dedektörlere (Sejr vd., 2021) ve drone görüntülerine (Zhou vd., 2026) de uyarlanmıştır.

LIME her pertürbe örnek {{z}}'yi Denklem (1)'deki çekirdekle ağırlıklandırır.

[EQ1]

> Burada {{D}} örneğin özgün girdiden ne kadar uzak olduğunu ölçer, σ ise çekirdeğin genişliğini belirler (Ribeiro vd., 2016). Özgün formülasyon {{D}}'yi açıkta bırakır (Ribeiro vd., 2016). LIME'ın çekirdek genişliğine hassas olduğu da bilinmektedir (Garreau ve von Luxburg, 2020). Bu sebeple uzaklıkları, çapa dışı örneklerde aynı etkin örnek sayısını (ESS) verecek şekilde, önceden belirlenmiş bir tasarımla kıyasladık.

Pertürbasyon kümesinin bir satırı pertürbe edilmemiş girdidir. Biz buna çapa diyoruz. Küçük çekirdek genişliklerinde ağırlığın çoğu açıklanan örnekte toplanabilir (Gaudel vd., 2022). Küçük örnek ağırlıkları da ridge düzenlileştirmesinin hakim gelmesine sebep olur (Tan vd., 2023). İlk analizimiz, aynı-ESS tasarımında üç büyüklüğün denetimsiz kaldığını gösterdi. Bunlar çapa payı, dışarıda tutulan uygunluğun vekil sabit terimine bağımlılığı ve sabit ridge düzenlileştirmesinin çapa dışı ağırlık kütlesiyle etkileşimidir. Yeni bir uzaklık ya da açıklama yöntemi önermiyoruz. Bu bilinen mekanizmaların bir uzaklık karşılaştırmasını ne kadar değiştirdiğini ölçtük. Olumsuz ve sonuçsuz bulguları da raporluyoruz.

## ARKA PLAN VE İLGİLİ ÇALIŞMALAR

Denklem (2)'deki ESS,

[EQ2]

> ağırlıklı bir örneklemin kaç tane eşit ağırlıklı örneğe denk geldiğini verir (Martino vd., 2017). LEMON aynı büyüklüğü LIME tarzı bir çekirdekte kullanır (Qin vd., 2026). Bu sebeple ESS'in LIME'da tanı ölçütü olarak kullanılması yeni bir yaklaşım değildir. Sınırlı taramamızda, uzaklıkları aynı ESS'te kıyaslarken çapa payını da ölçen bir çalışma bulamadık.

BSED bir tespitin hedef skorunu, kutu örtüşmesi ile sınıf olasılığının en iyi çarpımı olarak tanımlar (Kuroki ve Yamasaki, 2024). Biz de bu skoru kullandık. Det-LIME açıklama haritasını regresyondan sonra bir konumsal ağırlıkla çarpar ve bu ağırlık tespit kutusunun merkezinden uzaklaştıkça azalır (Zhou vd., 2026). hk_2 türevimiz buna benzer bir ağırlığı örnek çekirdeğinin içine koyar. Bu bir tasarım tercihidir. Yeni bir yöntem değildir.

## YÖNTEM

### Veri ve dedektör

Dedektör olarak YOLO11n kullandık (Jocher ve Qiu, 2024). Eğitimde kullanılmayan gruplarda duyarlılığı taşıtlarda 0.94, insanlarda 0.34 idi. Veri sızıntısı denetimi, değerlendirme için ilk başta planladığımız 2026 gruplarının eğitim videosundan geldiğini gösterdi. Protokolü ortada hiçbir değerlendirme sonucu yokken güncelledik ve birincil kümeyi dedektörün görmediği tek uçuş olan 2024 uçuşu yaptık. Kareleri küçük resim korelasyonuna göre sahnelere ayırdık. Çıkarımın birimi sahnedir (Tablo 1). M2, aynı mimaride 46 tohumuyla eğitilmiş ikinci bir dedektördür ve 2026 gruplarının bir alt kümesinde değerlendirildi.

Tablo 1. Değerlendirme kümeleri.

| Küme | Rol | Görüntü / sahne / hedef | Not |
|---|---|---|---|
| 2024 uçuşu | Birincil | 62 / 46 / 136 | Eğitimde ve model seçiminde görülmedi |
| 2026 | İkincil | 268 / 184 / 577 | Eğitim videosuna yakın |
| M2 (2026 alt kümesi) | İkincil | 60 / 38 / 112 | Aynı mimari, eğitim tohumu 46 |
| Pilot | Yalnız seçim | 30 / 20 / 70 | Doğrulama kümesinden |

2024 kümesindeki küçük nesnelerin (< 32 px) hepsi insandı (55). 81 büyük nesnenin 72'si ise taşıttı. Bu sebeple sınıf ile boyut birbirine karışmıştır.

### Uzaklıklar ve çekirdek kalibrasyonu

Her görüntüyü basit doğrusal yinelemeli kümeleme (SLIC) ile yaklaşık 200 süperpiksele böldük (Achanta vd., 2012). Maske-kosinüs (m_cos), maske-Öklid (m_euc), piksel-kosinüs (p_cos) ve piksel-Öklid (p_euc) olmak üzere dört ana uzaklığı kıyasladık. Bunlara üç türev ekledik. Bunlar bir eksi yapısal benzerlik indeksi (SSIM) (p_ssim) (Wang vd., 2004), alan ağırlıklı bir Hamming uzaklığı (area) ve ağırlıkları hedef kutusundan uzaklaştıkça azalan hk_2'dir.

Her nesne, tohum ve uzaklık için σ'yı, 999 çapa dışı örneğin ESS'i bu örneklerin sayısının τ ∈ {0.75, 0.5, 0.25, 0.1, 0.03} kesrine eşit olacak şekilde ayarladık. Çapa payını Denklem (3) ile tanımladık.

[EQ3]

> Burada {{wa}} çapa ağırlığı, {{wi}} ise çapa dışı örneklerin ağırlıklarıdır. Çapayı da içeren toplam ESS'i aynı formülle hesapladık (Martino vd., 2017). Ağırlıksız bir vekili ve başvuru LIME uygulamasının varsayılan çekirdek genişliğini (σ = 0.25; Ribeiro, 2016) de tuttuk.

### Vekil model ve uygunluk ölçütleri

Bütün kollarda aynı ridge vekilini (Hoerl ve Kennard, 1970) uydurduk. Düzenlileştirmeyi λ = 1 aldık, sabit terimi düzenlileştirmeye dahil etmedik ve çapayı uydurmada tuttuk. Birincil ölçüt P1, vekilin dışarıda tutulan ortak bir maske kümesindeki ağırlıklı R²'sidir. P1'i maske tipi ve piksel tipi iki başvuru çekirdeği üzerinden ortaladık ve −1'de kırptık. Ağırlıklı R²'nin payı merkezlenmediği için P1, çapa skoruna yakın bir sabit terimi de ödüllendirir. İkinci ölçüt P2, katsayıların maske tohumları arasındaki kararlılığıdır. P2'yi katsayı vektörlerinin 10 tohum çifti üzerindeki ortalama Spearman sıra korelasyonu olarak hesapladık. Bu sebeple yüksek P2 daha kararlı bir açıklama demektir.

### İstatistiksel analiz

Hipotezleri, ölçütleri ve karar kurallarını değerlendirme verisini analiz etmeden önce dondurduk (Nosek vd., 2018). Güven aralıklarını (GA) bütün sahneleri yeniden örnekleyen bir bootstrap ile hesapladık (Field ve Welsh, 2007). Pratik önemi iki tek yönlü testle değerlendirdik (Lakens, 2017). En küçük ilgi çekici etki büyüklüğünü P1 için δ = 0.02, P2 için 0.05 aldık. Her karşıtlık dört karardan birini aldı. %95 GA sıfırı dışarıda bırakıyor, %90 GA (−δ, δ) aralığının içinde kalmıyor ve |Δ| ≥ δ ise pratikte farklı sayıldı. %95 GA sıfırı dışarıda bırakıyor ama %90 GA (−δ, δ) içinde kalıyorsa anlamlı ama önemsiz, yalnız ikinci koşul sağlanıyorsa pratikte eşdeğer, hiçbiri sağlanmıyorsa sonuçsuz sayıldı. H1, P1'in piksel ve maske uzaklıkları arasında farklılık gösterip göstermediğini sınadı. H2 aynı soruyu P2 için sordu. H3 bu etkinin nesne boyutuna bağlı olup olmadığına baktı. Pilot kümede τ* = 0.75 seçildi. Birincil sonuçlardan sonra üç keşifsel analiz ekledik. E1'de çapa payını ve toplam ESS'i kıyasladık, E2'de sadece sabit terimi çapa skoruna göre ayarladık, E3'te ise λ'yı çapa dışı ağırlık kütlesine göre ölçekledik. Burada λ = {{Wr}}/{{n}}, {{Wr}} = (1 − α)({{n}} + 1) ve {{n}} = 999 çapa dışı örnek sayısıdır.

## ARAŞTIRMA VE BULGULAR

**Birincil sonuçlar.** 2024 uçuşunda τ* = 0.75 iken P1, piksel-kosinüs dışındaki bütün uzaklıklarda 0.80'e yakındı (Tablo 2). Varsayılan çekirdek genişliğinde piksel uzaklıkları fiilen ağırlıksızdı (çapa dışı ESS/n = 1.000), maske-Öklid ise yereldi (0.905).

Tablo 2. 2024 uçuşunda dışarıda tutulan uygunluk (P1, %95 GA) ve kararlılık (P2). ESS/n çapa dışı örnekler üzerindendir.

| Kol | ESS/n | P1 | P2 |
|---|---|---|---|
| Ağırlıksız | 1.000 | 0.6235 [0.5065, 0.7218] | 0.2150 |
| m_euc, σ = 0.25 (varsayılan) | 0.905 | 0.8070 [0.7629, 0.8459] | 0.1559 |
| m_cos, τ = 0.75 | 0.750 | 0.8037 [0.7268, 0.8665] | 0.2009 |
| m_euc, τ = 0.75 | 0.750 | 0.8017 [0.7275, 0.8640] | 0.1996 |
| p_cos, τ = 0.75 | 0.750 | 0.7565 [0.6672, 0.8317] | 0.2037 |
| p_euc, τ = 0.75 | 0.750 | 0.8030 [0.7289, 0.8654] | 0.2035 |
| hk_2, τ = 0.75 | 0.750 | 0.8135 [0.7455, 0.8722] | 0.2261 |

H1'de piksel uzaklıkları maske uzaklıklarından daha düşük P1 verdi (Δ = −0.0229, %95 GA [−0.0336, −0.0165]) ve bu sonuç önceden belirlenen "pratikte farklı" kuralını karşıladı. Sonucun kapsamı dardır. Maske-Öklid ile piksel-Öklid pratikte eşdeğerdi ve farklılık piksel-kosinüsten geldi. Pratik önem 2δ'da ve sahne kümesi medyanında (−0.0127) kayboldu. H2'de kararlılık farkı +0.0033 [−0.0006, +0.0072] oldu ve kollar pratikte eşdeğerdi. Hiçbir sınıfın iki boyutta da yeterli nesnesi olmadığı için H3'ü sınayamadık. hk_2 türevinin p_euc'den farkı +0.0105 [−0.0008, +0.0282] oldu ve bu kıyaslama sonuçsuz kaldı. İkincil kümelerde H1 farkının işareti aynıydı ancak pratik önemi doğrulanmadı.

**Çapa payı (E1).** Çapa dışı ESS aynı olsa da çapa payı ve toplam ESS uzaklıklar arasında çok farklılık gösterdi (Tablo 3). m_euc ve area'da toplam ESS yaklaşık 5 ve 9 örneğe kadar geriledi. Diğer uzaklıklarda 599–742 oldu.

Tablo 3. τ = 0.75'te çapa payı ve toplam ESS (2024 uçuşu, tohum 0, hedef başına medyanlar, 1000 örnek).

| Kol | Çapa dışı ESS/n | α | Toplam ESS |
|---|---|---|---|
| Ağırlıksız | 1.00 | 0.001 | 1000 |
| m_euc | 0.75 | 0.449 | 4.96 |
| area | 0.75 | 0.326 | 9.35 |
| m_cos | 0.75 | 0.019 | 604 |
| p_euc | 0.75 | 0.020 | 599 |
| p_ssim | 0.75 | 0.013 | 676 |
| hk_2 | 0.75 | 0.011 | 698 |
| p_cos | 0.75 | 0.005 | 742 |

**Sabit terim (E2).** Sadece sabit terimi ayarlamak ağırlıksız P1'i 2024'te +0.125 [+0.090, +0.163] yükseltti. τ = 0.75 kollarının ağırlıksız vekile göre kazancı +0.133…+0.190'dan +0.033…+0.062'ye geriledi ve sadece %24–33'ü kaldı. Bu, ağırlıklandırma kazancının çoğunun sabit terimin çapa skoruna yaklaşmasından geldiğine işaret etmektedir. H1 karşıtlığı da −0.023'ten −0.010'a [−0.015, −0.005] kadar küçüldü.

**Ridge düzenlileştirmesi (E3).** λ = 1 iken m_euc'un P1'i τ = 0.1 ve 0.03'te, area'nın P1'i ise τ = 0.03'te sıfırın altına indi (Şekil 1, sol). λ'yı çapa dışı ağırlık kütlesine göre ölçeklediğimizde kayıpların büyük kısmı ortadan kalktı (Şekil 1, sağ). τ = 0.03'te m_euc'un P1'i −0.123'ten 0.765'e yükseldi. En düşük P1 değerleri, medyan çapa dışı ağırlık kütlesinin en küçük olduğu yerlerde görüldü (m_euc ve area'da 1'in altında). Ölçeklenmiş düzenlileştirmeyle beş uzaklığın hepsi τ = 0.03'te 0.75–0.79 P1'e ulaştı.

![Şekil 1](sekil1_TR.png)
Şekil 1. 2024 uçuşunda dışarıda tutulan uygunluk P1'in çapa dışı ESS kesri τ'ya göre değişimi. Solda sabit ridge düzenlileştirmesi λ = 1 (altı uzaklık, p_ssim gösterilmemiştir), sağda çapa dışı ağırlık kütlesi {{Wr}}'ye göre ölçeklenmiş düzenlileştirme, yani λ = {{Wr}}/{{n}} gösterilmiştir (beş uzaklık, τ = 0.5 hesaplanmamıştır). Sağdaki τ = 0.75 değerleri, λ'nın pratik fark yaratmadığı λ = 1 taramasından alınmıştır.

### Tartışma

Çapa dışı ESS aynı olduğunda çapanın ne kadar ağırlık alacağına uzaklık fonksiyonu karar verir. Bu sebeple ESS'i eşitlemek yerelliği eşitlemez. Dar çekirdeklerdeki çöküş α'nın kendisini izlemedi, çapa dışı ağırlık kütlesinin λ'ya oranını izledi. Bu, s-LIME ve GLIME'ın tanımladığı mekanizmaların (Gaudel vd., 2022; Tan vd., 2023) sonlu örneklemde ölçülmüş bir örneğidir.

H1, tek bir uçuşta τ* = 0.75'teki piksel-kosinüs hakkında bir ifadedir ve bir kısmı sabit terimden gelir. H2 pratikte eşdeğer kararlılık gösterdi. Sınıf ile boyut karıştığı için H3'ü sınayamadık. Birincil uçuşta hk_2 türevi piksel-Öklid'den pratikte daha iyi çıkmadı.

Aynı varsayılan σ piksel uzaklıklarını ağırlıksız bırakıp maske-Öklid'i yerel yaptığı için önerimiz, σ'nın uzaklıklar arasında sabit tutulmamasıdır. Bize göre bir karşılaştırma çapa dışı ESS'i, çapa payını ve toplam ESS'i vermeli, ridge düzenlileştirmesini de çapa dışı ağırlık kütlesine göre raporlamalı ya da ölçeklemelidir. Uygunluk hem sabit terim ayarıyla hem de ayarsız verilmelidir.

Birincil çıkarım 46 sahnede 136 hedef içeren tek bir bağımsız uçuşa dayanmaktadır ve sadece bir dedektör, birincil model için tek bir eğitim tohumu ve tek bir bölütleme kullandık. İnsan duyarlılığı düşüktü (0.34). Seçilen τ* de ızgaranın üst ucundadır. E1–E3 analizleri keşifseldir ve sonuçları önceden belirlenmiş bir tasarımda doğrulanmalıdır. P1 vekil uygunluğunu ölçer, insanlar için yararlılığı ölçmez.

## SONUÇ

Bu çalışmada LIME uzaklıklarını bir drone dedektöründe, aynı çapa dışı ESS'te kıyasladık. Piksel uzaklıkları maske uzaklıklarından daha düşük dışarıda tutulan uygunluk verdi ancak sonucun kapsamı dardı ve sabit terim ayarından sonra küçüldü. Keşifsel analizlerde sabit terim ile ridge düzenlileştirmesinin çapa dışı ağırlık kütlesine oranı daha büyük etkiler gösterdi ve çapa payı uzaklıklar arasında çok farklılık gösterdi. Bu sebeple LIME uzaklık karşılaştırmaları bu büyüklükleri uygunlukla birlikte raporlamalıdır. Analiz daha fazla bağımsız uçuşta, başka dedektörlerde ve boyut ile sınıfın dengelendiği bir tasarımda tekrarlanmalıdır.

## KAYNAKÇA

Achanta, R., Shaji, A., Smith, K., Lucchi, A., Fua, P., & Süsstrunk, S. (2012). SLIC superpixels compared to state-of-the-art superpixel methods. IEEE Transactions on Pattern Analysis and Machine Intelligence, 34(11), 2274–2282. https://doi.org/10.1109/TPAMI.2012.120
Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. Journal of the Royal Statistical Society: Series B (Statistical Methodology), 69(3), 369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x
Garreau, D., & von Luxburg, U. (2020). Explaining the explainer: A first theoretical analysis of LIME. In Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics (Proceedings of Machine Learning Research, Vol. 108, pp. 1287–1296). PMLR. https://proceedings.mlr.press/v108/garreau20a.html
Gaudel, R., Galárraga, L., Delaunay, J., Rozé, L., & Bhargava, V. (2022). s-LIME: Reconciling locality and fidelity in linear explanations. In T. Bouadi, E. Fromont, & E. Hüllermeier (Eds.), Advances in Intelligent Data Analysis XX: 20th International Symposium on Intelligent Data Analysis, IDA 2022 (Lecture Notes in Computer Science, Vol. 13205, pp. 102–114). Springer. https://doi.org/10.1007/978-3-031-01333-1_9
Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
Jocher, G., & Qiu, J. (2024). Ultralytics YOLO11 (Version 11.0.0) [Computer software]. Ultralytics. https://docs.ultralytics.com/models/yolo11
Kuroki, M., & Yamasaki, T. (2024). BSED: Baseline Shapley-based explainable detector. IEEE Access, 12, 57959–57973. https://doi.org/10.1109/ACCESS.2024.3391424
Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science, 8(4), 355–362. https://doi.org/10.1177/1948550617697177
Martino, L., Elvira, V., & Louzada, F. (2017). Effective sample size for importance sampling based on discrepancy measures. Signal Processing, 131, 386–401. https://doi.org/10.1016/j.sigpro.2016.08.025
Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. Proceedings of the National Academy of Sciences, 115(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114
Qin, Y., Sloan, P., Santos-Rodriguez, R., Mirmehdi, M., & de Menezes e Silva Filho, T. (2026). LEMON: Local explanations via modality-aware optimization (arXiv:2602.02786). arXiv. https://doi.org/10.48550/arXiv.2602.02786
Ribeiro, M. T. (2016). lime: Explaining the predictions of any machine learning classifier [Computer software]. GitHub. https://github.com/marcotcr/lime
Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 1135–1144). Association for Computing Machinery. https://doi.org/10.1145/2939672.2939778
Sejr, J. H., Schneider-Kamp, P., & Ayoub, N. (2021). Surrogate object detection explainer (SODEx) with YOLOv4 and LIME. Machine Learning and Knowledge Extraction, 3(3), 662–671. https://doi.org/10.3390/make3030033
Tan, Z., Tian, Y., & Li, J. (2023). GLIME: General, stable and local LIME explanation. In Advances in Neural Information Processing Systems (Vol. 36, pp. 36250–36277). Curran Associates. https://doi.org/10.52202/075280-1573
Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 13(4), 600–612. https://doi.org/10.1109/TIP.2003.819861
Zhou, J., Johnston, D. W., & Bent, B. (2026). Det-LIME: Detector-aware, multi-instance local interpretable model-agnostic explanations for automated marine mammal detection. Marine Mammal Science, 42(4), Article e70276. https://doi.org/10.1111/mms.70276
