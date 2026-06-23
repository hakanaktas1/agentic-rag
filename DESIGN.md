# Mimari Tasarım

Uzun, çok-modlu belgeler üzerinde araç çağıran bir ajanla soru-cevap yapan agentic bir
sistem kurduk. Bu doküman, bileşen seçimlerini ve bunların arkasındaki gerekçeleri
özetliyor.



## Genel Akış

![Genel Mimari](img/general_architecture.jpg)

## 1. Belge Ön İşleme

| Adım | Araç |
|------|------|
| Yapı + metin + tablo + figür | Docling (OCR kapalı) |
| Sayfa görüntüsü (vision) | PyMuPDF `get_pixmap` |

Docling'i seçtik çünkü ML tabanlı layout analiziyle başlık hiyerarşisini, tabloları ve
figürleri güvenilir şekilde çıkarıyor. PDF'lerin gömülü içindekiler verisine
güvenemiyoruz — test setimizdeki üç belgeden birinde bu alan tamamen boştu. Docling
yapıyı bu veriden bağımsız ürettiği için bu sorunu baştan ortadan kaldırıyor. Parse
maliyeti diske cache'lenerek bir kez ödeniyor.

Docling'in kendi chunker'ını kullanmadık; chunking, retrieval kalitesini doğrudan
belirlediği için bu adımı bilinçli olarak ayrı tuttuk. Bölüm derinliği başlık
numarasından türetiliyor (`2.1` → seviye 2). Çıktı olarak `Document → Node ağacı`
elde ediyoruz (başlık, sayfa aralığı, breadcrumb, metin).

**Semantic Chunking.** Sadece yaprak bölümler chunk'lanıyor. Bölüm 512 token'ın altındaysa tek
chunk olarak bırakılıyor; üstündeyse cümle sınırlarında ~256 token hedefiyle
bölünüyor (max 512, min 100).

Asıl mesele kesimin *nerede* yapıldığı. Sabit token sayısında kesmek bir cümleyi ya da
bir fikri ortadan bölebiliyor; biz bunun yerine **anlam sınırında** kesiyoruz. Embedder
verildiğinde bölüm cümlelere ayrılıyor, her cümle embed ediliyor ve ardışık cümleler
arasındaki kosinüs benzerliği hesaplanıyor. Benzerliğin belirgin şekilde düştüğü — yani
konunun değiştiği — noktaları sınır kabul edip cümleleri token bütçesine göre bu
sınırlarda paketliyoruz (semantic breakpoint). Embedder verilmediğinde ise daha hafif
bir yola, deterministik cümle-paketlemeye düşüyoruz; bu da en azından cümle bütünlüğünü
koruyor.

- ~256 token hedefini seçtik çünkü daha büyük chunk'lar embedding'i seyreltiyor ve
  eşleşme keskinliğini düşürüyor.
- Overlap kullanmıyoruz — bağlamı semantic sınır + parent genişlemesiyle koruyoruz,
  ayrıca bir overlap mekanizmasına ihtiyaç duymuyoruz.
- References / Acknowledgments bölümlerini kasıtlı olarak chunk'lamıyoruz: bu kısımlar
  QA için sadece gürültü üretiyor, üstüne devasa parent'lar doğurup token maliyetini
  patlatıyor.

Bölüm ağacını `outline.json` olarak dışa veriyoruz. Bozuk PDF ya da başlıksız belge
durumunda sistem graceful degradation ile devam ediyor.

---

## 2. Yapısal Navigasyon

Belgeyi bir `Node` ağacı olarak tutuyoruz; her düğüm bir `section_path` (breadcrumb)
taşıyor. Bu breadcrumb iki işi birden görüyor: ajan için navigasyon haritası, chunk'lar
için ise contextual prefix kaynağı. `get_outline` bu ağacı ajana veriyor; ajan da
`retrieve_context`'e belge adını geçirerek aramayı doğrudan ilgili belgeyle
sınırlandırabiliyor.

---

## 3. Retrieval

### Hibrit arama (Qdrant native)

| Bileşen | Kaynak | Yakaladığı |
|---------|--------|-----------|
| Dense | qwen3-embedding (Ollama, 1024-dim) → Qdrant cosine | anlamsal benzerlik |
| Sparse | BM25 (FastEmbed) → Qdrant | tam terim (isim, sayı, kısaltma) |
| Füzyon | Qdrant `FusionQuery(RRF)` | iki sıralamayı birleştirir |

Dense tarafı parafrazı yakalıyor, sparse tarafı ise tam terim eşleşmesini; ikisi
birlikte tek modaliteye göre belirgin şekilde daha iyi sonuç veriyor. Füzyon dahil
tüm hybrid akış Qdrant'ın Query API'si üzerinden, tek DB'de ve tamamen yerel çalışıyor.
FAISS'i elemiştik çünkü sadece dense destekliyor; Chroma'nın sparse desteği de yalnızca
cloud tarafında mevcut. Veriyi `.cache/qdrant`'a kalıcı olarak yazıyoruz (embedded mod,
ayrı bir sunucu çalıştırmıyoruz). Test ortamı için NumPy + BM25S ile in-memory bir
fallback da elimizde duruyor.

### Contextual prefix

Her chunk, kendi bağlamıyla birlikte indekleniyor: `embedding_text = breadcrumb + chunk`.
Breadcrumb, chunk'ın belge içindeki konumunu hem dense hem BM25 tarafına taşıyor.

### Parent-child (small-to-big)

Arama küçük chunk üzerinde yapılıyor (bu, eşleşmeyi keskinleştiriyor); bir eşleşme
bulunduğunda LLM'e o bölümün tam metni veriliyor (böylece yeterli bağlam sağlanmış
oluyor). Aynı bölümden gelen birden fazla chunk birleştiriliyor. Parent metni, token
tavanına göre kırpılıyor.

### Çok-belgeli

`MultiDocRetriever`, her belgede bağımsız olarak arama yapıyor. Soru belirli bir belgeye
özgüyse ajan belge adını geçiriyor ve arama o belgeye kapanıyor; aksi durumda tüm
belgelerde arama yapılıp sonuçlar kaynak belgesiyle etiketleniyor.

---

## 4. Ajan

LangChain `create_agent` ile tek, araç çağıran bir ajan kurduk; bu, derlenmiş bir
LangGraph graph'ı olarak LangGraph Studio'da görsel ve interaktif şekilde çalışıyor.
Model olarak deepseek-v4-flash (OpenRouter) kullanılıyor, vision tarafında ise
gemini-2.5-flash devrede.

| Araç | Rol |
|------|-----|
| `list_documents` | mevcut belgeler |
| `get_outline` | yapısal navigasyon |
| `retrieve_context` | hibrit retrieval + parent genişletme |
| `view_figure` | görsel/figür soruları |
| `cross_check` | doğrulama |

Araç çağırma sırasına ajan kendisi karar veriyor. Dağıtık çok-ajan mimarisi yerine
tek, sağlam bir ajan ve uzmanlaşmış araçlar yaklaşımını tercih ettik.

`ModelCallLimitMiddleware(run_limit=8)` ile run başına LLM çağrı sayısını
sınırlıyoruz; limite ulaşıldığında sistem zarif bir şekilde sonlanıyor. Bu, kaçak
döngüleri ve token patlamalarını engellemek için kritik bir güvenlik katmanı.

İki giriş noktamız var — CLI (`src/cli.py`, özel orchestrator) ve Studio
(`src/agent.py`, `create_agent`) — ikisi de aynı altyapıyı paylaşıyor, tek fark
orkestrasyon katmanında.

---

## 5. Doğrulama

`cross_check`, ayrı bir LLM çağrısı olarak çalışıyor (üreten ile doğrulayan farklı
çağrılar): taslak cevabı getirilen kaynaklara karşı denetliyor ve `grounded /
confidence / issues` döndürüyor. Bu adımda o turda getirilen bağlam yeniden
kullanılıyor, ek bir arama yapılmıyor. Kanıt yoksa sistem bir şey uydurmak yerine
yetersizliği açıkça bildiriyor. Vision çağrılarında token üst sınırı uygulanıyor.

---

## 6. Bellek

Belleği üç katmanda ele alıyoruz:

- **Belge belleği (kalıcı):** parse edilen ağaç ve embedding'ler diske yazılıyor;
  aynı PDF bir daha işlenmiyor (kalıcı vektör DB sayesinde).
- **Kısa vadeli bellek (thread düzeyi):** Ajana kısa vadeli, thread düzeyinde
  kalıcılık eklemek için `create_agent`'a bir **checkpointer** veriyoruz. Bu sayede
  aynı thread içindeki konuşma durumu (mesaj geçmişi) saklanıyor ve ajan aynı oturum
  boyunca önceki adımları ve soruları hatırlayabiliyor.
- **Uzun vadeli bellek (planlanan):** Oturumlar arası kalıcılık için **MongoDB**
  planlıyoruz; **session bazlı sohbet geçmişi (chat history)** tutacağız. Böylece
  kullanıcı oturumları thread ömründen bağımsız olarak kalıcı olacak ve geçmiş
  konuşmalara geri dönülebilecek.

---

## Önemli Kararlar

1. **Yapı çıkarımını chunking'den ayrıştırdık.** Docling sağlam yapıyı çıkarıyor,
   kendi katmanımız retrieval kalitesine odaklı chunking'i üretiyor.
2. **Yerel native hybrid için Qdrant'ı seçtik.** Dense + sparse + RRF tek DB'de ve
   tamamen yerel çalışıyor.
3. **Parent-child yapısını güvenlik tavanlarıyla birlikte kurduk.** Token tavanı,
   References bölümünü atlama ve ModelCallLimit — bunları eklememizin sebebi, tek bir
   kaçak çalışmada 1.1M token harcandığını gözlemlememizdi; bu rakamı 32K'ya
   indirdik.
4. **Çok-belgeli retrieval'ı belge-kapsamlı tasarladık.** Kapsamı belirlenmemiş
   cross-doc skorları birbiriyle kıyaslanabilir değil; ajan belge adını geçirerek
   doğru belgeden grounding sağlıyor.

## Teknoloji

| Katman | Seçim |
|--------|-------|
| PDF parse | Docling + PyMuPDF |
| Embedding | qwen3-embedding:0.6b (Ollama, yerel) |
| Vektör DB | Qdrant native hybrid (kalıcı, yerel) |
| LLM | OpenRouter — deepseek-v4-flash + gemini-2.5-flash |
| Ajan | LangChain create_agent (LangGraph / Studio) |
| Gözlemlenebilirlik | LangSmith |

## Test ve Değerlendirme

- `tests/` — 18 birim testi (harici servis gerektirmiyor).
- `eval/` — 5 gold soru-cevap çiftiyle doğruluk ölçümü yapılıyor.
