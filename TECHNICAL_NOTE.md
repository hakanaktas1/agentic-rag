# Kısa Teknik Not

Sistem boyunca aldığımız en önemli iki tasarım kararı ve gerekçeleri.

## 1. Yerel native hybrid retrieval için Qdrant

Retrieval kalitesinde tek modalite yeterli değil: dense arama parafrazı, sparse (BM25)
ise tam terim eşleşmesini (isim, sayı, kısaltma) yakalıyor. İhtiyacımız ikisini birden,
tercihen tek bir yerde birleştiren bir altyapıydı.

Alternatifleri sırayla denedik. **FAISS** yalnızca dense vektör araması yapıyor; hybrid
için ayrıca BM25 ve füzyon mantığını elle yazmak gerekiyordu. **Chroma** dense tarafında
güçlü ama native sparse/hybrid desteğini yalnızca cloud sürümünde veriyor — yerel modda
"sparse vector indexing is not enabled in local" hatası alıyoruz. **Qdrant** ise dense +
sparse + RRF füzyonunu `FusionQuery` ile **tek DB'de ve tamamen yerel** sunuyor; veriyi
diske kalıcı yazıp gömülü modda çalıştığımız için ayrı bir sunucuya da ihtiyaç yok.

Bu karar, "API maliyeti / dış bağımlılık olmadan üretim kalitesinde hybrid retrieval"
hedefimizi doğrudan karşıladı. Embedding'i de yerel (Ollama + qwen3) tuttuğumuz için
retrieval hattının tamamı ücretsiz ve offline çalışıyor.

## 2. Parent-child (small-to-big) + güvenlik tavanları

Aramayı küçük chunk'larda (~256 token) yaparak eşleşmeyi keskinleştiriyoruz, ama LLM'e
o chunk'ı değil, ait olduğu **bölümün tam metnini** veriyoruz; böylece cevap için yeterli
bağlam sağlanıyor. Bu ayrım, retrieval isabeti ile cevap kalitesini ayrı ayrı optimize
etmemizi sağladı.

Bu kararın bir bedeli olduğunu test sırasında somut olarak gördük: belirsiz bir sorgu,
chunk'lanmış devasa bir "References" bölümünü parent olarak çekip her ajan adımında
yeniden gönderince tek bir çalışmada **1.1M token** harcandı. Buna karşı üç koruma
ekledik — parent metnine token tavanı, References/Acknowledgments gibi gürültü
bölümlerini chunk'lamama ve ajana run başına çağrı sınırı (`ModelCallLimit`). Aynı
sorgu sonrasında **32K token**'a indi. Bu, tasarımın yalnızca "doğru çalışması" değil,
sınır durumlarda da güvenli olması gerektiğini gösteren en öğretici noktaydı.
