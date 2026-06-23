# Agentic Bilgi Çıkarımı Sistemi

Uzun ve çok-modlu belgeler (PDF makaleler, raporlar) üzerinde soru-cevap yapan,
araç çağıran (tool-calling) bir ajan. Yaklaşım, bir insanın belge okuma refleksini
taklit ediyor: önce belgenin yapısına bakar, ilgili bölümü çeker, gerektiğinde
görseli inceler ve verdiği cevabı kaynağa karşı doğrular.

Mimari kararların arkasındaki gerekçeleri **[DESIGN.md](DESIGN.md)** içinde
ayrıntılı olarak ele aldım.



## Mimari (özet)
![Genel Mimari](img/general_architecture.jpg)


- **Parent-child:** Arama küçük chunk üzerinde yapılır, LLM'e ise bölümün tamamı
  verilir (token tavanına tabi).
- **Native hybrid:** Dense + sparse aramayı ve RRF füzyonunu tek bir Qdrant
  örneği üstlenir — yerel, buluta bağımlılık yok.
- **Güvenlik:** Kaçak döngülere karşı ModelCallLimit ve References bölümünün
  atlanması.
- **Gözlemlenebilirlik:** LangSmith tracing ve LangGraph Studio.

## Teknoloji

| Katman | Seçim |
|--------|-------|
| PDF parse | Docling (yapı/tablo/figür) + PyMuPDF (sayfa render) |
| Embedding | Ollama `qwen3-embedding:0.6b` (yerel, ücretsiz) |
| Vektör DB | Qdrant — native hybrid (dense + BM25 + RRF), kalıcı yerel |
| LLM | OpenRouter: `deepseek-v4-flash` (ajan) + `gemini-2.5-flash` (vision) |
| Ajan | LangChain `create_agent` (LangGraph graph → Studio) |

## Kurulum

**Gereksinimler:** Python 3.10+ ve yerel embedding için Ollama

```bash
# 1) Python bağımlılıkları
pip install -r requirements.txt

# 2) Yerel embedding modeli
ollama pull qwen3-embedding:0.6b

# 3) API anahtarları
cp config.example.json config.json

```

`config.json`:
```json
{
  "openrouter_api_key": "sk-or-v1-...",
  "langsmith_api_key": "lsv2_...",        // opsiyonel (tracing)
  "chat_model": "deepseek/deepseek-v4-flash",
  "vision_model": "google/gemini-2.5-flash",
  "embedding": { "provider": "ollama", "model": "qwen3-embedding:0.6b", "dim": 1024 }
}
```


## Kullanım

```bash
# Belgeleri vektör DB'ye yaz
python scripts/ingest.py                 # data/ altındaki tüm PDF'ler

# İnteraktif soru-cevap (CLI)
python -m src.cli --pdf data/attention_is_all_you_need.pdf
python -m src.cli --pdf data/rag_lewis_2020.pdf -q "What retriever does RAG use?"

# LangGraph Studio (görsel + interaktif, çok-belgeli)
python -m langgraph_cli dev
#   → https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024

# Preprocessing çıktısını incele (ağaç + chunk'lar)
python scripts/inspect_preprocessing.py data/rag_lewis_2020.pdf
```

> **Not:** Yerel Qdrant aynı anda yalnızca tek erişime izin verir. Studio açıkken
> CLI veya eval çalıştırmayın; dosya kilidi çakışır. İkisini ayrı zamanlarda
> çalıştırın.

## Demo

Üç örnek soru-cevap. Her biri için cevap çıktısı, LangSmith trace ağacı ve ajanın
araç kullanımı aşağıda.

### Demo 1 — "MPT-30B Instruct modeli bilimsel çalışmalarda nasıl kullanılmıştır?"

CLI:

<img src="img/chat_1_CLI.png" width="820">

LangSmith trace:

<img src="img/chat_1.png" width="820">

Ajan araç kullanımı:

<img src="img/chat_1_tool_usage.png" width="820">

### Demo 2 — "Multi-head attention'da kaç attention head vardır ve d_model nedir?"

CLI:

<img src="img/chat_2_CLI.png" width="820">

LangSmith trace:

<img src="img/chat_2.png" width="820">

Ajan araç kullanımı:

<img src="img/chat_2_tool_usage.png" width="820">

### Demo 3 — "RAG-Sequence ve RAG-Token arasındaki fark nedir?"

CLI:

<img src="img/chat_3_CLI.png" width="820">

LangSmith trace:

<img src="img/chat_3.png" width="820">

Ajan araç kullanımı:

<img src="img/chat_3_tool_usage.png" width="820">

## Test ve Değerlendirme

```bash
# Birim testler (≥3, harici servis gerektirmez — MockEmbedder)
python -m pytest tests/ -q                # 18 test

# Doğruluk ölçümü (5 gold soru-cevap çifti, gerçek ajan)
python eval/run_eval.py                   # → 5/5 = %100
```

## Proje Yapısı

```
src/
├── preprocessing/   models, loader (Docling), chunker (semantic/parent-child)
├── llm/             embeddings (Ollama/OpenAI/mock), client (OpenRouter chat+vision)
├── retrieval/       qdrant_index (native hybrid), index (numpy fallback), retriever
├── agents/          tools, validator, orchestrator (CLI ajan döngüsü)
├── agent.py         LangChain create_agent (Studio, çok-belgeli)
├── pipeline.py      build_index / build_corpus (+cache)
├── cli.py           komut satırı arayüzü
├── config.py        config.json yükleyici
└── observability.py LangSmith tracing
tests/               pytest birim testleri
eval/                gold Q&A + doğruluk ölçümü
scripts/             ingest, inspect_preprocessing
data/                örnek PDF'ler
DESIGN.md            mimari tasarım dokümanı
```

## İki Giriş Noktası

| | CLI (`src/cli.py`) | Studio (`src/agent.py`) |
|--|--------------------|--------------------------|
| Orkestrasyon | Elle yazılmış Orchestrator döngüsü | LangChain `create_agent` |
| Arayüz | Terminal | LangGraph Studio (görsel) |
| Altyapı | **Aynı** (Qdrant retriever, Validator, vision) | **Aynı** |
