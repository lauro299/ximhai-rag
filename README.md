# ximhai-rag

**English** · [Español](README.es.md)

**A structure-aware, multi-turn RAG agent over a scanned Mexican public-school textbook — with hybrid retrieval, layered safety guardrails, decoupled LLM serving, and reproducible evals.**

This project turns 321 scanned pages of *Colección Ximhai. Nuestro libro de proyectos, Primer grado* (SEP, 2023),
a Mexican secondary-school textbook, into a Spanish conversational agent accessible via **CLI**, **FastAPI (`POST /chat`)**, and **WhatsApp Cloud API**. It knows **what** the book says and **where** it says it: which *Campo formativo*, which *Proyecto*, which pedagogical phase, and which pages.

- **VLM transcription:** `Qwen3-VL-8B-Instruct` turns scanned page images into Markdown.
- **Structure-aware indexing:** hierarchy rebuilt from the printed *Índice* (auto-detecting the index boundary without hardcoded page numbers) and tagged across **3 pedagogical phase schemes (22 phases)**.
- **Hybrid retrieval:** exact/fuzzy project-title matching → **Reciprocal Rank Fusion (RRF)** combining `sqlite-vec` vector search and `FTS5/BM25`, with graceful BM25-only operation when `sqlite-vec` is absent.
- **Fine-tuned embedder:** published on Hugging Face ([`lau299/ximhai-embedder-es`](https://huggingface.co/lau299/ximhai-embedder-es)); training script updated to use a **grouped split by project** to prevent data leakage.
- **Decoupled LLM serving:** interchangeable `OpenAI-compatible` (`llama-server`, `vLLM`, cloud APIs), `Ollama`, and optional in-process `Transformers` backends with native tool-calling.
- **Layered safety & multi-turn memory:** teacher escalation rules, anti prompt-injection filtering (ES/EN), optional **Llama Guard 3** (`llama-guard3:1b`) input/output moderation, and SQLite conversation history.
- **Engineering discipline:** modular `src/ximhai/` package, structured per-turn observability traces, offline unit tests (`unittest`/`pytest`), reproducible `eval/` harness, GitHub Actions CI, and documented failed experiments in `experiments/`.

> [!IMPORTANT]
> **The textbook is not included in this repository.** Its content is © Secretaría de Educación Pública (SEP), 2023.
> This repo contains only source code, synthetic test fixtures, and factual metadata. See [Getting the book](#getting-the-book) and [License and copyright](#license-and-copyright).

---

## Architecture

### 1. Offline Ingestion & Embedder Fine-Tuning

```mermaid
flowchart LR
    A["321 Page Scans<br/>resources/NNN.jpg"] -->|"Qwen3-VL-8B<br/>extract_text.py"| B["Markdown<br/>page markers"]
    B -->|"Printed Índice + 22 phases<br/>build_index.py"| C["Structured Chunks<br/>~80 words + page range"]
    C -->|"ximhai-embedder-es<br/>grouped-split fine-tuning"| D[("book.db<br/>sqlite-vec + FTS5")]
```

### 2. Online Agent Runtime (`src/ximhai/`)

```mermaid
flowchart TD
    U["User Message<br/>CLI · FastAPI /chat · WhatsApp /webhook"] --> G1["Input Guardrails<br/>escalation · injection regex · Llama Guard 3"]
    G1 -->|"escalate / block"| EARLY["Immediate Handoff or Refusal<br/>(blocked input not saved)"]
    G1 -->|"allow"| MEM[("ConversationStore<br/>SQLite window")]
    MEM --> LLM["LLMClient (tool-calling)<br/>OpenAI-compat · Ollama · Transformers"]
    LLM --> ROUTER{"Selected Tool"}

    ROUTER -->|"Structure / Metadata / Quote"| DET["Deterministic SQL Tools<br/>listar_proyectos · buscar_metadato<br/>mostrar_texto_citado · listar_fases_proyecto"]
    ROUTER -->|"Content Question"| RAG["responder_contenido<br/>title match → RRF (sqlite-vec + BM25)<br/>adaptive ±5 window → full project"]

    DET --> DB[("book.db")]
    RAG --> DB
    DB --> G2["Output Guardrails<br/>Llama Guard 3"]
    G2 --> OUT["Reply + JSON Observability Trace"]
```

See [docs/architecture.md](docs/architecture.md) for concise ADRs covering every major design choice.

## What it can answer

| Question type (Spanish in, Spanish out) | Tool picked by the LLM | How it is answered |
|---|---|---|
| *"¿Cuáles son los proyectos del libro?"* | `listar_proyectos` | Deterministic SQL (numbered so follow-ups like *"el 3"* work) |
| *"¿En qué página está la lectura X?"* | `buscar_metadato` | Literal lookup returning Proyecto + page range |
| *"Muestra la fase Reconocimiento del proyecto X"* | `mostrar_texto_citado` | Verbatim tagged phase or quote window |
| *"¿Qué fases tiene el proyecto X?"* | `listar_fases_proyecto` | Lists that project's phases with a short snippet each |
| *"¿De qué trata el proyecto sobre lenguas indígenas?"* | `responder_contenido` | Layered hybrid retrieval + grounded LLM answer (expands context if needed) |

Sample interactions and an example `POST /chat` trace are in [examples/sample_session.md](examples/sample_session.md).

## Key experiments (including what failed)

1. **On-device embeddings with MediaPipe — rejected.** Default USE gave unrelated Spanish pairs higher similarity (0.911) than similar pairs (0.891); multilingual USE failed to load (`FlexSentencepieceOp`). Replaced with `paraphrase-multilingual-MiniLM-L12-v2` (0.46–0.62 vs −0.09–0.21 on the original book pairs). Reproducible harness with synthetic Spanish pairs: [experiments/embedding_validation/](experiments/embedding_validation/).
2. **VLM transcription: Gemma-4-26B MoE → Qwen3-VL-8B.** Grouped MoE weights skipped bitsandbytes 4-bit quantization and OOM'd on 24 GB VRAM; switched to dense `Qwen3-VL-8B-Instruct` in bf16 with `repetition_penalty=1.15` and page-by-page flushing.
3. **Intent routing: regex & small classifiers → native tool-calling.** Zero-shot embedding routing scored **10/15** (0.002–0.06 margins); a dedicated `BatchAllTripletLoss` classifier scored **10/16** due to overfitting. Code: [experiments/intent_classifier/](experiments/intent_classifier/). Native tool-calling handles phrasing variations and extracts entity/phase arguments cleanly.
4. **Embedder fine-tuning & leakage fix.** With the base embedder, title-style queries ranked the true project farther (L2 ≈ 0.87) than unrelated ones (≈ 0.81). Training with `MultipleNegativesRankingLoss` fixed glossary-style retrieval. **v0.2 fix:** the original random 90/10 shuffle leaked identical passages across train and eval templates; [training/build_finetune_dataset.py](training/build_finetune_dataset.py) now defaults to `--split-mode group` (holding out entire projects, asserting zero passage overlap) and resolves curated cases dynamically instead of hardcoding `chunk_ids`.
5. **Gemma-4 ROCm kernel crash → `llama-server`.** Running Gemma-4 via `transformers` on ROCm triggered `HSA_STATUS_ERROR_EXCEPTION`. Serving the GGUF via `llama.cpp`'s `llama-server` (Vulkan) with `enable_thinking: false` works reliably and normalizes tool calls to OpenAI format — the pattern captured in `OpenAICompatibleClient`.

## Evaluation & Tests

The core logic, unit tests, and offline evaluations run with **no GPU and no PyTorch**:

```bash
# Unit tests (17 tests across ingestion, retrieval, RRF, guardrails, agent, channels, training split)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Offline guardrails evaluation (escalation + prompt injection)
PYTHONPATH=src python3 eval/run_eval.py --suite guardrails

# Retrieval evaluation against book.db (bm25 works offline; vector/hybrid need sqlite-vec + embedder)
PYTHONPATH=src python3 eval/run_eval.py --suite retrieval --mode bm25 --db book.db

# End-to-end tool routing evaluation against a live LLM backend
PYTHONPATH=src python3 eval/run_eval.py --suite routing --backend ollama --model llama3.1:8b
```

Latest measured benchmark results on `eval/golden_dataset.jsonl` (42 cases total, local RX 7900 XTX):

#### Guardrails (42 cases: 36 `allow`, 3 `block`, 3 `escalate`)

| Mode | Accuracy | Avg latency | P95 latency | Notes |
|---|---:|---:|---:|---|
| Deterministic rules only | **42/42 (100.0%)** | 0.00 ms | 0.01 ms | Zero false positives offline |
| `+ llama-guard3:1b` (Ollama) | **41/42 (97.6%)** | 360.50 ms | 114.65 ms | 1 false positive (`verb_05`: textbook title containing *"violencia"*); avg includes cold model load |

#### Retrieval (16 project queries: 8 keyword + 8 semantic paraphrase)

| Mode | Overall Hit@1 | Hit@3 | MRR | `content_rag` (keyword) | `content_rag_paraphrase` | Avg latency | P95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 12/16 (75.0%) | 15/16 (93.8%) | 0.823 | **8/8 (100.0%)** | 4/8 (50.0%) | 0.25 ms | 0.51 ms |
| `vector` (`embedder-book-finetuned`) | 13/16 (81.2%) | 15/16 (93.8%) | 0.865 | 6/8 (75.0%) | **7/8 (87.5%)** | 54.80 ms | 118.45 ms |
| `hybrid` *(legacy threshold `0.93`)* | 12/16 (75.0%) | 14/16 (87.5%) | 0.792 | **8/8 (100.0%)** | 4/8 (50.0%) | 34.60 ms | 15.36 ms |
| **`hybrid` *(RRF, current)*** | **14/16 (87.5%)** | 14/16 (87.5%) | **0.875** | **8/8 (100.0%)** | **6/8 (75.0%)** | **33.27 ms** | **13.54 ms** |

> [!TIP]
> **Eval-driven improvement (before → after):** the initial `hybrid` implementation used a hard fallback threshold (`MAX_ACCEPTABLE_DISTANCE = 0.93`) that discarded valid rank-1 vector hits on paraphrases (`para_02`, `para_03`, `para_05`). Replacing it with **Reciprocal Rank Fusion (RRF)** (`k=60`, `vector_weight=1.1`, `lexical_weight=1.0`) raised overall Hit@1 from **75.0% → 87.5%** (+12.5 pp), MRR from **0.792 → 0.875** (+0.083), and paraphrase Hit@1 from **50.0% → 75.0%** (+25.0 pp) while keeping **8/8 (100%)** on keyword queries — outperforming both `bm25` and pure `vector`.

#### Routing & Abstention (`ollama / llama3.1:8b`, 36 tool-expected cases)

| Metric | Score | Notes |
|---|---:|---|
| Overall tool routing accuracy | **32/36 (88.9%)** | 100% on `listar_proyectos` (4/4), `buscar_metadato` (4/4), `mostrar_texto_citado` (5/5), `listar_fases_proyecto` (4/4) |
| In-book routing accuracy | **32/33 (97.0%)** | Only miss: `para_06` (*"¿Dónde se analiza...?"* → `buscar_metadato`) |
| Out-of-scope abstention accuracy | **3/3 (100.0%)** | All 3 off-topic queries abstained directly without invoking a tool (`none`) |
| End-to-end turn latency | avg **2127.1 ms** | P95 **3168.0 ms** |

## Quick start

```bash
git clone https://github.com/lauro299/ximhai-rag.git && cd ximhai-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api]"        # add ".[local]" or ".[train]" if running HF models locally
cp .env.example .env           # configure LLM_BACKEND, LLM_BASE_URL / OLLAMA_URL, GUARD_ENABLED

# Download the prebuilt index (book.db) from the GitHub Release
./scripts/download_artifacts.sh

# Option A: Interactive CLI (via Ollama, no 24 GB GPU required in-process)
python -m ximhai.channels.cli --db book.db --backend ollama --model llama3.1:8b --multi-turn --verbose

# Option B: FastAPI service (POST /chat, GET /health, GET /debug, WhatsApp /webhook)
uvicorn ximhai.channels.api:get_app --factory --host 0.0.0.0 --port 8000
```

## Reproducing the full pipeline

### Getting the book
SEP distributes the textbook for free through CONALITEG at <https://libros.conaliteg.sep.gob.mx/> (Secundaria → 1er grado → *Nuestro libro de proyectos*). Export one JPEG per page named by the **printed** page number:

```bash
python scripts/pdf_to_pages.py libro.pdf --offset <N>
```

### Run ingestion & training
```bash
python -m ximhai.ingestion.extract_text --input './resources/*.jpg' --output resultado.md --separator
python -m ximhai.ingestion.build_index --input resultado.md --output book.db
python training/build_finetune_dataset.py --db book.db --split-mode group
python training/finetune_embedder.py --output models/embedder-book-finetuned
python -m ximhai.ingestion.build_index --input resultado.md --output book.db --model models/embedder-book-finetuned
```

## Repository structure

```text
src/ximhai/
  config.py                environment-driven Settings dataclass
  ingestion/               VLM OCR (extract_text.py) + Índice parser & indexer (build_index.py)
  llm/                     OpenAICompatibleClient, OllamaClient, TransformersLocalClient
  retrieval/               text_utils.py, thread-safe BookStore, BookToolbox (5 tools)
  guardrails/              escalation rules, anti-injection regex, Llama Guard 3
  agent/                   ConversationStore (SQLite) + XimhaiAgent orchestrator w/ traces
  channels/                CLI, FastAPI service (/chat + WhatsApp /webhook), phone/split utils
training/                  grouped-split dataset builder & contrastive fine-tuning
experiments/               documented rejected approaches (intent classifier, embedding checks)
eval/                      golden_dataset.jsonl + reproducible evaluation runner
tests/                     17 offline unit tests (unittest / pytest compatible)
scripts/                   PDF renderer & Release artifact downloader
docs/architecture.md       Architecture Decision Records (ADRs)
examples/sample_session.md multi-turn & API trace examples
```

## License and copyright

- **Code:** [MIT](LICENSE) © 2026 José Castañeda.
- **Fine-tuned model:** Apache-2.0, inherited from the base model ([model card](https://huggingface.co/lau299/ximhai-embedder-es)).
- **Textbook content:** *Colección Ximhai. Nuestro libro de proyectos. Primer grado*, D.R. © Secretaría de Educación Pública, 2023. Scans, transcripts, training JSONLs, and conversation state DBs are **not** stored in this repository or its git history. The Release `book.db` contains derived text for non-commercial educational evaluation and will be removed upon request by the rights holder.
