# Architecture Decision Records (ADRs)

This document summarizes the key engineering decisions behind `ximhai-rag` and why alternatives were rejected.

## System Overview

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

## ADR-01: Reconstruct hierarchy from the printed Índice, not Markdown headings
- **Context:** VLM transcription (`Qwen3-VL-8B-Instruct`) produced inconsistent `#`/`##` heading levels (whole paragraphs labeled as headings).
- **Decision:** Parse the book's printed table of contents (`# Índice`) as the source of truth for `campo_formativo` → `proyecto` page ranges.
- **Improvement in v0.2:** `parse_indice()` now auto-detects the end of the table of contents from the lowest listed page number rather than hardcoding `<!-- fuente: 014.jpg -->`, making the parser reusable across other textbooks.

## ADR-02: Support all three pedagogical phase schemes (22 phases)
- **Context:** Supporting only the *Lenguajes* phase sequence left `chunk.fase` null in 27/38 projects.
- **Decision:** Define a closed alias dictionary covering *Lenguajes*, *indagación científica*, and *sociocrítico* schemes, matching both `#`/`##` and standalone bold (`**...**`) headings with a `FASE_MATCH_SLACK` length guard so project titles containing phase words are never misclassified.

## ADR-03: Hybrid retrieval via Reciprocal Rank Fusion (RRF) with adaptive context expansion
- **Context:** The original hard fallback threshold (`MAX_ACCEPTABLE_DISTANCE = 0.93`) discarded valid rank-1 vector hits on semantic paraphrases (`para_02`, `para_03`, `para_05`), dropping hybrid Hit@1 to 12/16 (MRR 0.792) — worse than pure vector (13/16, MRR 0.865).
- **Decision:** Order retrieval as follows:
  1. Exact or fuzzy project-title match → vector search restricted to that project.
  2. **Reciprocal Rank Fusion (RRF)** (`k=60`, `vector_weight=1.1`, `lexical_weight=1.0`) combining top distinct projects from `sqlite-vec` and `FTS5/BM25` (keeping the vector chunk id as anchor when present, and returning empty on pure vector noise above `1.25` with zero lexical hits).
  3. Apply a relative `rrf_score` margin (`RRF_MIN_RATIO = 0.80`) for focused context in `search_context()` without ever dropping rank 1.
  4. Start with a small `±5`-chunk window; expand to the full project only if the LLM responds with a no-answer phrase.
- **Measured result:** Overall Hit@1 improved **75.0% → 87.5%** (14/16), MRR **0.792 → 0.875**, and paraphrase Hit@1 **50.0% → 75.0%** while keeping **8/8 (100%)** on keyword queries.

## ADR-04: Native LLM tool-calling over regex and small intent classifiers
- **Context:** Regex routing broke on unexpected phrasing/accents; zero-shot embedding routing scored 10/15; a fine-tuned `BatchAllTripletLoss` classifier scored 10/16 due to overfitting. See `experiments/intent_classifier/`.
- **Decision:** Delegate tool selection and argument extraction to the LLM's native tool-calling interface. Deterministic tools (`listar_proyectos`, `buscar_metadato`, `mostrar_texto_citado`, `listar_fases_proyecto`) return database text directly without LLM paraphrasing.

## ADR-05: Decoupled LLM backends (`OpenAI-compatible`, `Ollama`, `Transformers`)
- **Context:** Embedding `Qwen3-8B` directly via `transformers` required ≥20 GB VRAM inside the app process, and Gemma 4 triggered a reproducible ROCm kernel crash (`HSA_STATUS_ERROR_EXCEPTION`).
- **Decision:** Define a unified `LLMClient` protocol with `OpenAICompatibleClient` (for `llama-server`, `vLLM`, cloud APIs; includes `enable_thinking: false`), `OllamaClient` (local chat + tools), and lazy-loaded `TransformersLocalClient`.

## ADR-06: Layered guardrails and isolated multi-turn state
- **Decision:** Every turn passes through: (1) human-teacher escalation rules, (2) anti prompt-injection regex (ES/EN), (3) optional **Llama Guard 3** (`llama-guard3:1b`) input/output classification via Ollama, and (4) SQLite `ConversationStore` with a bounded window (`MAX_TURNS`). Blocked inputs are never persisted to history.

## ADR-07: Grouped train/eval split to eliminate embedder fine-tuning leakage
- **Context:** The original `build_finetune_dataset.py` expanded 4–5 query templates per project/phase passage and then ran a random 90/10 shuffle, causing identical passages to appear in both train and eval. It also hardcoded `chunk_ids` for curated cases.
- **Decision:** `training/build_finetune_dataset.py` defaults to `--split-mode group`, holding out entire projects before template expansion and asserting zero passage overlap between train and eval. Curated cases are resolved dynamically by title or text substring.
