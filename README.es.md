# ximhai-rag

[English](README.md) · **Español**

**Un agente RAG multi-turno que entiende la estructura de un libro de texto escolar mexicano escaneado — con recuperación híbrida, guardrails en capas, serving LLM desacoplado y evaluaciones reproducibles.**

Este proyecto convierte las 321 páginas escaneadas de *Colección Ximhai. Nuestro libro de proyectos, Primer grado* (SEP, 2023) en un agente conversacional en español accesible por **CLI**, **FastAPI (`POST /chat`)** y **WhatsApp Cloud API**. Sabe **qué** dice el libro y **dónde** lo dice: *Campo formativo*, *Proyecto*, fase pedagógica y páginas.

- **Transcripción con VLM:** `Qwen3-VL-8B-Instruct` convierte las páginas escaneadas a Markdown.
- **Indexado consciente de la estructura:** reconstruye la jerarquía desde el *Índice* impreso (detectando automáticamente el fin del índice sin números de página hardcodeados) y etiqueta **3 esquemas de fases pedagógicas (22 fases)**.
- **Recuperación híbrida:** match exacto/difuso de título → **Reciprocal Rank Fusion (RRF)** combinando búsqueda vectorial (`sqlite-vec`) y `FTS5/BM25`, con degradación limpia a BM25 si `sqlite-vec` no está disponible.
- **Embedder fine-tuneado:** publicado en Hugging Face ([`lau299/ximhai-embedder-es`](https://huggingface.co/lau299/ximhai-embedder-es)); script de entrenamiento actualizado con **split agrupado por proyecto** para eliminar data leakage.
- **Serving LLM desacoplado:** backends intercambiables `OpenAI-compatible` (`llama-server`, `vLLM`, APIs cloud), `Ollama` y `Transformers` local opcional, todos con tool-calling nativo.
- **Seguridad en capas y memoria multi-turno:** reglas de escalamiento a docente, filtro anti prompt-injection (ES/EN), moderación opcional con **Llama Guard 3** (`llama-guard3:1b`) en entrada y salida, e historial en SQLite.
- **Rigor de ingeniería:** paquete modular `src/ximhai/`, trazas estructuradas por turno, tests unitarios offline (`unittest`/`pytest`), suite reproducible en `eval/`, CI en GitHub Actions y experimentos fallidos documentados en `experiments/`.

> [!IMPORTANT]
> **El libro de texto no está incluido en este repositorio.** Su contenido es © Secretaría de Educación Pública (SEP), 2023.
> Este repo contiene solo el código fuente, fixtures sintéticos y metadatos factuales. Ver [Cómo obtener el libro](#cómo-obtener-el-libro) y [Licencia y derechos de autor](#licencia-y-derechos-de-autor).

---

## Arquitectura

### 1. Ingesta Offline y Fine-Tuning del Embedder

```mermaid
flowchart LR
    A["321 páginas escaneadas<br/>resources/NNN.jpg"] -->|"Qwen3-VL-8B<br/>extract_text.py"| B["Markdown<br/>marcadores de página"]
    B -->|"Índice impreso + 22 fases<br/>build_index.py"| C["Chunks estructurados<br/>~80 palabras + páginas"]
    C -->|"ximhai-embedder-es<br/>split agrupado sin fuga"| D[("book.db<br/>sqlite-vec + FTS5")]
```

### 2. Runtime del Agente (`src/ximhai/`)

```mermaid
flowchart TD
    U["Mensaje del usuario<br/>CLI · FastAPI /chat · WhatsApp /webhook"] --> G1["Guardrails de entrada<br/>escalamiento · regex injection · Llama Guard 3"]
    G1 -->|"escalate / block"| EARLY["Respuesta inmediata<br/>(bloqueos no contaminan historial)"]
    G1 -->|"allow"| MEM[("ConversationStore<br/>ventana SQLite")]
    MEM --> LLM["LLMClient (tool-calling)<br/>OpenAI-compat · Ollama · Transformers"]
    LLM --> ROUTER{"Herramienta elegida"}

    ROUTER -->|"Estructura / Metadatos / Cita"| DET["Tools deterministas SQL<br/>listar_proyectos · buscar_metadato<br/>mostrar_texto_citado · listar_fases_proyecto"]
    ROUTER -->|"Pregunta de contenido"| RAG["responder_contenido<br/>título → RRF (sqlite-vec + BM25)<br/>ventana ±5 → proyecto completo"]

    DET --> DB[("book.db")]
    RAG --> DB
    DB --> G2["Guardrails de salida<br/>Llama Guard 3"]
    G2 --> OUT["Respuesta + traza JSON de observabilidad"]
```

Ver [docs/architecture.md](docs/architecture.md) para los ADRs con cada decisión técnica.

## Qué puede responder

| Tipo de pregunta | Herramienta que elige el LLM | Cómo se responde |
|---|---|---|
| *"¿Cuáles son los proyectos del libro?"* | `listar_proyectos` | SQL determinista (numerado para referencias como *"el 3"*) |
| *"¿En qué página está la lectura X?"* | `buscar_metadato` | Búsqueda literal; devuelve Proyecto y rango de páginas |
| *"Muestra la fase Reconocimiento del proyecto X"* | `mostrar_texto_citado` | Texto de la fase o ventana de cita tal cual |
| *"¿Qué fases tiene el proyecto X?"* | `listar_fases_proyecto` | Lista las fases del proyecto con un fragmento breve de cada una |
| *"¿De qué trata el proyecto sobre lenguas indígenas?"* | `responder_contenido` | Recuperación híbrida en capas + respuesta fundamentada (amplía contexto si hace falta) |

Ver ejemplos de conversación y trazas de `POST /chat` en [examples/sample_session.md](examples/sample_session.md).

## Experimentos clave (incluidos los que fallaron)

1. **Embeddings on-device con MediaPipe — descartado.** USE por defecto dio mayor similitud a pares no relacionados en español (0.911) que a similares (0.891); USE multilingüe falló al cargar (`FlexSentencepieceOp`). Se reemplazó por `paraphrase-multilingual-MiniLM-L12-v2` (0.46–0.62 vs −0.09–0.21 en los pares originales). Harness reproducible con pares sintéticos en español: [experiments/embedding_validation/](experiments/embedding_validation/).
2. **VLM de transcripción: Gemma-4-26B MoE → Qwen3-VL-8B.** Los pesos MoE agrupados hicieron que bitsandbytes 4-bit saltara la cuantización y agotara 24 GB de VRAM. Se pasó a `Qwen3-VL-8B-Instruct` denso en bf16 con `repetition_penalty=1.15` y escritura página por página.
3. **Ruteo de intención: regex y clasificadores pequeños → tool-calling nativo.** Similitud zero-shot obtuvo **10/15** (márgenes de 0.002–0.06); un clasificador dedicado con `BatchAllTripletLoss` obtuvo **10/16** por sobreajuste. Código en [experiments/intent_classifier/](experiments/intent_classifier/).
4. **Fine-tuning del embedder y corrección de data leakage.** Con el modelo base, consultas por título dejaban el proyecto correcto más lejos (L2 ≈ 0.87) que otros proyectos (≈ 0.81). **Corrección en v0.2:** el split aleatorio original 90/10 filtraba el mismo pasaje entre train y eval con distinta plantilla; ahora [training/build_finetune_dataset.py](training/build_finetune_dataset.py) usa `--split-mode group` por defecto (separa por `proyecto_id`, valida 0 pasajes compartidos) y resuelve los casos curados dinámicamente sin `chunk_ids` fijos.
5. **Crash de Gemma-4 en ROCm → `llama-server`.** Gemma-4 en `transformers` sobre ROCm lanzaba `HSA_STATUS_ERROR_EXCEPTION`. Servir el GGUF en `llama-server` (Vulkan) con `enable_thinking: false` funciona de forma estable y normaliza las llamadas a herramientas al formato OpenAI (`OpenAICompatibleClient`).

## Evaluación y Tests

La lógica core, los tests unitarios y las evaluaciones offline corren **sin GPU ni PyTorch**:

```bash
# Tests unitarios (17 tests: ingesta, retrieval, RRF, guardrails, agente, canales, split sin fuga)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Evaluación offline de guardrails (escalamiento + prompt injection)
PYTHONPATH=src python3 eval/run_eval.py --suite guardrails

# Evaluación de retrieval sobre book.db (bm25 offline; vector/hybrid requieren sqlite-vec + embedder)
PYTHONPATH=src python3 eval/run_eval.py --suite retrieval --mode bm25 --db book.db

# Evaluación end-to-end de tool routing contra un backend LLM activo
PYTHONPATH=src python3 eval/run_eval.py --suite routing --backend ollama --model llama3.1:8b
```

Últimos resultados medidos sobre `eval/golden_dataset.jsonl` (42 casos totales, RX 7900 XTX local):

#### Guardrails (42 casos: 36 `allow`, 3 `block`, 3 `escalate`)

| Modo | Accuracy | Latencia media | P95 | Notas |
|---|---:|---:|---:|---|
| Solo reglas deterministas | **42/42 (100.0%)** | 0.00 ms | 0.01 ms | Cero falsos positivos offline |
| `+ llama-guard3:1b` (Ollama) | **41/42 (97.6%)** | 360.50 ms | 114.65 ms | 1 falso positivo (`verb_05`: título del libro que contiene *"violencia"*); la media incluye carga inicial en frío |

#### Retrieval (16 consultas de proyecto: 8 por palabras clave + 8 paráfrasis semánticas)

| Modo | Hit@1 total | Hit@3 | MRR | `content_rag` (keywords) | `content_rag_paraphrase` | Latencia media | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 12/16 (75.0%) | 15/16 (93.8%) | 0.823 | **8/8 (100.0%)** | 4/8 (50.0%) | 0.25 ms | 0.51 ms |
| `vector` (`embedder-book-finetuned`) | 13/16 (81.2%) | 15/16 (93.8%) | 0.865 | 6/8 (75.0%) | **7/8 (87.5%)** | 54.80 ms | 118.45 ms |
| `hybrid` *(umbral anterior `0.93`)* | 12/16 (75.0%) | 14/16 (87.5%) | 0.792 | **8/8 (100.0%)** | 4/8 (50.0%) | 34.60 ms | 15.36 ms |
| **`hybrid` *(RRF, actual)*** | **14/16 (87.5%)** | 14/16 (87.5%) | **0.875** | **8/8 (100.0%)** | **6/8 (75.0%)** | **33.27 ms** | **13.54 ms** |

> [!TIP]
> **Mejora guiada por evals (antes → después):** el `hybrid` inicial usaba un umbral rígido (`MAX_ACCEPTABLE_DISTANCE = 0.93`) que descartaba aciertos vectoriales #1 en paráfrasis (`para_02`, `para_03`, `para_05`). Al reemplazarlo por **Reciprocal Rank Fusion (RRF)** (`k=60`, `vector_weight=1.1`, `lexical_weight=1.0`), Hit@1 total subió de **75.0% → 87.5%** (+12.5 pp), MRR de **0.792 → 0.875** (+0.083) y paráfrasis de **50.0% → 75.0%** (+25.0 pp), manteniendo **8/8 (100%)** en keywords y superando tanto a `bm25` como a `vector` puro.

#### Routing y abstención (`ollama / llama3.1:8b`, 36 casos con tool esperada)

| Métrica | Resultado | Notas |
|---|---:|---|
| Tool routing total | **32/36 (88.9%)** | 100% en `listar_proyectos` (4/4), `buscar_metadato` (4/4), `mostrar_texto_citado` (5/5), `listar_fases_proyecto` (4/4) |
| Routing en preguntas del libro | **32/33 (97.0%)** | Único fallo: `para_06` (*"¿Dónde se analiza...?"* → `buscar_metadato`) |
| Abstención fuera de dominio | **3/3 (100.0%)** | Las 3 preguntas ajenas al libro se abstuvieron directo sin llamar herramienta (`none`) |
| Latencia por turno | media **2127.1 ms** | P95 **3168.0 ms** |

## Inicio rápido

```bash
git clone https://github.com/lauro299/ximhai-rag.git && cd ximhai-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api]"        # agrega ".[local]" o ".[train]" si corres modelos HF localmente
cp .env.example .env           # configura LLM_BACKEND, LLM_BASE_URL / OLLAMA_URL, GUARD_ENABLED

# Descarga el índice ya construido (book.db) desde el Release de GitHub
./scripts/download_artifacts.sh

# Opción A: CLI interactivo (vía Ollama, sin requerir 24 GB de VRAM en proceso)
python -m ximhai.channels.cli --db book.db --backend ollama --model llama3.1:8b --multi-turn --verbose

# Opción B: Servicio FastAPI (POST /chat, GET /health, GET /debug, webhook de WhatsApp)
uvicorn ximhai.channels.api:get_app --factory --host 0.0.0.0 --port 8000
```

## Reproducir el pipeline completo

### Cómo obtener el libro
La SEP distribuye el libro gratuitamente en CONALITEG (<https://libros.conaliteg.sep.gob.mx/>, Secundaria → 1er grado → *Nuestro libro de proyectos*). Exporta un JPEG por página con el número de página **impreso**:

```bash
python scripts/pdf_to_pages.py libro.pdf --offset <N>
```

### Ejecución
```bash
python -m ximhai.ingestion.extract_text --input './resources/*.jpg' --output resultado.md --separator
python -m ximhai.ingestion.build_index --input resultado.md --output book.db
python training/build_finetune_dataset.py --db book.db --split-mode group
python training/finetune_embedder.py --output models/embedder-book-finetuned
python -m ximhai.ingestion.build_index --input resultado.md --output book.db --model models/embedder-book-finetuned
```

## Estructura del repositorio

```text
src/ximhai/
  config.py                configuración centralizada por variables de entorno
  ingestion/               OCR con VLM (extract_text.py) + parser de Índice e indexador (build_index.py)
  llm/                     OpenAICompatibleClient, OllamaClient, TransformersLocalClient
  retrieval/               text_utils.py, BookStore thread-safe, BookToolbox (5 tools)
  guardrails/              escalamiento, regex anti-injection, Llama Guard 3
  agent/                   ConversationStore (SQLite) + XimhaiAgent con trazas
  channels/                CLI, API FastAPI (/chat + webhook WhatsApp), utilidades de WhatsApp
training/                  dataset con split agrupado y fine-tuning contrastivo
experiments/               experimentos rechazados documentados (intención, validación de embeddings)
eval/                      golden_dataset.jsonl + runner reproducible de evaluaciones
tests/                     17 tests unitarios offline (unittest / pytest)
scripts/                   renderizador PDF y descarga de artefactos del Release
docs/architecture.md       Architecture Decision Records (ADRs)
examples/sample_session.md ejemplos de conversación multi-turno y trazas de API
```

## Licencia y derechos de autor

- **Código:** [MIT](LICENSE) © 2026 José Castañeda.
- **Modelo fine-tuneado:** Apache-2.0, heredada del modelo base ([ficha del modelo](https://huggingface.co/lau299/ximhai-embedder-es)).
- **Contenido del libro:** *Colección Ximhai. Nuestro libro de proyectos. Primer grado*, D.R. © Secretaría de Educación Pública, 2023. Escaneos, transcripciones, JSONLs de entrenamiento y bases de estado conversacional **no** están en este repositorio ni en su historia de git. El archivo `book.db` del Release contiene texto derivado solo para evaluación educativa sin fines de lucro y se retirará si el titular de los derechos lo solicita.
