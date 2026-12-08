# Clinical Knowledge Assistant

A voice-enabled, citation-grounded Retrieval-Augmented Generation (RAG) assistant built over clinician-reviewed Indian Outpatient Department (OPD) clinical guidelines.

> [!IMPORTANT]
> **Clinical Safety Disclaimer:** This is a hackathon prototype intended for **clinician review only**. It is **not** an autonomous diagnostic or prescribing system. Every clinical statement is grounded in retrieved guideline chunks with explicit citations and validation warnings.

---

## Screenshots

 
<table>
  <tr>
    <td width="50%">
      <img src="https://github.com/Shivsing-Borade/clinical-assistant/blob/40c997f8a5ed95022b60f47c8dc50b4c52edfc11/Screenshot%202026-12-07%20233016.png" width="100%" alt="Clinical Guidance Card with Citations">
    </td>
    <td width="50%">
      <img src="https://github.com/Shivsing-Borade/clinical-assistant/blob/40c997f8a5ed95022b60f47c8dc50b4c52edfc11/Screenshot%202026-12-07%20233037.png" width="100%" alt="Chat and Voice Interface">
    </td>
  </tr>
</table>
 

---

## Key Features

- **Structured Document Ingestion:** Parses clinical PDFs with **Docling + RapidOCR**, normalizes text, and performs structure-aware, table-aware parent/child chunking while preserving provenance (`source_id`, filename, page, heading path).
- **Hybrid Retrieval + RRF:** Combines **Gemini Embedding 2** (`768` dimensions) dense vector search in **Qdrant** with **BM25** lexical search, fused via Reciprocal Rank Fusion (RRF) for accurate medical terminology and acronym matching.
- **Grounded Generation & Citation Validation:** Uses structured Pydantic outputs (`ClinicalAnswer`) with deterministic citation verification against retrieved chunk IDs, surfacing `clinician_review_required` flags and cautions when evidence is missing or unverified.
- **Real-Time Voice & Text Interface:** Bidirectional WebSocket streaming (`/ws/voice`) powered by **Gemini Live** (`16kHz` PCM audio in, `24kHz` PCM audio out) with live speech transcription, tool-calling (`get_clinical_guidelines`), and selective voice playback.
- **Conversational Web UI:** React + TypeScript + Vite single-stream chat interface with collapsible thread history (`localStorage`), expandable citation cards, response latency/token usage metadata, and mutual exclusion between active voice and text turns.

---

## System Architecture

```mermaid
flowchart TD
    UI["React + TypeScript + Vite UI\n(Chat + Web Audio PCM 16kHz/24kHz)"]
    WS["FastAPI Server\n(/ws/voice & /health)"]
    LIVE["Gemini Live Session\n(google-genai SDK)"]
    BRIDGE["VoiceBridge\n(get_clinical_guidelines tool)"]
    ORCH["ClinicalAssistantOrchestrator"]
    ROUTER["IntentRouter\n(Route + Follow-up Rewrite)"]
    RAG["ClinicalRAGPipeline"]
    RET["HybridRetriever\n(Qdrant Dense + BM25 + RRF)"]
    GEN["GeminiGenerator\n(Structured JSON + Citation Check)"]
    QDRANT[("Qdrant Vector DB\n(gemini-embedding-2, 768d)")]

    UI <-->|"WebSocket JSON\n(audio, text, transcriptions, clinical_answer)"| WS
    WS <-->|"Bidirectional Streaming\n(Audio + Function Calling)"| LIVE
    LIVE -->|"BLOCKING Tool Call"| BRIDGE
    BRIDGE --> ORCH
    ORCH --> ROUTER
    ROUTER -->|"clinical_rag"| RAG
    RAG --> RET
    RET <--> QDRANT
    RAG --> GEN
    GEN -->|"Validated ClinicalAnswer"| BRIDGE
    BRIDGE -->|"Tool Response + UI Card"| WS
```

### Data & Query Flow

1. **Ingestion Pipeline (Offline):** Raw PDFs in `data/raw/` $\rightarrow$ Docling/RapidOCR extraction (`data/interim/`) $\rightarrow$ normalization & structure-aware parent/child chunking (`data/processed/`) $\rightarrow$ `gemini-embedding-2` (768-dim) embeddings $\rightarrow$ indexed into self-hosted **Qdrant**.
2. **Query Orchestration:** Incoming queries (via voice transcription or text) are routed by `IntentRouter` (classifying intent and rewriting follow-up questions into standalone queries using bounded conversation history).
3. **Hybrid Retrieval & Context Bounding:** `HybridRetriever` queries Qdrant (dense) and BM25 (lexical), fuses results with RRF, and `bound_evidence` selects chunks within the configured token budget (`GENERATION_EVIDENCE_MAX_TOKENS`).
4. **Grounded Generation & Verification:** `GeminiGenerator` produces a schema-constrained `ClinicalAnswer`. The pipeline deterministically verifies that all `cited_chunk_ids` exist in the retrieved set; any mismatch sets `clinician_review_required = True` and attaches a validation warning.
5. **Voice Bridge:** During live voice sessions, Gemini Live invokes `get_clinical_guidelines` (`behavior: "BLOCKING"`), streams the structured `clinical_answer` card to the browser UI, and speaks a concise synthesis back to the clinician.

---

## Clinical Guideline Corpus

Tracked in [`manifests/sources.yaml`](manifests/sources.yaml):

| Source ID | Filename | Pages |
| :--- | :--- | :---: |
| `antimicrobial_guidelines` | `antimicrobial_guidelines.pdf` | 59 |
| `dengue_2023` | `dengue_2023.pdf` | 88 |
| `gastroenterological` | `GASTROENTEROLOGICAL.pdf` | 70 |
| `hypertension` | `Hypertension.pdf` | 144 |

---

## Tech Stack

- **Frontend:** React 18, TypeScript, Vite, Plain CSS
- **Backend:** FastAPI, Uvicorn, WebSockets, Pydantic v2
- **Voice & LLM:** `google-genai` SDK (Gemini Live for real-time voice, Gemini Flash for RAG generation/routing)
- **Embeddings & Vector Store:** `gemini-embedding-2` (768 dims), Qdrant (self-hosted Docker)
- **Retrieval:** Dense + BM25 + Reciprocal Rank Fusion (RRF)
- **Document Parsing:** Docling + RapidOCR
- **Testing:** `pytest`

---

## Repository Structure

```text
clinical-assistant/
├── app/
│   ├── config.py                  # Pydantic settings & environment configuration
│   ├── main.py                    # FastAPI app, /health & /ws/voice WebSocket endpoint
│   ├── embeddings/                # Embedding base interface & Gemini Embedding 2 provider
│   ├── evaluation/                # Deterministic retrieval evaluation metrics
│   ├── ingestion/                 # Normalization & structure-aware parent/child chunking
│   ├── llm/                       # IntentRouter & GeminiGenerator
│   ├── rag/                       # ClinicalRAGPipeline, orchestrator & context manager
│   ├── retrieval/                 # Dense, BM25, Hybrid (RRF), Qdrant vector store & indexing
│   ├── schemas/                   # Pydantic schemas (documents, chunks, generation)
│   ├── storage/                   # SQLite conversation store
│   ├── ui/                        # Legacy chat app
│   └── voice/                     # VoiceBridge & audio transcription helpers
├── data/
│   ├── raw/                       # Source clinical guideline PDFs
│   ├── interim/                   # Parsed JSON/Markdown & extraction reports
│   ├── processed/                 # Normalized markdown, parent/child chunks & chunking report
│   └── evaluation/                # Gold retrieval evaluation dataset
├── docs/                          # Reference documentation
├── evals/                         # Sample questions & retrieval evaluation outputs
├── frontend/                      # React + TypeScript + Vite web application
├── manifests/                     # Source manifest (sources.yaml)
├── scripts/                       # PDF conversion, Qdrant indexing, CLI & evaluation scripts
├── tests/unit/                    # Unit test suite
├── pytest.ini                     # Pytest configuration
└── requirements.txt               # Python dependencies
```

---

## Getting Started

### 1. Prerequisites

- Python 3.10+
- Node.js 18+ and `npm`
- Docker (for self-hosted Qdrant)
- A Google Gemini API key (`GEMINI_API_KEY`)

### 2. Environment Variables

Create a `.env` file in the project root with the required configuration (defaults are defined in `app/config.py`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
GEMINI_LIVE_MODEL=gemini-3.8-live

EMBEDDING_PROVIDER=google
EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_OUTPUT_DIMENSION=768

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=clinical_guidelines

RETRIEVAL_TOP_K=5
RERANKER_ENABLED=false
```

### 3. Start Qdrant (Vector Database)

```powershell
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

### 4. Backend Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Start the FastAPI server (http://localhost:8000)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Frontend Setup & Run

```powershell
cd frontend
npm install
npm run dev
```

The web UI will be available at `http://localhost:5173`.

### 6. Data Ingestion & CLI Utilities

Useful scripts in `scripts/`:

```powershell
# Convert raw PDFs to interim structured formats
python scripts/convert_pdfs.py

# Create Qdrant collection and index chunks
python scripts/create_index.py
python scripts/index_chunks.py

# Query the clinical RAG pipeline from the CLI
python scripts/ask_clinical.py

# Run retrieval evaluation
python scripts/evaluate_retrieval.py
```

---

## Running Tests

```powershell
pytest
```
