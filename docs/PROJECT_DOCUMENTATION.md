# College Admission Assistant — Project Documentation

**Summary**
- **Purpose:** A small RAG-style assistant that answers college admission questions for Tamil Nadu colleges using a vector index over parsed college information.
- **What I did:** Documented the project structure, data flow, architecture, tech stack, and known challenges; created this concise reference for contributors.

**Architecture**
- **Data preparation:** `step1_chunker.py` reads `cleaned_colleges.json` and produces `chunks.json` by splitting college records into semantic chunks (courses, admission, dates, inferred documents, eligibility).
- **Indexing:** `step2_indexer.py` embeds chunks with a SentenceTransformer model and stores them in a ChromaDB persistent collection (`chroma_db`).
- **Retrieval:** `step3_retriever.py` provides retrieval logic, intent detection, fuzzy college resolution, and ranking. It exposes a `Retriever` used by higher-level orchestration.
- **Orchestration / RAG tools:** `rag_tools.py` contains helper tools for resolving queries, retrieving chunks, synthesizing step-by-step flows, and assembling model context.
- **Agent + API:** `agent.py` (builds the model/agent) is wired into `app.py` which runs a FastAPI server exposing `/chat` and serving the `frontend/` static UI.

**Data Flow (high level)**
1. Raw dataset: `cleaned_colleges.json` (source of structured college data).
2. Chunking: `step1_chunker.py` → `chunks.json` (semantic smaller documents).
3. Indexing: `step2_indexer.py` reads `chunks.json` → builds/overwrites ChromaDB collection in `chroma_db/`.
4. Runtime: FastAPI app (`app.py`) initializes the agent/graph (`agent.build_agent()`), which uses `rag_tools` + `Retriever` to handle queries:
   - Detect intent (documents / admission / courses / eligibility / all)
   - Resolve college (fuzzy matching + ambiguity checks)
   - Query ChromaDB for top chunks
   - Synthesize flow / build model context and produce final answer
5. Frontend: `frontend/index.html` + `app.js` — a simple UI that calls `/chat`.

**Tech Stack**
- **Language:** Python 3.x
- **API:** FastAPI (server in `app.py`)
- **Vector DB:** ChromaDB (local persistent client in `chroma_db/`)
- **Embeddings:** `SentenceTransformerEmbeddingFunction` (model: `all-MiniLM-L6-v2`)
- **NLP helpers:** `rapidfuzz` for fuzzy matching and ranking
- **RAG orchestration:** Lightweight custom tools in `rag_tools.py` and `agent.py` using LangChain-style constructs
- **Frontend:** Plain HTML/JS (`frontend/`) that calls the FastAPI endpoints
- **Env/config:** `.env` supported via `python-dotenv`

**Key Files**
- `app.py` — FastAPI server, mounts frontend and exposes `/chat` and `/health`.
- `agent.py` — builds the agent/graph used to process queries.
- `rag_tools.py` — helper tools for intent resolution, retrieval orchestration, and answer formatting.
- `step1_chunker.py` — chunker for converting college records into retrievable chunks.
- `step2_indexer.py` — creates/updates ChromaDB collection from `chunks.json`.
- `step3_retriever.py` — retrieval logic and fuzzy college resolution.
- `chroma_db/` — local ChromaDB files (persistent index).
- `frontend/` — simple UI files (`index.html`, `app.js`, `styles.css`).

**How to run (local)**
1. Create and activate a virtual environment, then install requirements:

```
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

2. Prepare data and index:

```
python step1_chunker.py   # produces chunks.json
python step2_indexer.py   # builds/overwrites chroma_db/ collection
```

3. Run the API server (development):

```
uvicorn app:app --reload
```

4. Open the UI at `http://127.0.0.1:8000/frontend/` or use the `/chat` API.

**Problems & decisions faced**
- **Ambiguous college names:** Users often query with partial or noisy names (for example, multiple institutes under "Anna University"). Implemented fuzzy matching (`rapidfuzz`) plus token-overlap heuristics and an ambiguity guard that triggers a clarification question when confidence is low.
- **Sparse or missing sections:** Some colleges lack explicit "documents" or "eligibility" sections. Implemented a rule-based fallback that extracts relevant lines from `admission` chunks to infer documents/eligibility.
- **Chunking quality vs. context size:** Balancing chunk size (600 chars) and overlap (80 chars) to preserve context for retrieval while keeping embeddings effective.
- **Index consistency:** `step2_indexer.py` recreates the collection on each run to avoid drift; this is simple but means reindexing is required after data changes.

**Notes for contributors / next steps**
- Consider adding automated tests for retriever ranking and fuzzy matching heuristics.
- Add CI step to run `step1_chunker.py` and `step2_indexer.py` on updated data or provide a snapshot index artifact.
- Improve frontend UX for multi-step clarification flows and session history.

---
Generated: concise project documentation to help onboard contributors and maintainers.
