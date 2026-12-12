# AI Hybrid Semantic Cache & RAG Pipeline

[![Java CI](https://github.com/yevvi007/rag-semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/yevvi007/rag-semantic-cache/actions/workflows/ci.yml)

A modular Java 21 + Python reference architecture demonstrating a **multi-tier semantic caching layer** paired with a **Hybrid Retrieval-Augmented Generation (RAG)** fallback pipeline. 

Designed as an architectural exploration and evaluation harness, this project addresses common failure modes in naive vector-only semantic caches—such as false hits on directional parameter swaps (e.g., mapping port `80 -> 8080` vs. `8080 -> 80`) and cache poisoning from unanswerable queries.

---

## Architecture Overview

Incoming queries pass through three progressively deeper cache validation lanes before falling back to PostgreSQL hybrid search and primary LLM synthesis. When a semantic hit occurs in Lane B or Lane C, the new query phrasing is asynchronously promoted to Lane A for instant future lookups.

```text
Incoming User Query
        │
        ▼
[ Prompt Preprocessor ] ──► Extract technical tags & normalize phrasing
        │
        ▼
┌───────────────────────────────┐
│ Lane A: Exact Hash Lookup     │──(Hit)─────────────────────────────┐
│ (Redis SHA-256 Key)           │                                    │
└───────────────┬───────────────┘                                    │
                │ (Miss)                                             │
                ▼                                                    │
[ Local Embedding + Cross-Encoder ] (FastAPI / SentenceTransformers) |
                │                                                    │
                ▼                                                    │
┌───────────────────────────────┐                                    │
│ Lane B: Vector + Reranker     │──(Hit)──► [Async Promote] ─────────┤
│ (Exact Tags & Score >= 0.90)  │                                    │
└───────────────┬───────────────┘                                    │
                │ (Miss)                                             │
                ▼                                                    │
┌───────────────────────────────┐                                    │
│ Lane C: Jaccard + Micro-Judge │──(Hit)──► [Async Promote] ─────────┤
│ (Overlap >= 0.75 + LLM Check) │                                    │
└───────────────┬───────────────┘                                    │
                │ (Miss)                                             │
                ▼                                                    │
┌───────────────────────────────┐                                    │
│ RAG Fallback: Hybrid Search   │                                    │
│ (pgvector Cosine + FTS RRF)   │                                    │
└───────────────┬───────────────┘                                    │
                │                                                    │
                ▼                                                    │
[ Primary LLM Synthesis ] ──► JSON Output + Dynamic TTL              │
                │                                                    │
                ├──(isAnswerable = true)──► [Store in Redis] ────────┤
                │                                                    │
                └──(isAnswerable = false)────────────────────────────┤
                                                                     ▼
                                                          Return Final Answer
```

### Key Engineering Highlights
* **3-Lane Cache Validation:**
  * **Lane A (Deterministic):** Strips conversational filler, normalizes punctuation/whitespace while shielding technical identifiers (paths, flags, versions, quoted phrases), and checks for an exact SHA-256 key match in Redis.
  * **Lane B (Vector + Cross-Encoder):** Filters Redis HNSW candidates by extracted technical tags (enforcing tag order by default to catch directional swaps that cross-encoders miss) and scores pairs via a local cross-encoder.
  * **Lane C (Jaccard Cushion + Micro-Judge):** Uses a Jaccard tag-similarity cushion to catch valid paraphrases with minor tag differences, verified by a fast, deterministic (`temperature=0.0`) Micro-Judge LLM.
* **Hybrid PostgreSQL Retrieval (RRF):** Combines dense semantic search (`pgvector` HNSW cosine distance) with lexical full-text search (`tsvector` + `ts_rank`) using Reciprocal Rank Fusion (`k=60`) to handle both conceptual questions and exact error codes.
* **Cache Poisoning & TTL Guardrails:** Enforces a structured JSON contract on the primary LLM (`isAnswerable`, `isAuthoritative`, `suggestedTtlSeconds`) so out-of-scope queries are never cached and non-authoritative answers receive a short fallback TTL.
* **Data-Driven Evaluation Suites:** Includes parameterized JUnit 5 integration suites that compute **Precision, Recall, F1 Score, and Retrieval Recall@K** across golden datasets.

---

## Tech Stack
* **Core Pipeline:** Java 21, Maven, LangChain4j, Jedis, HikariCP, SLF4J
* **Local AI Inference Service:** Python 3.11, FastAPI, PyTorch (CPU), `sentence-transformers` (OpenAI-compatible `/v1/embeddings` and `/v1/rerank` endpoints)
* **Data & Vector Stores:** Redis Stack (RediSearch HNSW + Tag indexing), PostgreSQL 16 + `pgvector` + GIN FTS
* **LLM Providers:** Groq, OpenAI, or local Ollama (auto-provisioned via `startup.sh`)

---

## Prerequisites
* **Java 21+** and **Maven 3.9+**
* **Docker** and **Docker Compose**
* *(Optional)* **Python 3.10+** with `datasets` and `sentence-transformers` if using the Hugging Face corpus fetcher scripts.

> **Note on LLM Providers:** The primary setup and evaluation suites have been tested against cloud OpenAI-compatible endpoints (Groq) paired with the local `ai-service` embedding/reranker container. Local Ollama (`docker/compose.ollama.yaml`) has been verified for embeddings, though running a local Ollama Micro-Judge alongside `ai-service` requires additional host RAM and has not been tested end-to-end.

---

## Quickstart

### 1. Configure Environment Variables
Copy the template and add your LLM API key (or configure local Ollama):
```bash
cp .env.example .env
```

### 2. Start Infrastructure Services
Run the startup script to launch PostgreSQL (`pgvector`), Redis Stack, the local Python embedding/reranker container, and (if configured) Ollama:
```bash
./startup.sh
```

### 3. Ingest Sample Documents
Ingest JSON documents (formatted as `{"title": "...", "text": "..."}`) into PostgreSQL:
```bash
# Optional: Fetch sample space/astronomy articles from Hugging Face
python3 scripts/fetch_hf_docs_vector.py --limit 20 --out-dir data/sample-docs

# Chunk, embed, and store documents into PostgreSQL
./run-app.sh --ingest data/sample-docs
```

### 4. Run the Interactive Query CLI
```bash
./run-app.sh
```

---

## Running Tests & Evaluation Benchmarks

### Unit Tests (No Docker Required)
Runs fast, mocked unit tests covering tag extraction, prompt normalization, cache validation rules, and orchestration logic:
```bash
mvn test
```

### Integration & Evaluation Suites (Requires Running Containers)
Runs end-to-end tests against live Redis, PostgreSQL, and the local AI container, printing **Precision / Recall / F1** and **Retrieval Recall@K** scorecards:
```bash
mvn test -Dgroups=integration -Dexcluded.groups=none
```

To run only the semantic cache benchmark:
```bash
mvn test -Dgroups=integration -Dexcluded.groups=none -Dtest=SemanticCacheEvaluationTest
```

---

## Project Structure
```text
├── database/
│   ├── postgres-schema.sql       # pgvector HNSW + GIN tsvector DDL
│   └── redis-schema.redis        # RediSearch HNSW + TAG index definition
├── docker/
│   ├── ai-service/               # Local FastAPI embedding & cross-encoder service
│   ├── compose.yaml              # Core infrastructure stack
│   └── compose.ollama.yaml       # Optional local Ollama container
├── scripts/                      # Hugging Face dataset streaming & filtering utilities
├── src/main/java/com/enterprise/ragcache/
│   ├── AppOrchestrator.java      # Multi-lane cache & RAG fallback coordinator
│   ├── CacheValidator.java       # Lane B/C scoring, Jaccard check & Micro-Judge
│   ├── TagExtractor.java         # Deterministic technical token & enclosure parser
│   ├── SemanticPromptNormalizer.java
│   ├── PostgresDocStore.java     # Hybrid vector + FTS Reciprocal Rank Fusion
│   ├── RedisCacheStore.java      # RediSearch KNN + async phrasing promotion
│   └── PromptFabricator.java     # Grounded RAG prompt & JSON TTL contract
└── src/test/                     # Unit tests & data-driven evaluation benchmarks
```

---

## License
Distributed under the MIT License. See `LICENSE` for more information.

