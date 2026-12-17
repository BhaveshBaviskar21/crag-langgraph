# Corrective RAG (CRAG) Service with LangGraph

A FastAPI service that answers questions with **Corrective Retrieval-Augmented Generation**.
It retrieves chunks from a Chroma vector store and has an LLM grade each one for relevance.
If nothing relevant survives, it rewrites the question and searches the web with Tavily.
The answer is always generated for the user's original question.

```
            ┌──────────┐     ┌─────────────────┐  relevant docs   ┌──────────┐
question ──▶│ retrieve │────▶│ grade_documents │─────────────────▶│ generate │──▶ answer
            └──────────┘     └─────────────────┘                  └──────────┘
                                     │ none relevant                    ▲
                                     ▼                                  │
                             ┌───────────────┐     ┌────────────┐       │
                             │ rewrite_query │────▶│ web_search │───────┘
                             └───────────────┘     └────────────┘
```

**Stack:** LangGraph · LangChain · OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) · Chroma · Tavily · FastAPI

## Features

- **Relevance grading:** each retrieved chunk is graded in parallel, with structured `yes`/`no` output.
- **Web fallback:** when nothing relevant is found, the question is rewritten as a search query and sent to Tavily.
- **Streaming:** `/stream-rag` sends one Server-Sent Event as each graph node finishes.
- **Swappable services:** the retriever, web search and LLM evaluator sit behind abstract interfaces ([app/core/interfaces.py](app/core/interfaces.py)).
- **Offline mode:** run the full API with fake services and no API keys.
- **Chroma on disk or as a server:** local storage by default, or a Chroma server via Docker Compose.

## Project structure

```
app/
  api/main.py              FastAPI app and endpoints
  core/config.py           Settings loaded from env / .env
  core/interfaces.py       Abstract retriever / web search / evaluator
  services/vector_store.py Chroma retriever and .txt/.pdf ingestion
  services/web_search.py   Tavily client
  services/llm_evaluator.py Grader, query rewriter, answer generator (LangChain)
  workflow/engine.py       LangGraph graph definition
  workflow/state.py        Graph state schema
data/                      Documents to ingest (.txt, .pdf)
scripts/offline_server.py  Run the API with fake services (no keys)
scripts/smoke_test.py      End-to-end check against a running server
scripts/benchmark.py       Latency / token / cost benchmark on real services
tests/                     Pytest suite (uses in-memory fakes)
run.ps1                    Windows helper for setup / run / test
```

## Quick start

### Prerequisites

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys) and a [Tavily API key](https://app.tavily.com/). Offline mode and the tests need neither.
- Docker (optional)

### 1. Install

```bash
git clone https://github.com/BhaveshBaviskar21/crag-langgraph
cd crag-langgraph

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Configure

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Fill in `OPENAI_API_KEY` and `TAVILY_API_KEY` in `.env`. `.env` is listed in `.gitignore`, so it is never committed.

### 3. Run

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8080
```

Open http://localhost:8080/docs for interactive Swagger docs.

### 4. Ingest documents and ask a question

```bash
curl -X POST localhost:8080/ingest -H "Content-Type: application/json" -d '{"data_dir": "data"}'

curl -X POST localhost:8080/rag -H "Content-Type: application/json" \
     -d '{"question": "How does CRAG grade retrieved documents?"}'
```

> `/ingest` appends to the collection. Running it twice on the same files stores duplicate chunks.
> To start fresh, delete `chroma_data/`, or the Docker volume in Docker mode.

### Windows shortcut

[run.ps1](run.ps1) wraps all of the above:

```powershell
.\run.ps1 setup     # create .venv, install deps, create .env
.\run.ps1 test      # run pytest
.\run.ps1 offline   # serve on :8080 with fake services (no keys)
.\run.ps1 real      # serve on :8080 with OpenAI + Tavily + local Chroma
.\run.ps1 docker    # docker compose up --build
.\run.ps1 smoke     # smoke-test whatever is running on :8080
```

## Run with Docker

This runs the app and a Chroma server in separate containers:

```bash
docker compose --env-file .env up --build
```

The app is served on `:8080` and Chroma on `:8000`. `./data` is mounted into the app container.
Keep the `chromadb/chroma` image version in line with the `chromadb` client pinned in `requirements.txt`.

## API

| Method | Path          | Body                          | Description                                    |
|--------|---------------|-------------------------------|------------------------------------------------|
| GET    | `/health`     | –                             | Liveness probe                                 |
| POST   | `/ingest`     | `{"data_dir": "data"}`        | Load, chunk, embed and store `.txt`/`.pdf` files |
| POST   | `/rag`        | `{"question": "..."}`         | Run the pipeline and return the final answer   |
| POST   | `/stream-rag` | `{"question": "..."}`         | Same as `/rag`, streamed as SSE (one event per node, then `done`) |

Example `/rag` response:

```json
{
  "question": "Who won the 2022 FIFA World Cup final?",
  "generation": "Argentina won the 2022 FIFA World Cup final, defeating France 4-2 on penalties after a 3-3 draw.",
  "used_web_search": true,
  "trace": ["retrieve", "grade_documents", "rewrite_query", "web_search", "generate"],
  "sources": [{"source": "https://en.wikipedia.org/wiki/2022_FIFA_World_Cup", "title": "...", "origin": "web_search"}]
}
```

Stream example:

```bash
curl -N -X POST localhost:8080/stream-rag -H "Content-Type: application/json" \
     -d '{"question": "What is LangGraph astream?"}'
```

## Performance & cost

Measured with [scripts/benchmark.py](scripts/benchmark.py), which sends 10 real-world questions through the real
pipeline: `gpt-4o-mini`, `text-embedding-3-small`, Tavily "advanced" search and local Chroma.
Five questions are answered by the sample knowledge base in `data/`, and five need the web.
Run on 2026-12-17 from a home connection in a single process.

**Routing accuracy: 10/10.** Every knowledge-base question was answered without web search, and every
off-topic question fell back to the web. All 10 answers were factually correct.

| # | Question | Path | Latency (s) | Tokens in/out | Cost (USD) |
|---|----------|------|------------:|--------------:|-----------:|
| 1 | How does CRAG decide whether to use web search? | kb | 3.34 | 904/55 | $0.00017 |
| 2 | Why does CRAG rewrite the question before searching the web? | kb | 3.18 | 907/64 | $0.00017 |
| 3 | Which nodes make up the LangGraph CRAG workflow? | kb | 2.89 | 904/39 | $0.00016 |
| 4 | What does stream_mode='updates' do in LangGraph astream? | kb | 2.90 | 871/59 | $0.00017 |
| 5 | What is a reducer like operator.add used for in LangGraph state? | kb | 3.13 | 871/67 | $0.00017 |
| 6 | Who won the 2022 FIFA World Cup final and what was the score? | web | 7.32 | 1767/59 | $0.01630 |
| 7 | What is the boiling point of water at the top of Mount Everest? | web | 7.95 | 1668/55 | $0.01628 |
| 8 | What is the population of Tokyo? | web | 7.99 | 1654/71 | $0.01629 |
| 9 | Who wrote the novel One Hundred Years of Solitude? | web | 7.17 | 1280/36 | $0.01621 |
| 10 | What is the speed of light in a vacuum in km/s? | web | 13.93 | 1784/39 | $0.01629 |

### Summary

| Path | Runs | Mean latency (s) | p50 (s) | p95 (s) | Mean cost (USD) | Cost per 1,000 queries |
|------|-----:|-----------------:|--------:|--------:|----------------:|-----------------------:|
| Knowledge base | 5 | 3.09 | 3.13 | 3.34 | $0.00017 | $0.17 |
| Web fallback | 5 | 8.87 | 7.95 | 13.93 | $0.01628 | $16.28 |
| All | 10 | 5.98 | 3.34 | 13.93 | $0.00822 | $8.22 |

### Where the time goes

| Node | Mean time (s) | What it does |
|------|--------------:|--------------|
| retrieve | 0.62 | Embed the query and search Chroma |
| grade_documents | 1.22 | One LLM grading call per chunk, run in parallel |
| rewrite_query | 0.80 | LLM rewrites the question as a search query (web path only) |
| web_search | 3.84 | Tavily "advanced" search (web path only) |
| generate | 1.82 | LLM writes the final answer |

- **Ingestion:** the 2 sample files gave 2 chunks and 324 tokens, and took 2.75s for about $0.000006.
- **Concurrency:** 5 queries run in parallel finished in **4.37s** wall time, against 15.43s run one after another. That is about 3.5× faster, at 1.14 queries/s from one process.

### Takeaways

- **The web fallback costs about 100× more than a knowledge-base answer.** Almost all of that is the Tavily
  "advanced" search ($0.016 per call). Using `search_depth: "basic"` in [app/services/web_search.py](app/services/web_search.py)
  halves the search cost and usually cuts its latency.
- **Web search is the biggest share of latency** (about 3.8s), followed by answer generation (about 1.8s).
  With `/stream-rag`, users see progress while they wait.
- **LLM token cost is small:** about $0.0002 per query on `gpt-4o-mini`. The more of your traffic the knowledge base
  can answer, the cheaper the service is to run.
- **Results depend on the corpus:** with only 2 chunks, at most 2 chunks are graded per query. A larger knowledge
  base fills all `RETRIEVER_TOP_K=4` slots, which roughly doubles grading tokens but still costs well under $0.001 per query.

Prices assumed (USD): gpt-4o-mini $0.15 / $0.60 per 1M input/output tokens, text-embedding-3-small
$0.02 per 1M tokens, Tavily advanced search $0.016 per call (2 credits at $0.008). Check current pricing and
edit `PRICES` in the script to match your plan.

To reproduce (uses your API keys and costs about $0.10):

```bash
python scripts/benchmark.py            # writes benchmark_results.md / .json
```

## Configuration

All settings come from environment variables or `.env` (see [.env.example](.env.example)).

| Variable                 | Default                  | Description                                     |
|--------------------------|--------------------------|-------------------------------------------------|
| `OPENAI_API_KEY`         | –                        | Required for real mode                          |
| `OPENAI_CHAT_MODEL`      | `gpt-4o-mini`            | Model for grading, rewriting and generation     |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model                                 |
| `TAVILY_API_KEY`         | –                        | Required for the web-search fallback            |
| `CHROMA_HOST`            | *(empty)*                | Empty means local on-disk Chroma; set it to use a Chroma server |
| `CHROMA_PORT`            | `8000`                   | Chroma server port                              |
| `CHROMA_PERSIST_DIR`     | `./chroma_data`          | Local Chroma directory                          |
| `CHROMA_COLLECTION_NAME` | `crag_documents`         | Collection name                                 |
| `RETRIEVER_TOP_K`        | `4`                      | Chunks retrieved per query                      |
| `WEB_SEARCH_MAX_RESULTS` | `3`                      | Tavily results per search                       |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150`     | Text splitter settings                          |
| `GRADING_MAX_WORKERS`    | `4`                      | Parallel relevance-grading threads              |
| `LOG_LEVEL`              | `INFO`                   | Logging level                                   |

## Testing

```bash
pytest -v                                   # unit tests, no keys or network needed
python scripts/offline_server.py            # full API with fake services
python scripts/smoke_test.py                # end-to-end checks against :8080
```

The smoke test checks health and ingestion. It then asks one question the knowledge base can answer, which should skip web search, and one it can't, which should fall back to the web. Finally it checks SSE streaming and input validation. It works in both offline and real mode.

## License

Add a license of your choice (for example, MIT) before publishing.
