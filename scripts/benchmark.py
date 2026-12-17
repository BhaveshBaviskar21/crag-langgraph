"""
Benchmark the real CRAG pipeline: latency, token usage and estimated cost.

    python scripts/benchmark.py                # uses keys from .env, costs a few cents at most
    python scripts/benchmark.py --concurrency 5

Runs a fixed set of real-world questions through the real workflow (OpenAI +
Tavily + Chroma) against a fresh, temporary Chroma collection built from ./data,
and writes benchmark_results.md and benchmark_results.json.

Prices are assumptions (USD); edit PRICES below if your rates differ.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tiktoken  # noqa: E402
from langchain_core.callbacks import UsageMetadataCallbackHandler  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.services.llm_evaluator import LangChainDocumentEvaluator  # noqa: E402
from app.services.vector_store import ChromaVectorRetriever, load_documents  # noqa: E402
from app.services.web_search import TavilyWebSearch  # noqa: E402
from app.workflow.engine import CRAGWorkflow  # noqa: E402

PRICES = {
    "chat_input_per_1m": 0.15,        # gpt-4o-mini input
    "chat_output_per_1m": 0.60,       # gpt-4o-mini output
    "embedding_per_1m": 0.02,         # text-embedding-3-small
    "tavily_per_search": 0.016,       # "advanced" search = 2 credits x $0.008
}

QUESTIONS = [
    # (category, question) - "kb" should be answered from ./data, "web" should fall back
    ("kb", "How does CRAG decide whether to use web search?"),
    ("kb", "Why does CRAG rewrite the question before searching the web?"),
    ("kb", "Which nodes make up the LangGraph CRAG workflow?"),
    ("kb", "What does stream_mode='updates' do in LangGraph astream?"),
    ("kb", "What is a reducer like operator.add used for in LangGraph state?"),
    ("web", "Who won the 2022 FIFA World Cup final and what was the score?"),
    ("web", "What is the boiling point of water at the top of Mount Everest?"),
    ("web", "What is the population of Tokyo?"),
    ("web", "Who wrote the novel One Hundred Years of Solitude?"),
    ("web", "What is the speed of light in a vacuum in km/s?"),
]


def _cost(usage: Dict[str, Any], embed_tokens: int, searches: int) -> float:
    inp = sum(u.get("input_tokens", 0) for u in usage.values())
    out = sum(u.get("output_tokens", 0) for u in usage.values())
    return (
        inp * PRICES["chat_input_per_1m"] / 1e6
        + out * PRICES["chat_output_per_1m"] / 1e6
        + embed_tokens * PRICES["embedding_per_1m"] / 1e6
        + searches * PRICES["tavily_per_search"]
    )


class Bench:
    def __init__(self, persist_dir: str) -> None:
        settings = get_settings().model_copy(
            update={
                "chroma_host": None,
                "chroma_persist_dir": persist_dir,
                "chroma_collection_name": "benchmark",
            }
        )
        self.settings = settings
        self.enc = tiktoken.get_encoding("cl100k_base")
        self.retriever = ChromaVectorRetriever(settings)
        self.evaluator = LangChainDocumentEvaluator(settings.openai_api_key, settings.openai_chat_model)
        self.workflow = CRAGWorkflow(
            retriever=self.retriever,
            web_search=TavilyWebSearch(settings.tavily_api_key),
            evaluator=self.evaluator,
            settings=settings,
        )

    def ingest(self) -> Dict[str, Any]:
        docs = load_documents(str(ROOT / "data"))
        tokens = sum(len(self.enc.encode(d.page_content)) for d in docs)
        t0 = time.perf_counter()
        chunks = self.retriever.ingest_documents(str(ROOT / "data"))
        secs = time.perf_counter() - t0
        return {"chunks": chunks, "embed_tokens": tokens, "seconds": secs,
                "cost": tokens * PRICES["embedding_per_1m"] / 1e6}

    def _attach(self, handler: UsageMetadataCallbackHandler) -> None:
        """Route every chain call through a token-counting callback (works across threads)."""
        ev = self.evaluator
        for name in ("_grader", "_rewriter", "_generator"):
            base = getattr(ev, f"{name}_base", None) or getattr(ev, name)
            setattr(ev, f"{name}_base", base)
            setattr(ev, name, base.with_config(callbacks=[handler]))

    async def run_one(self, category: str, question: str) -> Dict[str, Any]:
        handler = UsageMetadataCallbackHandler()
        self._attach(handler)
        node_secs: Dict[str, float] = {}
        state: Dict[str, Any] = {}
        t0 = last = time.perf_counter()
        async for node, update in self.workflow.astream(question):
            now = time.perf_counter()
            node_secs[node] = now - last
            last = now
            state.update(update)
        total = time.perf_counter() - t0

        trace = list(node_secs)
        searches = 1 if "web_search" in trace else 0
        embed_tokens = len(self.enc.encode(question))  # query embedding for retrieval
        usage = dict(handler.usage_metadata)
        return {
            "category": category,
            "question": question,
            "path": "web" if searches else "kb",
            "trace": trace,
            "total_s": total,
            "node_s": node_secs,
            "input_tokens": sum(u.get("input_tokens", 0) for u in usage.values()),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage.values()),
            "kept_docs": len(state.get("documents", [])),
            "cost": _cost(usage, embed_tokens, searches),
            "answer": state.get("generation", ""),
        }


def _pct(values: List[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def _report(ingest: Dict[str, Any], rows: List[Dict[str, Any]], conc: Dict[str, Any], model: str) -> str:
    lines = [
        f"Model: `{model}` · Questions: {len(rows)} · Retriever top-k: 4 · Date: {time.strftime('%Y-%m-%d')}",
        "",
        f"**Ingestion:** {ingest['chunks']} chunks, {ingest['embed_tokens']} tokens, "
        f"{ingest['seconds']:.2f}s, ${ingest['cost']:.6f}",
        "",
        "| # | Question | Path | Latency (s) | Tokens in/out | Cost (USD) |",
        "|---|----------|------|------------:|--------------:|-----------:|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['question']} | {r['path']} | {r['total_s']:.2f} | "
            f"{r['input_tokens']}/{r['output_tokens']} | ${r['cost']:.5f} |"
        )

    lines += ["", "| Path | Runs | Mean latency (s) | p50 (s) | p95 (s) | Mean cost (USD) | Cost per 1,000 queries |",
              "|------|-----:|-----------------:|--------:|--------:|----------------:|-----------------------:|"]
    for path in ("kb", "web", "all"):
        sub = [r for r in rows if path == "all" or r["path"] == path]
        if not sub:
            continue
        lat = [r["total_s"] for r in sub]
        cost = statistics.mean(r["cost"] for r in sub)
        lines.append(
            f"| {path} | {len(sub)} | {statistics.mean(lat):.2f} | {_pct(lat, 50):.2f} | "
            f"{_pct(lat, 95):.2f} | ${cost:.5f} | ${cost * 1000:.2f} |"
        )

    nodes = ["retrieve", "grade_documents", "rewrite_query", "web_search", "generate"]
    lines += ["", "| Node | Mean time (s) | Runs |", "|------|--------------:|-----:|"]
    for n in nodes:
        vals = [r["node_s"][n] for r in rows if n in r["node_s"]]
        if vals:
            lines.append(f"| {n} | {statistics.mean(vals):.2f} | {len(vals)} |")

    if conc:
        lines += ["", f"**Concurrency:** {conc['n']} queries in parallel finished in "
                      f"{conc['wall_s']:.2f}s wall time ({conc['qps']:.2f} queries/s) vs "
                      f"{conc['sequential_s']:.2f}s if run one after another."]

    lines += ["", f"Prices assumed: {json.dumps(PRICES)}"]
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        bench = Bench(tmp)
        print("Ingesting ./data ...")
        ingest = bench.ingest()

        rows = []
        for cat, q in QUESTIONS:
            r = await bench.run_one(cat, q)
            ok = "ok " if r["path"] == cat else "MISROUTED"
            print(f"[{ok}] {r['total_s']:5.2f}s ${r['cost']:.5f} {r['path']:3} | {q}")
            rows.append(r)

        conc: Dict[str, Any] = {}
        if args.concurrency > 1:
            subset = QUESTIONS[: args.concurrency]
            t0 = time.perf_counter()
            await asyncio.gather(*(bench.workflow.arun(q) for _, q in subset))
            wall = time.perf_counter() - t0
            seq = sum(r["total_s"] for r in rows[: args.concurrency])
            conc = {"n": len(subset), "wall_s": wall, "qps": len(subset) / wall, "sequential_s": seq}

        report = _report(ingest, rows, conc, bench.settings.openai_chat_model)
        (ROOT / "benchmark_results.md").write_text(report, encoding="utf-8")
        (ROOT / "benchmark_results.json").write_text(
            json.dumps({"ingest": ingest, "rows": rows, "concurrency": conc, "prices": PRICES},
                       indent=2, default=str),
            encoding="utf-8",
        )
        print("\n" + report)
        print("\nRouting accuracy:", sum(r["path"] == r["category"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    asyncio.run(main())
