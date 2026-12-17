"""
Smoke-test a running CRAG service (offline or real).

    python scripts/smoke_test.py [base_url]     # default http://localhost:8080

Checks /health, ingests ./data, asks one in-knowledge-base question (should NOT
use web search) and one off-topic question (should fall back to web search),
then streams a query over SSE.
"""
from __future__ import annotations

import json
import sys

import httpx

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8080"
TIMEOUT = httpx.Timeout(120.0)


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def ask(client: httpx.Client, question: str) -> dict:
    r = client.post(f"{BASE}/rag", json={"question": question})
    r.raise_for_status()
    body = r.json()
    print(f"Q: {question}")
    print(f"  trace           : {' -> '.join(body['trace'])}")
    print(f"  used_web_search : {body['used_web_search']}")
    print(f"  sources         : {[s.get('source') for s in body['sources']]}")
    print(f"  answer          : {body['generation']}")
    return body


def main() -> int:
    failures = 0
    with httpx.Client(timeout=TIMEOUT) as client:
        section("GET /health")
        r = client.get(f"{BASE}/health")
        print(r.status_code, r.json())
        failures += r.status_code != 200

        section("POST /ingest")
        r = client.post(f"{BASE}/ingest", json={"data_dir": "data"})
        print(r.status_code, r.json())
        failures += r.status_code != 200

        section("POST /rag  (in knowledge base)")
        body = ask(client, "How does CRAG grade retrieved documents for relevance?")
        if body["used_web_search"]:
            print("  WARNING: expected the knowledge base to answer this one")

        section("POST /rag  (off-topic -> web fallback)")
        body = ask(client, "Who won the 2022 FIFA World Cup final?")
        if not body["used_web_search"]:
            print("  WARNING: expected a web-search fallback")

        section("POST /stream-rag  (SSE)")
        with client.stream(
            "POST", f"{BASE}/stream-rag", json={"question": "What is LangGraph astream?"}
        ) as resp:
            event = None
            for line in resp.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    extra = data.get("generation") or data.get("question") or ""
                    print(f"  [{event}] {str(extra)[:100]}")
                    failures += event == "error"

        section("POST /rag  (validation: empty question)")
        r = client.post(f"{BASE}/rag", json={"question": ""})
        print(r.status_code, "(expected 422)")
        failures += r.status_code != 422

    print("\nSMOKE TEST", "PASSED" if failures == 0 else f"FAILED ({failures} problem(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
