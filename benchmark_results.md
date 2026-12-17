Model: `gpt-4o-mini` · Questions: 10 · Retriever top-k: 4 · Date: 2026-12-17

**Ingestion:** 2 chunks, 324 tokens, 2.75s, $0.000006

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

| Path | Runs | Mean latency (s) | p50 (s) | p95 (s) | Mean cost (USD) | Cost per 1,000 queries |
|------|-----:|-----------------:|--------:|--------:|----------------:|-----------------------:|
| kb | 5 | 3.09 | 3.13 | 3.34 | $0.00017 | $0.17 |
| web | 5 | 8.87 | 7.95 | 13.93 | $0.01628 | $16.28 |
| all | 10 | 5.98 | 3.34 | 13.93 | $0.00822 | $8.22 |

| Node | Mean time (s) | Runs |
|------|--------------:|-----:|
| retrieve | 0.62 | 10 |
| grade_documents | 1.22 | 10 |
| rewrite_query | 0.80 | 5 |
| web_search | 3.84 | 5 |
| generate | 1.82 | 10 |

**Concurrency:** 5 queries in parallel finished in 4.37s wall time (1.14 queries/s) vs 15.43s if run one after another.

Prices assumed: {"chat_input_per_1m": 0.15, "chat_output_per_1m": 0.6, "embedding_per_1m": 0.02, "tavily_per_search": 0.016}