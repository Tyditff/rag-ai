# Semantic retrieval audit

## Problem Analysis

The serving trace for the Vietnamese document put the intended article first in vector, BM25, and RRF for all three queries. The defect was amplified after ranking. Sibling expansion could insert a clause for a different audience and fill the final context with clauses from the closely related securities-market article. The previous Llama listwise reranker saw up to eight excerpts with 360 characters per excerpt. The opening of a parent clause can establish applicability even when the matched point contains only a behavior or threshold.

The audit used the complete previously ingested source and the original 4,559 EmbeddingGemma vectors. [Source snapshot page](https://luatvietnam.vn/hinh-su/bo-luat-hinh-su-2026-so-36-2026-qh16-459101-d1.html)

### Local models

| Role | Model | Local metadata and probe |
|---|---|---|
| Embedding baseline | `embeddinggemma:latest` | 768 dimensions, 2,048 input tokens. Vietnamese test input returned 768 dimensions. An oversize request with `truncate=False` returned HTTP 400. |
| Alternative embedding | `bge-m3:latest` | 1,024 dimensions, 8,192 input tokens, F16 in the installed Ollama build. |
| Cross-encoder | BGE-Reranker-v2-M3 INT8 | CPU ONNX, 512 token pairs in this implementation, up to 12 candidates by default. Debug reports raw logits. |
| Generator and query analysis | `llama3.1:latest` | Used for every generated answer and for scope analysis. |

EmbeddingGemma was trained on more than 100 languages. BGE-M3 and the BGE reranker are multilingual. The Vietnamese results below measure this retrieval task. [EmbeddingGemma](https://ollama.com/library/embeddinggemma) · [BGE-M3](https://ollama.com/library/bge-m3) · [BAAI reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [Quantized ONNX artifact](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/main/onnx)

## Code Changes

- Candidate retrieval records separate Top-K rankings for cosine similarity, BM25, and RRF. The serving context has its own limit. Topic evidence comes from query phrases and candidate text or headings. Conflicting audience classifications require a phrase found in source text. Scope may remain unknown.
- Parent expansion starts from the selected clause or section. A budget-limited fallback keeps the child text when necessary. Exact metadata remains a separate serving path.
- Query analysis records entities, audiences, actions, conditions, and numbers. Multi-part queries can contribute up to two model-generated subqueries. Supplementary retrieval can add up to two alternative queries, with explicit audience phrases and numbers preserved, before the bounded second answer attempt.
- The optional cross-encoder accepts the clause or section's scope lead as well as the matched excerpt. The Streamlit debug panel shows each stage, candidate metadata and score, rejected evidence, and final context.

## Verification Steps

The hard-negative benchmark uses 14 labeled Vietnamese, English, and cross-language questions over 80 synthetic documents. The 16 main documents differ by entity, audience, action, condition, or numerical threshold. Two questions require evidence from two documents. The remaining 64 documents give the candidate windows room to differ. Each row measures binary-relevance Recall, reciprocal rank, and discounted cumulative gain by unique document. Answer Correctness requires all reference facts and rejects distractor facts on the same six questions. This deterministic rubric scores the generated text, including refusals.

The benchmark records candidate and final metrics separately. At the final stage, Recall@10 evaluates the evidence actually selected, up to the configured context limit. Retrieval latency includes semantic analysis and optional inference. Answer latency includes retrieval and verification. Python RSS includes ONNX weights when the process has loaded them. System available-memory deltas are also recorded and can vary with Ollama, Windows caching, and unrelated processes. Metrics from the 14-question synthetic set are estimates for this fixture.

The measurements ran locally on Windows with an RTX 4060 Laptop GPU and roughly 16 GiB of total RAM. Ollama loaded the decoder and embeddings on the GPU. The ONNX reranker ran on the CPU. The full Vietnamese document diagnostic used the EmbeddingGemma index. The BGE-M3 embedding comparison used the bilingual hard-negative corpus.

### Top 50 on the Vietnamese document

Each cell shows the best chunk for Article 190 followed by the best chunk for Article 195. Scores are cosine similarity, raw BM25, RRF, and BGE cross-encoder logits, respectively. The BGE reranker in this diagnostic scored all 50 RRF candidates.

| Query | Vector rank / score | BM25 rank / score | RRF rank / score | BGE rerank rank / logit |
|---|---|---|---|---|
| Topic | 1 / .62481 · 11 / .56163 | 1 / 30.691 · 6 / 18.511 | 1 / .03279 · 12 / .02814 | 1 / 1.9870 · 19 / −.4889 |
| Individual | 1 / .72001 · 17 / .63623 | 1 / 32.108 · 26 / 18.511 | 1 / .03279 · 18 / .02386 | 1 / 4.9095 · 19 / .6672 |
| Organization | 1 / .70670 · 11 / .64461 | 1 / 32.108 · 10 / 25.626 | 1 / .03279 · 7 / .02837 | 1 / 5.1165 · 12 / 3.0083 |

| Query | Previous final context | Final context after topic and scope checks |
|---|---|---|
| Topic | 190(1, 4, 2) followed by three Article 195 passages | 190(1, 4, 2, 3) |
| Individual | 190(1, 4, 2), then 84, 6, and 63 | 190(1, 3, 2). Scope evidence triggered rejection of 190(4). |
| Organization | 190(1) first and Article 195 at position 5 | 190(4, 1, 2, 3). The explicitly applicable clause appears first. |
| Exact Article 190 | All four clauses | All four clauses |

Both scoped questions also ran through the normal answer pipeline. Llama's verification rejected the paraphrases. The app returned original source passages as `excerpt-partial`, with three citations for the individual query and one for the organization query. Supplementary retrieval kept the topic and audience constraints. The synthetic answer metric grades Llama's generated answers with the selected evidence held fixed.

## Hard-negative results

| Embedding | Variant | Final R@5 | Final R@10 | Candidate R@30 | Candidate R@50¹ | MRR | nDCG@10 | Hard neg. @1 | Answers | p50 retrieval ms | p50 answer ms | Peak Python MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| embeddinggemma | Vector | 1.000 | 1.000 | 1.000 | 1.000 | 0.943 | 0.950 | 1/14 | 4/6 | 23 | 1109 | 78.2 |
| embeddinggemma | BM25 | 0.929 | 0.929 | 0.929 | 0.929 | 0.929 | 0.923 | 1/14 | 3/6 | 1 | 1200 | 78.2 |
| embeddinggemma | RRF | 0.929 | 0.929 | 1.000 | 1.000 | 0.929 | 0.923 | 1/14 | 3/6 | 27 | 1232 | 78.4 |
| embeddinggemma | RRF + Llama rerank | 0.929 | 0.929 | 1.000 | 1.000 | 0.821 | 0.838 | 2/14 | 2/6 | 1059 | 2320 | 78.8 |
| embeddinggemma | Topic focus | 0.929 | 0.929 | 1.000 | 1.000 | 0.929 | 0.929 | 1/14 | 3/6 | 28 | 1234 | 79.2 |
| embeddinggemma | Topic + scope | 0.929 | 0.929 | 1.000 | 1.000 | 0.929 | 0.929 | 1/14 | 3/6 | 4900 | 7101 | 78.6 |
| embeddinggemma | Topic + scope (30/5) | 0.929 | 0.929 | 1.000 | 1.000 | 0.929 | 0.929 | 1/14 | 3/6 | 3671 | 6010 | 23.9 |
| embeddinggemma | Topic + scope (50/10) | 0.929 | 1.000 | 1.000 | 1.000 | 0.937 | 0.950 | 1/14 | 4/6 | 2663 | 3397 | 20.7 |
| embeddinggemma | RRF + BGE rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.985 | 0/14 | 4/6 | 621 | 2302 | 900.1 |
| embeddinggemma | Topic + scope + BGE rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.989 | 0/14 | 4/6 | 4798 | 7059 | 754.2 |
| bge-m3 | Vector | 1.000 | 1.000 | 1.000 | 1.000 | 0.964 | 0.965 | 1/14 | 3/6 | 25 | 1438 | 79.9 |
| bge-m3 | BM25 | 0.929 | 0.929 | 0.929 | 0.929 | 0.929 | 0.923 | 1/14 | 3/6 | 1 | 1213 | 80.0 |
| bge-m3 | RRF | 1.000 | 1.000 | 1.000 | 1.000 | 0.943 | 0.947 | 1/14 | 3/6 | 26 | 1451 | 80.0 |
| bge-m3 | Topic focus | 1.000 | 1.000 | 1.000 | 1.000 | 0.943 | 0.956 | 1/14 | 4/6 | 29 | 1098 | 80.4 |
| bge-m3 | Topic + scope | 1.000 | 1.000 | 1.000 | 1.000 | 0.943 | 0.956 | 1/14 | 4/6 | 2363 | 4550 | 80.5 |
| bge-m3 | RRF + BGE rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.985 | 0/14 | 4/6 | 723 | 3871 | 885.7 |
| bge-m3 | Topic + scope + BGE rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.989 | 0/14 | 4/6 | 6849 | 10115 | 859.6 |

¹ For runs with a smaller candidate cap, this is the recall of the available shortlist.

[Raw rankings, answer keys, timings, and memory samples](../benchmarks/results/SEMANTIC_RETRIEVAL_RESULTS.json)

## Potential Improvements

The reranker improved the ranking on both embeddings. EmbeddingGemma RRF with BGE reranking moved MRR from 0.929 to 1.000 and removed the first-place hard negative. Python RSS increased from 78.4 MiB to 900.1 MiB in this run. BGE-M3 dense search ranked evidence slightly better than EmbeddingGemma dense search on this fixture, while scoring one fewer final answer correct. Keep both embedding models selectable.

For the topic-plus-scope configuration, 50/10 recovered evidence lost by 30/5 and 40/6 on the cross-language question. Adding scoped BGE reranking improved nDCG@10 without improving the six-answer score beyond 4/6. The default remains 40 candidates and 6 context slots, with BGE reranking available on demand. Additional human-labeled and cross-language questions can estimate performance on new corpora.
