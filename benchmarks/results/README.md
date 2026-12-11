# Benchmark archive

The files here preserve measured runs, including failures, false refusals, and partial answers. See the [benchmark report](../../docs/BENCHMARK_REPORT.md) for metrics, scoring limitations, and hardware context.

| File or series | Contents |
|---|---|
| [BENCHMARK_RESULTS.jsonl](BENCHMARK_RESULTS.jsonl) | Original 50-question A–F runs |
| [RETRIEVAL_BENCHMARK_RESULTS.jsonl](RETRIEVAL_BENCHMARK_RESULTS.jsonl) | Retrieval regression runs and intermediate revisions |
| [HTML_RETRIEVAL_AUDIT.json](HTML_RETRIEVAL_AUDIT.json) | Before/after audit of the public legal HTML source |
| [SEMANTIC_RETRIEVAL_RESULTS.json](SEMANTIC_RETRIEVAL_RESULTS.json) | Rankings, answer cases, resource data, and reranker metadata |
| [`full_eval_retrieval_*.jsonl`](full_eval_retrieval_after.jsonl) and [`full_eval_reranker_*.jsonl`](full_eval_reranker_after.jsonl) | Retrieval and reranking evaluation on synthetic documents |
| [`full_eval_answers_*.jsonl`](full_eval_answers_after_v2.jsonl) | End-to-end evaluation rows, including the 110-question run |
| [`reasoning_eval_*.jsonl`](reasoning_eval_final.jsonl) | The subsequent 20-question comparison and final run |
| [`*.summary.json`](reasoning_eval_final_paired.summary.json) and [faithfulness review](full_faithfulness_review.json) | Aggregate measurements, paired comparisons, and manual review |

The four original tracked result files were moved as-is. The additional evaluation files are byte-for-byte copies of reviewed local results. Existing result files are preserved when running the documented commands. New runs write to `.rag_data/benchmarks/` in the examples. The summary runner reads `BENCHMARK_RESULTS.jsonl` from this archive unless given an input path.

## Local traces

Raw A–F and A–G traces, Ollama responses, full prompts, source excerpts, and the HTML capture live in the local `.rag_data/` directory. The reports retain the stage outcomes and recorded metrics. See [the replay instructions](../../docs/ROOT_CAUSE_ANALYSIS.md#tái-chạy) for the commands and source snapshot required to produce a local trace.

## General-purpose RAG

The `general_baseline` and `general_candidate` files contain the paired 60-case
held-out run. The JSONL files contain individual cases, while the summaries
group metrics and denominators by domain and question category.
[Protocol and interpretation](../../docs/GENERAL_PURPOSE_RAG.md).
