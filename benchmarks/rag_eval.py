"""Measure retrieval or full-pipeline accuracy on the frozen local evaluation set."""

import argparse
import json
import math
import re
import subprocess
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
from time import perf_counter

import psutil
from ollama import Client

from rag.calculator import CLOCK_OFFSET

from .benchmark_cases import normalize
from .rag_eval_cases import EVAL_CASES, evaluation_documents
from . import general_cases


MODELS = ("llama3.1:latest", "qwen3:8b")
EMBEDDINGS = ("embeddinggemma:latest", "bge-m3:latest")
ABSTENTION_STATUSES = {"insufficient"}
FALLBACK_STATUSES = {"excerpt", "excerpt-partial"}


def contains(text, value):
    return bool(re.search(rf"(?<!\w){re.escape(normalize(value))}(?!\w)", text))


def answer_score(case, text, status, citations):
    reference = set(case.evidence)
    # A time used as the operand of an expression does not satisfy a requested result.
    normalized = normalize(CLOCK_OFFSET.sub("", text) if case.category == "temporal" else text)
    matched = [any(contains(normalized, variant) for variant in part) for part in case.answers]
    forbidden = any(contains(normalized, item) for item in case.forbidden)
    abstained = status in ABSTENTION_STATUSES
    answerable = bool(case.answers)
    relevant_citations = [source in reference and literal for source, literal in citations]
    citation_accuracy = mean(relevant_citations) if relevant_citations else None
    supports_answer = not reference or bool(citations) and all(relevant_citations)
    extractive_request = case.category in {"citation", "extraction"} or bool(re.search(
        r"\b(?:trich nguyen van|trich toan van|quote verbatim|quote the full text)\b", normalize(case.question),
    ))
    permitted_form = status not in FALLBACK_STATUSES or extractive_request
    correct = (not abstained and permitted_form and all(matched) and not forbidden) if answerable else abstained
    return {
        "answer_correctness": correct,
        "answer_completeness": mean(matched) if answerable else None,
        "faithfulness_proxy": (answerable and supports_answer and any(matched) and not forbidden)
        if not abstained else None,
        "citation_accuracy_proxy": citation_accuracy,
        "hallucination_proxy": (not answerable or forbidden or not supports_answer or not any(matched))
        if not abstained else None,
        "false_refusal": abstained if answerable else None,
        "correct_abstention": abstained if not answerable else None,
        "fallback": status in FALLBACK_STATUSES,
    }


def retrieval_score(ranking, evidence, k=10):
    relevant = set(evidence)
    if not relevant:
        return {}
    ranking = list(dict.fromkeys(ranking))[:k]
    gold_ranks = [position for position, source in enumerate(ranking, 1) if source in relevant]
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return {
        "recall_at_10": len(gold_ranks) / len(relevant),
        "precision_at_10": len(gold_ranks) / k,
        "mrr_at_10": 1 / gold_ranks[0] if gold_ranks else 0,
        "ndcg_at_10": sum(1 / math.log2(rank + 1) for rank in gold_ranks) / ideal,
    }


class ResourceSampler:
    def __enter__(self):
        self.done = Event()
        self.peak = {}
        self.process = psutil.Process()
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.done.is_set():
            memory = psutil.virtual_memory()
            values = {"python_rss_mib": self.process.memory_info().rss / 2**20,
                      "system_ram_used_mib": (memory.total - memory.available) / 2**20}
            try:
                gpu = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True, timeout=4,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                values["gpu_vram_used_mib"] = sum(int(line) for line in gpu.stdout.splitlines())
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            for key, value in values.items():
                self.peak[key] = max(value, self.peak.get(key, 0))
            self.done.wait(2)

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


def average(rows):
    metrics = {}
    for row in rows:
        for key, value in row.get("score", {}).items():
            if value is not None:
                metrics.setdefault(key, []).append(value)
    summary = {key: round(mean(values), 5) for key, values in metrics.items()}
    summary["denominators"] = {key: len(values) for key, values in metrics.items()}
    seconds = sorted(row["seconds"] for row in rows if "error" not in row)
    if seconds:
        summary["p50_seconds"] = round(median(seconds), 4)
        summary["p95_seconds"] = round(seconds[math.ceil(0.95 * len(seconds)) - 1], 4)
    for key in ("input_tokens", "output_tokens"):
        counts = [row[key] for row in rows if key in row]
        if counts:
            summary[f"mean_{key}"] = round(mean(counts), 1)
    summary.update(rows=len(rows), errors=sum("error" in row for row in rows))
    return summary


def pipeline_modules(directory):
    prefix = "rag."
    if directory is not None:
        directory = directory.resolve()
        if (directory / "rag_answer.py").is_file():
            sys.path.insert(0, str(directory))
            prefix = "rag_"
        else:
            entry = directory / "rag" / "__init__.py" if (directory / "rag").is_dir() else directory / "__init__.py"
            if not entry.is_file():
                raise ValueError(f"No RAG pipeline package in {directory}")
            spec = spec_from_file_location("_rag_eval_snapshot", entry)
            snapshot = module_from_spec(spec)
            sys.modules[spec.name] = snapshot
            spec.loader.exec_module(snapshot)
            prefix = f"{spec.name}."
    return tuple(import_module(f"{prefix}{name}") for name in ("answer", "documents", "reranker", "retrieval"))


def run(args):
    generation, ingestion, reranking, retrieval = pipeline_modules(args.pipeline_dir)

    client = Client(host=retrieval.OLLAMA_URL, timeout=150)
    general = getattr(args, "suite", "legacy") == "general"
    cases_available = ([case for case in EVAL_CASES if case.split == "dev"] + general_cases.CASES
                       if general else EVAL_CASES)
    matching = [case for case in cases_available if args.split in {"all", case.split}]
    if args.profile == "answer":
        matching.sort(key=lambda case: case.split != "heldout")
    cases = matching[::args.stride][:args.limit]
    def corpus_key(case):
        return case.split if general else "legacy"

    corpora = {}
    for key in dict.fromkeys(map(corpus_key, cases)):
        corpus = ((doc_id, name, body) for doc_id, (name, body) in general_cases.DOCUMENTS.items()) if (
            key == "heldout"
        ) else evaluation_documents()
        corpora[key] = [ingestion.source_from_text(name, body, document_id=doc_id) for doc_id, name, body in corpus]
    modes = args.mode or (["dense", "bm25", "hybrid"] if args.profile == "retrieval" else ["full"])
    embeddings = args.embedding or ([EMBEDDINGS[0]] if args.profile == "answer" else list(EMBEDDINGS))
    variants = [(embedding, mode) for embedding in embeddings for mode in modes
                if mode != "bm25" or embedding == embeddings[0]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "error" not in row:
                completed[(row["revision"], row["embedding"], row["mode"], row["model"], row["case"])] = row
    output = {}
    indexes = {}
    with args.output.open("a", encoding="utf-8") as log:
        for embedding, mode in variants:
            index_time = perf_counter()
            for key, documents in corpora.items():
                if (embedding, key) not in indexes:
                    indexes[embedding, key] = retrieval.HybridIndex(
                        documents, retrieval.IndexSettings(embedding_model=embedding), client,
                    )
            index_time = perf_counter() - index_time
            rows = []
            settings = generation.GenerationSettings(
                model=args.model, num_predict=1536 if args.model.startswith("qwen3") else 448,
                top_k=10 if args.profile == "retrieval" else 6,
                retrieval_mode=mode if mode in {"dense", "bm25"} else "hybrid",
                query_analysis=args.profile == "answer",
                focus_ranking=mode in {"full", "focus"},
                reranker=reranking.BGE_RERANKER if mode == "rerank" else None,
            )
            with ResourceSampler() as resources:
                for number, case in enumerate(cases, 1):
                    identity = (args.revision, embedding, mode, args.model, case.id)
                    if identity in completed:
                        rows.append(completed[identity])
                        continue
                    row = {"case": case.id, "split": case.split, "domain": case.domain, "category": case.category,
                           "suite": "general" if general else "legacy",
                           "question": case.question, "evidence": case.evidence, "expected": case.answers,
                           "revision": args.revision, "embedding": embedding, "mode": mode, "model": args.model}
                    start = perf_counter()
                    try:
                        index = indexes[embedding, corpus_key(case)]
                        if args.profile == "retrieval":
                            trace, _ = generation.retrieve(client, settings, index, case.question, retrieval.SearchFilters())
                            ranking = [hit.chunk.document_id for hit in trace.hits]
                            row.update(ranking=ranking, score=retrieval_score(ranking, case.evidence))
                            if mode == "rerank" and len(trace.candidates) > 1 and not trace.exact_references:
                                row["reranker"] = trace.rerank_status
                        else:
                            result = generation.answer_question(case.question, settings, client, index=index)
                            cited = [(result.context[proof.source].chunk.document_id,
                                      normalize(proof.quote) in normalize(result.context[proof.source].chunk.text))
                                     for claim in result.claims for proof in claim.evidence]
                            context = [hit.chunk.document_id for hit in result.context.values()]
                            first = result.traces[0] if result.traces else None
                            ranking = [hit.chunk.document_id for hit in (first.candidates or first.hits)] if first else []
                            score = answer_score(case, result.text, result.status, cited)
                            score.update(retrieval_score(ranking, case.evidence))
                            score["evidence_coverage"] = (len(set(context) & set(case.evidence)) / len(case.evidence)
                                                          if case.evidence else None)
                            row.update(answer=result.text, status=result.status, citations=cited, ranking=ranking,
                                       context=context, checks=result.checks, score=score,
                                       input_tokens=result.input_tokens, output_tokens=result.output_tokens)
                    except Exception as error:
                        row["error"] = f"{type(error).__name__}: {error}"
                    row["seconds"] = round(perf_counter() - start, 4)
                    rows.append(row)
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
                    if number % 10 == 0 or row.get("error"):
                        print(embedding, mode, number, row.get("error", row["seconds"]), flush=True)
            output[f"{embedding}/{mode}"] = {
                "index_seconds": round(index_time, 3),
                "peak_mib": {key: round(value, 1) for key, value in resources.peak.items()},
                "all": average(rows),
                **{split: average([row for row in rows if row["split"] == split]) for split in ("dev", "heldout")},
                **{f"by_{axis}": {key: average([row for row in rows if row[axis] == key])
                                 for key in sorted({row[axis] for row in rows})} for axis in ("domain", "category")},
            }
            args.output.with_suffix(".summary.json").write_text(
                json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["legacy", "general"], default="legacy")
    parser.add_argument("--profile", choices=["retrieval", "answer"], required=True)
    parser.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--embedding", choices=EMBEDDINGS, action="append")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "focus", "rerank", "full"], action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--pipeline-dir", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.stride < 1:
        parser.error("--stride must be positive")
    run(arguments)
