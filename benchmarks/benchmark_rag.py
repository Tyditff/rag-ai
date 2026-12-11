"""Run the frozen benchmark with Ollama; append one JSON line per completed case."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from .benchmark_cases import CASES, corpus_sources, corpus_text, evidence_keys, normalize


ABSTENTION = re.compile(
    r"khong (?:du|co|tim thay|duoc de cap|neu)|not enough|does not (?:contain|provide|mention)"
    r"|no (?:information|evidence|details)|insufficient|cannot (?:determine|find)"
)


def matches(text, phrase):
    if phrase.isdigit():
        return bool(re.search(rf"(?<!\d){phrase}(?!\d)", text))
    return phrase in text


def score(case, answer, ranked, citations, explicit_abstention=None):
    gold = set(case.gold.split())
    # The baseline sometimes prints the entire source after answering. Score the answer,
    # while preserving and scoring those citations independently.
    answer_body = re.split(
        r"\n\s*(?:(?:\*\*)?(?:citations|trích dẫn|nguồn tham khảo)\s*:|\[\d+\]\s+#{1,6}\s+)",
        answer, maxsplit=1, flags=re.IGNORECASE,
    )[0]
    normalized = normalize(answer_body)
    abstention = bool(ABSTENTION.search(normalized)) if explicit_abstention is None else explicit_abstention
    correct = (
        all(matches(normalized, phrase) for phrase in case.required.split("|"))
        and not any(matches(normalized, phrase) for phrase in case.forbidden.split("|") if phrase)
        if gold else abstention
    )
    covered = set().union(*ranked)
    cited = set().union(*citations)
    rank = next((position for position, keys in enumerate(ranked, 1) if keys & gold), 0)
    return {
        "correct": correct,
        "abstained": abstention,
        "recall": len(gold & covered) / len(gold) if gold else None,
        "precision": sum(bool(keys & gold) for keys in ranked) / len(ranked) if ranked and gold else None,
        "mrr": (1 / rank if rank else 0) if gold else None,
        "citation_precision": sum(bool(keys & gold) for keys in citations) / len(citations) if citations else None,
        "citation_recall": len(gold & cited) / len(gold) if gold else None,
        "citation_exact": bool(citations) and gold <= cited and all(keys & gold for keys in citations) if gold else None,
        "unsupported_proxy": not abstention and (not correct or not citations or any(not keys & gold for keys in citations)),
    }


def run(args):
    revision = "html-hierarchy-v4" if args.config == "F" else "initial"
    if args.config == "B":
        from . import benchmark_baseline as baseline
        from langchain_core.documents import Document

        baseline.CHAT_MODEL = args.model
        baseline.EMBEDDING_MODEL = args.embedding
        page = baseline.index_document(Document(page_content=corpus_text(), metadata={"title": "Synthetic corpus"}))

        def ask(case):
            turn = baseline.answer_question(case.question, page)
            ranked = [evidence_keys(p.page_content) for p in turn.passages]
            cited = [
                ranked[int(number) - 1] if 0 < int(number) <= len(ranked) else set()
                for number in re.findall(r"\[(\d+)\]", turn.answer)
            ]
            return turn.answer, ranked, cited, None, turn.stats
    else:
        from .rag_benchmark_adapter import make_ask

        ask = make_ask(args, corpus_sources)

    completed = set()
    if args.output.exists():
        completed = {row["id"] for row in map(json.loads, args.output.read_text(encoding="utf-8").splitlines())
                     if row["config"] == args.config and row["model"] == args.model
                     and row["embedding"] == args.embedding and row.get("revision", "initial") == revision
                     and not row.get("error")}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for number, case in enumerate(CASES, 1):
            if number in completed or args.split not in {"all", case.split}:
                continue
            start = perf_counter()
            row = {
                "id": number, "config": args.config, "model": args.model, "embedding": args.embedding,
                "category": case.category, "split": case.split, "question": case.question,
                "gold": case.gold.split(), "revision": revision,
            }
            try:
                answer, ranked, cited, abstention, stats = ask(case)
                row.update(score(case, answer, ranked, cited, abstention))
                row.update(answer=answer, ranked=list(map(sorted, ranked)), cited=list(map(sorted, cited)), **stats)
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row["seconds"] = round(perf_counter() - start, 3)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            if number % 5 == 0 or row.get("error"):
                print(args.config, number, row.get("error", row["seconds"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices="ABCDEF")
    parser.add_argument("--model", default="llama3.1")
    parser.add_argument("--embedding", default="embeddinggemma")
    parser.add_argument("--split", choices=("all", "dev", "heldout"), default="all")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / ".rag_data/benchmarks/BENCHMARK_RESULTS.jsonl")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
